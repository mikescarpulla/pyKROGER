"""Net tunneling current through a Schottky barrier, energy by energy, as a
function of the solution (the source term of schottky_tunneling_feedback).

For every electron energy E below the top of the image-force lowered barrier
U(x) = E_c(x) - E_F(metal) - q/(16 pi eps x), the net current carried at E is
(Li, Jena, Xing, J. Appl. Phys. 131, 015702 (2022),
https://doi.org/10.1063/5.0070668, with the backflow of the electrons in the
semiconductor kept):

    dJ(E) = (A* T / kB) P(E) ln[(1 + exp((E_Fm - E)/kT)) / (1 + exp((E_Fn(x_t) - E)/kT))] dE

P(E) = exp(-2 int sqrt(2 m (U - E))/hbar dx) over the classically forbidden
parts of the barrier, x_t(E) the exit (turning) point on the semiconductor
side, E_Fm the metal Fermi level and E_Fn the electron quasi-Fermi level. It
is positive for electrons flowing from the metal into the semiconductor and
zero at equilibrium (E_Fn = E_Fm everywhere) by construction.  It covers
thermionic-field and field emission; the current over the barrier top stays
with the thermionic contact (pykroger.d3rp.thermionic_contact).

The barrier and E_Fn are given at the solver's nodes and taken as linear in
each cell; the tunneling exponent uses a fixed number of midpoint
sub-points per cell, so the current is a smooth function of the nodal values
(step 7 differentiates it).  Material constants from conditions as in
pykroger.d3rp.schottky: schottky_tunneling_mass, schottky_ifl_eps_r,
schottky_richardson_A_cm2K2.
MATLAB twin: D3RP/D3RP_schottky_tunneling_net.m
"""

import numpy as np

from ..struct import Struct
from .schottky import EPS0, HBAR, KB_EV, M0, Q, _constants

DEFAULT_DEPTH_NM = 200.0
DEFAULT_NUM_ENERGIES = 200
DEFAULT_SUB_POINTS = 8
DEFAULT_FLOOR_TOLERANCE = 1e-9
DEFAULT_DEEPEST_EV = -20.0
# solver.tunneling_floor_hold: the held floor is kept while the integrand there
# stays below this share of its peak and the energy range above it is at most
# this many times the range above the floor found afresh
FLOOR_HOLD_TOLERANCE = 1e-6
FLOOR_HOLD_RANGE_RATIO = 1.25


def _sub_points(x_nm, depth_nm, sub_points):
    """Midpoints of sub_points equal parts of every cell within depth_nm: their
    positions (nm), lengths (nm), cells and the linear weight of the cell's
    right node."""
    last = int(np.searchsorted(x_nm, depth_nm))
    last = min(max(last, 1), x_nm.size - 1)
    fractions = (np.arange(sub_points) + 0.5) / sub_points
    cells = np.repeat(np.arange(last), sub_points)
    right_weight = np.tile(fractions, last)
    lengths = np.repeat(np.diff(x_nm[:last + 1]) / sub_points, sub_points)
    positions = x_nm[cells] + right_weight * np.diff(x_nm[:last + 1])[cells]
    return positions, lengths, cells, right_weight


def _log_one_plus_exp(z):
    return np.logaddexp(0.0, z)


def _sigmoid(z):
    # 1/(1+exp(-z)), written so that it keeps full relative precision far
    # into either tail (0.5(1+tanh(z/2)) rounds to 0 below about z = -37)
    return np.exp(-np.logaddexp(0.0, -z))


def _tunneling_core(x_nm, barrier, EFn, T, conditions, depth_nm, num_energies, sub_points, energy_floor_eV,
                    floor_tolerance, deepest_eV, need_derivatives, constants=None):
    """The net tunneling current per energy bin and, with need_derivatives,
    its derivatives with respect to the barrier and E_Fn at the nodes (dense,
    bins x nodes 0..m, m the last node of the cells within the depth); the
    floor energy, when given, is held fixed."""
    mass, eps_r, richardson = _constants(conditions, constants)
    kT = KB_EV * T
    positions, lengths, cells, right_weight = _sub_points(x_nm, depth_nm, sub_points)
    num_cells = int(cells[-1]) + 1
    num_nodes = num_cells + 1
    left_weight = 1.0 - right_weight
    u = left_weight * barrier[cells] + right_weight * barrier[cells + 1]
    image = Q / (16.0 * np.pi * eps_r * EPS0 * positions * 1e-9)
    u_eff = u - image
    top_index = int(np.argmax(u_eff))
    top = float(u_eff[top_index])
    lowest = float(u_eff.min())
    kappa_scale = np.sqrt(2.0 * mass * M0 * Q) / HBAR * 1e-9
    prefactor = richardson * T ** 2 / kT

    def one_way(energies):
        excess = np.clip(u_eff[None, :] - energies[:, None], 0.0, None)
        exponent = 2.0 * kappa_scale * (np.sqrt(excess) * lengths[None, :]).sum(axis=1)
        return np.exp(-exponent), _log_one_plus_exp(-energies / kT)

    if energy_floor_eV is None:
        coarse = np.linspace(max(deepest_eV, lowest), top, 200)
        transmission, supply = one_way(coarse)
        values = transmission * supply
        keep = np.nonzero(values >= floor_tolerance * values.max())[0]
        floor = coarse[max(keep[0] - 1, 0)] if keep.size else coarse[0]
    else:
        floor = float(energy_floor_eV)
    floor = min(max(floor, lowest), top)
    fractions = np.arange(num_energies) / (num_energies - 1)
    energies = floor + fractions * (top - floor)
    end_factor = np.ones(num_energies)
    end_factor[[0, -1]] = 0.5
    bin_width = end_factor * (top - floor) / (num_energies - 1)
    excess = u_eff[None, :] - energies[:, None]
    forbidden = excess > 0
    root = np.sqrt(np.where(forbidden, excess, 0.0))
    transmission = np.exp(-2.0 * kappa_scale * (root * lengths[None, :]).sum(axis=1))

    # exit point: the deepest crossing of U_eff from above E to below E
    # (every energy at once: the last forbidden sub-point of each row)
    exit_x = np.full(num_energies, np.nan)
    exit_cell = np.full(num_energies, -1, dtype=int)
    exit_weight = np.zeros(num_energies)
    exit_sub = np.full(num_energies, -1, dtype=int)
    EFn_exit = np.full(num_energies, np.nan)
    last_sub = u_eff.size - 1
    deepest = last_sub - np.argmax(forbidden[:, ::-1], axis=1)
    rows = np.nonzero(forbidden.any(axis=1) & (deepest < last_sub))[0]
    if rows.size:
        i = deepest[rows]
        fraction = (u_eff[i] - energies[rows]) / (u_eff[i] - u_eff[i + 1])
        x_exit = positions[i] + fraction * (positions[i + 1] - positions[i])
        cell = np.minimum(np.maximum(np.searchsorted(x_nm, x_exit, side='right') - 1, 0), num_cells - 1)
        weight = (x_exit - x_nm[cell]) / (x_nm[cell + 1] - x_nm[cell])
        exit_x[rows] = x_exit
        exit_cell[rows] = cell
        exit_weight[rows] = weight
        exit_sub[rows] = i
        EFn_exit[rows] = (1.0 - weight) * EFn[cell] + weight * EFn[cell + 1]
    has_exit = exit_cell >= 0
    supply = np.zeros(num_energies)
    supply[has_exit] = (_log_one_plus_exp(-energies[has_exit] / kT)
                        - _log_one_plus_exp((EFn_exit[has_exit] - energies[has_exit]) / kT))
    current = prefactor * transmission * supply * bin_width
    out = Struct(energies_eV=energies, bin_width_eV=bin_width, transmission=transmission, supply=supply,
                 current_A_cm2=current, exit_x_nm=exit_x, exit_cell=exit_cell, exit_weight=exit_weight,
                 EFn_exit_eV=EFn_exit, top_eV=top, floor_eV=floor, num_nodes=num_nodes)
    if not need_derivatives:
        return out

    # derivatives with respect to the barrier (b) and E_Fn (f) at nodes 0..m
    def node_spread(values_left, values_right):
        # sum sub-point values times their node weights into the nodes
        n_rows = values_left.shape[0]
        result = np.zeros((n_rows, num_nodes))
        result[:, :num_cells] += values_left.reshape(n_rows, num_cells, sub_points).sum(axis=2)
        result[:, 1:] += values_right.reshape(n_rows, num_cells, sub_points).sum(axis=2)
        return result

    dtop_db = np.zeros(num_nodes)
    dtop_db[cells[top_index]] += left_weight[top_index]
    dtop_db[cells[top_index] + 1] += right_weight[top_index]
    dE_db = fractions[:, None] * dtop_db[None, :]
    dwidth_db = (end_factor / (num_energies - 1))[:, None] * dtop_db[None, :]
    inverse_root = np.where(forbidden, lengths[None, :] / np.where(forbidden, root, 1.0), 0.0)
    dX_db = kappa_scale * (node_spread(inverse_root * left_weight[None, :], inverse_root * right_weight[None, :])
                           - inverse_root.sum(axis=1)[:, None] * dE_db)
    dP_db = -transmission[:, None] * dX_db
    dS_db = np.zeros((num_energies, num_nodes))
    dS_df = np.zeros((num_energies, num_nodes))
    dweight_db = np.zeros((num_energies, num_nodes))
    rows = np.nonzero(has_exit)[0]
    if rows.size:
        i = exit_sub[rows]
        cell = exit_cell[rows]
        row_index = np.arange(rows.size)
        du_i = np.zeros((rows.size, num_nodes))
        du_i[row_index, cells[i]] += left_weight[i]
        du_i[row_index, cells[i] + 1] += right_weight[i]
        du_next = np.zeros((rows.size, num_nodes))
        du_next[row_index, cells[i + 1]] += left_weight[i + 1]
        du_next[row_index, cells[i + 1] + 1] += right_weight[i + 1]
        drop = (u_eff[i] - u_eff[i + 1])[:, None]
        dE_rows = dE_db[rows]
        dfraction = ((du_i - dE_rows) * drop - (u_eff[i] - energies[rows])[:, None] * (du_i - du_next)) / drop ** 2
        dweight_db[rows] = dfraction * (positions[i + 1] - positions[i])[:, None] / (x_nm[cell + 1] - x_nm[cell])[:, None]
        dEFn_exit_db = (EFn[cell + 1] - EFn[cell])[:, None] * dweight_db[rows]
        dEFn_exit_df = np.zeros((rows.size, num_nodes))
        dEFn_exit_df[row_index, cell] = 1.0 - exit_weight[rows]
        dEFn_exit_df[row_index, cell + 1] = exit_weight[rows]
        back = _sigmoid((EFn_exit[rows] - energies[rows]) / kT)[:, None]
        forward = _sigmoid(-energies[rows] / kT)[:, None]
        dS_db[rows] = (-forward * dE_rows - back * (dEFn_exit_db - dE_rows)) / kT
        dS_df[rows] = -back * dEFn_exit_df / kT
    dcurrent_db = prefactor * (dP_db * (supply * bin_width)[:, None] + (transmission * bin_width)[:, None] * dS_db
                               + (transmission * supply)[:, None] * dwidth_db)
    dcurrent_df = prefactor * (transmission * bin_width)[:, None] * dS_df
    out.dcurrent_db = dcurrent_db
    out.dcurrent_df = dcurrent_df
    out.dweight_db = dweight_db
    return out


def tunneling_per_energy(x_um, barrier_eV, EFn_eV, T, conditions, depth_nm=DEFAULT_DEPTH_NM,
                         num_energies=DEFAULT_NUM_ENERGIES, sub_points=DEFAULT_SUB_POINTS, energy_floor_eV=None,
                         floor_tolerance=DEFAULT_FLOOR_TOLERANCE, deepest_eV=DEFAULT_DEEPEST_EV, constants=None):
    """Net tunneling current per energy bin through the barrier given at the
    nodes x_um (um, x = 0 at the metal): barrier_eV = E_c - E_F(metal) and
    EFn_eV = E_Fn - E_F(metal) at the nodes (eV), T (K).

    The energies run evenly from a floor to the barrier top (trapezoid bins).
    By default the floor is where the metal-to-semiconductor integrand falls
    below floor_tolerance of its peak (searched down to deepest_eV and never
    below the lowest barrier value in the depth); a number fixes it.

    Returns a Struct:
      energies_eV        bin energies (from E_F(metal))
      bin_width_eV       trapezoid weight of each bin
      transmission       P(E)
      supply             ln[(1 + e^((E_Fm - E)/kT)) / (1 + e^((E_Fn(x_t) - E)/kT))]
      current_A_cm2      net current carried by each bin (A/cm2; sum = J_net)
      J_net_A_cm2        their sum
      exit_x_um          exit point x_t(E) (NaN where E is above the barrier in
                         the whole depth)
      exit_cell          index j of the cell [x_j, x_j+1] that holds x_t (-1 where none)
      EFn_exit_eV        E_Fn at x_t
      top_eV             barrier top (image-force lowered)
    """
    x_nm = np.asarray(x_um, dtype=float).ravel() * 1e3
    core = _tunneling_core(x_nm, np.asarray(barrier_eV, dtype=float).ravel(), np.asarray(EFn_eV, dtype=float).ravel(),
                           T, conditions, depth_nm, num_energies, sub_points, energy_floor_eV, floor_tolerance,
                           deepest_eV, False, constants)
    return Struct(energies_eV=core.energies_eV, bin_width_eV=core.bin_width_eV, transmission=core.transmission,
                  supply=core.supply, current_A_cm2=core.current_A_cm2, J_net_A_cm2=float(core.current_A_cm2.sum()),
                  exit_x_um=core.exit_x_nm * 1e-3, exit_cell=core.exit_cell, EFn_exit_eV=core.EFn_exit_eV,
                  top_eV=core.top_eV)


def tunneling_floor_eV(x_nm, barrier, EFn, T, conditions, depth_nm=DEFAULT_DEPTH_NM,
                       num_energies=DEFAULT_NUM_ENERGIES, sub_points=DEFAULT_SUB_POINTS,
                       floor_tolerance=DEFAULT_FLOOR_TOLERANCE, deepest_eV=DEFAULT_DEEPEST_EV, constants=None):
    """The energy floor that tunneling_source holds fixed during one time
    step, found from the accepted state at the start of the step."""
    core = _tunneling_core(np.asarray(x_nm, dtype=float), np.asarray(barrier, dtype=float),
                           np.asarray(EFn, dtype=float), T, conditions, depth_nm, num_energies, sub_points,
                           None, floor_tolerance, deepest_eV, False, constants)
    return float(core.floor_eV)


def floor_to_hold(x_nm, barrier, T, conditions, held_eV, fresh_eV, depth_nm=DEFAULT_DEPTH_NM,
                  sub_points=DEFAULT_SUB_POINTS, deepest_eV=DEFAULT_DEEPEST_EV, constants=None):
    """The energy floor of a time step with solver.tunneling_floor_hold: the
    floor of the step before (held_eV) while it is still good, otherwise the
    floor found afresh from the step's start (fresh_eV, tunneling_floor_eV).

    A floor taken afresh every step moves every energy bin of the source a
    little between steps, so the source, and with it the electrons and the
    potential near a contact that carries a large gross current, jumps at the
    start of every step by an amount that no smaller step removes; at a tight
    rtol the steps then stay small.  The held floor is still good while it
    lies within the barrier (between its lowest value in the depth and its
    top), the metal-to-semiconductor integrand there is at most
    FLOOR_HOLD_TOLERANCE (1e-6) of its peak (no real current is cut off) and
    the energy range from it to the top is at most FLOOR_HOLD_RANGE_RATIO
    (1.25) times the range from the fresh floor (the bins stay fine).
    x_nm, barrier: as in tunneling_source; held_eV None gives fresh_eV.
    MATLAB twin: D3RP/D3RP_schottky_tunneling_floor_hold.m"""
    if held_eV is None:
        return float(fresh_eV)
    x_nm = np.asarray(x_nm, dtype=float).ravel()
    barrier = np.asarray(barrier, dtype=float).ravel()
    mass, eps_r, _ = _constants(conditions, constants)
    kT = KB_EV * T
    positions, lengths, cells, right_weight = _sub_points(x_nm, depth_nm, sub_points)
    u = (1.0 - right_weight) * barrier[cells] + right_weight * barrier[cells + 1]
    u_eff = u - Q / (16.0 * np.pi * eps_r * EPS0 * positions * 1e-9)
    top = float(u_eff.max())
    lowest = float(u_eff.min())
    if not (lowest <= held_eV <= top):
        return float(fresh_eV)
    if top - held_eV > FLOOR_HOLD_RANGE_RATIO * (top - fresh_eV):
        return float(fresh_eV)
    kappa_scale = np.sqrt(2.0 * mass * M0 * Q) / HBAR * 1e-9
    energies = np.append(np.linspace(max(deepest_eV, lowest), top, 200), held_eV)
    excess = np.clip(u_eff[None, :] - energies[:, None], 0.0, None)
    values = np.exp(-2.0 * kappa_scale * (np.sqrt(excess) * lengths[None, :]).sum(axis=1)) \
        * _log_one_plus_exp(-energies / kT)
    if values[-1] > FLOOR_HOLD_TOLERANCE * values[:-1].max():
        return float(fresh_eV)
    return float(held_eV)


def tunneling_source(x_nm, barrier, EFn, T, conditions, floor_eV, need_derivatives, depth_nm=DEFAULT_DEPTH_NM,
                     num_energies=DEFAULT_NUM_ENERGIES, sub_points=DEFAULT_SUB_POINTS,
                     floor_tolerance=DEFAULT_FLOOR_TOLERANCE, deepest_eV=DEFAULT_DEEPEST_EV, constants=None):
    """The tunneled electrons as a generation term at their exit points
    (conditions.schottky_tunneling_feedback, used by the assembly).

    x_nm: node positions from the metal (nm); barrier = E_c - E_F(metal) and
    EFn = E_Fn - E_F(metal) at the nodes (eV); floor_eV: the fixed energy
    floor of the step (tunneling_floor_eV).  The electrons that tunnel at
    energy E appear at x_t(E), split linearly between the two nodes of its
    cell.  Returns a Struct over the nodes 0..m of the cells within the
    depth (num_nodes = m + 1):
      generation         electrons added at each node (1/(cm2 s), positive
                         for electrons from the metal)
      face_flux          electron particle flux from the metal side across the
                         control-volume face between nodes j and j+1, j = 0..m-1
                         (1/(cm2 s)); the charge current there is -e*face_flux
      J_net_A_cm2        the net tunneling current (A/cm2, metal to semiconductor)
      J_forward_A_cm2    its metal-to-semiconductor part alone (no backflow)
    and, with need_derivatives, dgeneration_db, dgeneration_df (nodes x nodes)
    and dface_flux_db, dface_flux_df (faces x nodes)."""
    x_nm = np.asarray(x_nm, dtype=float)
    core = _tunneling_core(x_nm, np.asarray(barrier, dtype=float), np.asarray(EFn, dtype=float), T, conditions,
                           depth_nm, num_energies, sub_points, floor_eV, floor_tolerance, deepest_eV,
                           need_derivatives, constants)
    num_nodes = core.num_nodes
    rate = core.current_A_cm2 / Q             # electrons per cm2 per s in each bin
    bins = np.nonzero(core.exit_cell >= 0)[0]
    cell = core.exit_cell[bins]
    weight = core.exit_weight[bins]
    # share of each bin at each node, and at each face (bins that exit beyond it)
    share = np.zeros((num_nodes, num_energies))
    share[cell, bins] = 1.0 - weight
    share[cell + 1, bins] = weight
    face_share = np.zeros((num_nodes - 1, num_energies))
    beyond = np.arange(num_nodes - 1)[:, None] < cell[None, :]
    face_share[:, bins] = beyond.astype(float)
    face_share[cell, bins] = weight
    # the metal-to-semiconductor part alone (no backflow)
    kT = KB_EV * T
    richardson = _constants(conditions, constants)[2]
    forward = (richardson * T ** 2 / kT * core.transmission[bins] * _log_one_plus_exp(-core.energies_eV[bins] / kT)
               * core.bin_width_eV[bins])
    out = Struct(generation=share @ rate, face_flux=face_share @ rate, J_net_A_cm2=float(core.current_A_cm2.sum()),
                 J_forward_A_cm2=float(forward.sum()), num_nodes=num_nodes, floor_eV=float(core.floor_eV))
    if not need_derivatives:
        return out
    drate_db = core.dcurrent_db / Q
    drate_df = core.dcurrent_df / Q
    moved = rate[bins][:, None] * core.dweight_db[bins]   # exit-weight change times the bin's rate
    dgeneration_db = share @ drate_db
    np.add.at(dgeneration_db, cell, -moved)
    np.add.at(dgeneration_db, cell + 1, moved)
    dface_flux_db = face_share @ drate_db
    np.add.at(dface_flux_db, cell, moved)
    out.dgeneration_db = dgeneration_db
    out.dgeneration_df = share @ drate_df
    out.dface_flux_db = dface_flux_db
    out.dface_flux_df = face_share @ drate_df
    return out
