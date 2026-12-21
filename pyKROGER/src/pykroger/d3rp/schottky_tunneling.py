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

Smooth exit (conditions.schottky_tunneling_exit_spread = tau > 0; off when
absent, 0 or empty).  The exit point x_t(E) is the deepest turning point, and
it jumps when a second hump of the barrier deeper in rises through E (the
exit moves from the first hump to the second at once), so the source term
and the solver's equations jump with it and Newton can cycle between the two
sides.  With tau, the electrons of a bin leave from every forbidden
sub-point t, with the share

    w_t = exp(-R_t/tau) (1 - exp(-theta_t/tau)) / (1 - exp(-Theta/tau)),

theta_t = 2 kappa_t dx_t its part of the WKB exponent, R_t the sum of theta
beyond t (deeper in) and Theta = -ln P the whole exponent: a share
exp(-R/tau) still to pass of the exponent that it has passed, so the shares
add to one and almost all of them sit at the deepest turning point once
the exponent beyond the other sub-points is several tau.  A sub-point leaves
at the turning point when the next one is allowed and at the next sub-point
otherwise; every share and exit point is continuous in the barrier, so the
jump is gone.  Each share sees E_Fn at its own exit (the supply is the
shares' sum of the supplies).  tau -> 0 gives the deepest exit back; a tau
of about 1 (the exponent of e) spreads the electrons over the last part of
the barrier that holds about one e-fold of P.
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
EXIT_SPREAD_FIELD = 'schottky_tunneling_exit_spread'


def exit_spread(conditions):
    """conditions.schottky_tunneling_exit_spread (tau of the smooth exit),
    0 when it is absent, empty or not positive (the deepest exit alone)."""
    value = conditions.get(EXIT_SPREAD_FIELD, None) if conditions is not None else None
    if value is None:
        return 0.0
    value = np.asarray(value, dtype=float).ravel()
    if value.size == 0 or not value[0] > 0:
        return 0.0
    return float(value[0])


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
    tau = exit_spread(conditions)
    spread = None
    if tau > 0.0:
        # smooth exit: a share of each bin leaves from every forbidden sub-point
        theta = 2.0 * kappa_scale * root * lengths[None, :]
        total_theta = theta.sum(axis=1)
        beyond = np.cumsum(theta[:, ::-1], axis=1)[:, ::-1] - theta
        candidate = forbidden & has_exit[:, None]
        candidate[:, last_sub] = False
        spread_bin, spread_sub = np.nonzero(candidate)
        normal = -np.expm1(-total_theta[spread_bin] / tau)
        share = (np.exp(-beyond[spread_bin, spread_sub] / tau) * -np.expm1(-theta[spread_bin, spread_sub] / tau)
                 / normal)
        following = spread_sub + 1
        turning = ~forbidden[spread_bin, following]
        spread_fraction = np.ones(spread_bin.size)
        drop = u_eff[spread_sub[turning]] - u_eff[following[turning]]
        spread_fraction[turning] = (u_eff[spread_sub[turning]] - energies[spread_bin[turning]]) / drop
        spread_x = positions[spread_sub] + spread_fraction * (positions[following] - positions[spread_sub])
        spread_cell = np.minimum(np.maximum(np.searchsorted(x_nm, spread_x, side='right') - 1, 0), num_cells - 1)
        spread_weight = (spread_x - x_nm[spread_cell]) / (x_nm[spread_cell + 1] - x_nm[spread_cell])
        spread_EFn = (1.0 - spread_weight) * EFn[spread_cell] + spread_weight * EFn[spread_cell + 1]
        spread_supply = (_log_one_plus_exp(-energies[spread_bin] / kT)
                         - _log_one_plus_exp((spread_EFn - energies[spread_bin]) / kT))
        supply = np.bincount(spread_bin, weights=share * spread_supply, minlength=num_energies)
        spread = Struct(tau=tau, bin=spread_bin, sub=spread_sub, share=share, turning=turning, x_nm=spread_x,
                        cell=spread_cell, weight=spread_weight, EFn_eV=spread_EFn, supply=spread_supply,
                        EFn_step=EFn[spread_cell + 1] - EFn[spread_cell],
                        theta=theta, beyond=beyond, total_theta=total_theta)
    current = prefactor * transmission * supply * bin_width
    out = Struct(energies_eV=energies, bin_width_eV=bin_width, transmission=transmission, supply=supply,
                 current_A_cm2=current, exit_x_nm=exit_x, exit_cell=exit_cell, exit_weight=exit_weight,
                 EFn_exit_eV=EFn_exit, top_eV=top, floor_eV=floor, num_nodes=num_nodes, spread=spread)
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
    if spread is not None:
        # the per-exit derivatives are taken in tunneling_source
        # (_spread_source); here only what they need
        spread.dscale_db = prefactor * (dP_db * bin_width[:, None] + transmission[:, None] * dwidth_db)
        spread.dtop_db = dtop_db
        spread.fractions = fractions
        spread.inverse_root = inverse_root
        spread.kappa_scale = kappa_scale
        spread.cells = cells
        spread.left_weight = left_weight
        spread.right_weight = right_weight
        spread.u_eff = u_eff
        spread.positions = positions
        spread.prefactor = prefactor
        spread.kT = kT
        return out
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
                         (with schottky_tunneling_exit_spread: the sum over the
                         bin's shares of share x supply at the share's exit;
                         exit_x_um, exit_cell and EFn_exit_eV stay those of the
                         deepest exit)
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
    cell (with schottky_tunneling_exit_spread: every share of the bin at its
    own exit point, see the module text).  Returns a Struct over the nodes 0..m of the cells within the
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
    if core.spread is not None:
        return _spread_source(core, x_nm, T, conditions, need_derivatives, constants)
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


def _forward_current(core, T, conditions, constants):
    # the metal-to-semiconductor part of the net current alone (no backflow)
    kT = KB_EV * T
    richardson = _constants(conditions, constants)[2]
    bins = np.nonzero(core.exit_cell >= 0)[0]
    return float((richardson * T ** 2 / kT * core.transmission[bins]
                  * _log_one_plus_exp(-core.energies_eV[bins] / kT) * core.bin_width_eV[bins]).sum())


def _face_sum(by_cell, at_cell):
    # flux across face j: what leaves in cells beyond j, plus at_cell[j]
    beyond = np.zeros_like(by_cell)
    beyond[:-1] = np.cumsum(by_cell[::-1], axis=0)[::-1][1:]
    return beyond + at_cell


def _spread_source(core, x_nm, T, conditions, need_derivatives, constants):
    """tunneling_source with the smooth exit (schottky_tunneling_exit_spread):
    every share of every bin is put at its own exit point."""
    sp = core.spread
    num_nodes = core.num_nodes
    num_faces = num_nodes - 1
    kT = KB_EV * T
    prefactor = _constants(conditions, constants)[2] * T ** 2 / kT
    scale = prefactor * core.transmission * core.bin_width_eV / Q   # electrons per cm2 per s per unit supply
    amount = scale[sp.bin] * sp.share * sp.supply                     # electrons per cm2 per s at each exit
    generation = (np.bincount(sp.cell, weights=amount * (1.0 - sp.weight), minlength=num_nodes)
                  + np.bincount(sp.cell + 1, weights=amount * sp.weight, minlength=num_nodes))
    face_flux = _face_sum(np.bincount(sp.cell, weights=amount, minlength=num_faces),
                          np.bincount(sp.cell, weights=amount * sp.weight, minlength=num_faces))
    out = Struct(generation=generation, face_flux=face_flux, J_net_A_cm2=float(core.current_A_cm2.sum()),
                 J_forward_A_cm2=_forward_current(core, T, conditions, constants), num_nodes=num_nodes,
                 floor_eV=float(core.floor_eV))
    if not need_derivatives:
        return out
    tau = sp.tau
    energies = core.energies_eV
    num_bins = energies.size
    num_cells = num_nodes - 1
    rows_all = 3 * num_nodes             # generation, face flux by cell, face flux at the cell
    num_sub = sp.theta.shape[1]
    sub_points = num_sub // num_cells
    k = sp.bin
    t = sp.sub
    share = sp.share
    cell = sp.cell
    weight = sp.weight
    supply = sp.supply
    c_t = sp.cells[t]
    # every derivative of an exit's amount is put into the three outputs by
    # four row patterns: (output row, factor, factor of the moved exit)
    patterns = ((cell, 1.0 - weight, -1.0), (cell + 1, weight, 1.0),
                (num_nodes + cell, np.ones(k.size), 0.0), (2 * num_nodes + cell, weight, 1.0))
    by_bin = {'scale': np.zeros(num_bins * rows_all), 'spread': np.zeros(num_bins * rows_all)}
    at_top = np.zeros(rows_all)
    columns_b = np.zeros(rows_all * num_nodes)
    columns_f = np.zeros(rows_all * num_nodes)
    masked = np.zeros(num_bins * rows_all * num_nodes)

    def add_by_bin(name, value, select=slice(None)):
        for rows, factor, _ in patterns:
            by_bin[name] += np.bincount(k[select] * rows_all + rows[select], weights=factor[select] * value,
                                        minlength=num_bins * rows_all)

    def add_at_top(value, select=slice(None)):
        nonlocal at_top
        for rows, factor, _ in patterns:
            at_top = at_top + np.bincount(rows[select], weights=factor[select] * value, minlength=rows_all)

    def add_columns(target, value, column, select=slice(None), moved=None):
        for rows, factor, moved_factor in patterns:
            row_value = factor[select] * value if moved is None else factor[select] * value + moved_factor * moved
            target += np.bincount(rows[select] * num_nodes + column, weights=row_value,
                                  minlength=rows_all * num_nodes)

    # per bin: kappa dx/sqrt(U - E) at every sub-point, its node sums and
    # its sums beyond each sub-point (all of them, and within its own cell)
    kir = sp.kappa_scale * sp.inverse_root
    kir_left = kir * sp.left_weight[None, :]
    kir_right = kir * sp.right_weight[None, :]
    node_sum = np.zeros((num_bins, num_nodes))
    node_sum[:, :num_cells] += kir_left.reshape(num_bins, num_cells, sub_points).sum(axis=2)
    node_sum[:, 1:] += kir_right.reshape(num_bins, num_cells, sub_points).sum(axis=2)
    kir_total = kir.sum(axis=1)
    kir_beyond = np.cumsum(kir[:, ::-1], axis=1)[:, ::-1] - kir

    def beyond_in_cell(values):
        cells3 = values.reshape(num_bins, num_cells, sub_points)
        return (np.cumsum(cells3[:, :, ::-1], axis=2)[:, :, ::-1] - cells3).reshape(num_bins, num_sub)

    left_beyond = beyond_in_cell(kir_left)
    right_beyond = beyond_in_cell(kir_right)
    left_in_cell = np.zeros((num_bins, num_cells + 1))
    left_in_cell[:, :num_cells] = kir_left.reshape(num_bins, num_cells, sub_points).sum(axis=2)
    total = sp.total_theta[k]
    share_beta = np.exp(-(sp.beyond[k, t] + sp.theta[k, t]) / tau) / (tau * -np.expm1(-total / tau))
    gamma = 1.0 / (tau * np.expm1(total / tau))
    fraction = sp.fractions[k]
    back = _sigmoid((sp.EFn_eV - energies[k]) / kT)
    forward = _sigmoid(-energies[k] / kT)
    amount_scale = share * supply           # amount = scale_k * share * supply
    m = scale[k] * supply                   # amount per unit share

    # through the bin's transmission and width
    add_by_bin('scale', amount_scale)
    # through the shares: d share = -(share/tau) d R_t + share beta d theta_t - gamma share d Theta
    s = -m * share / tau
    ahead = c_t + 2
    inside = ahead < num_nodes
    for rows, factor, _ in patterns:
        masked += np.bincount((k[inside] * rows_all + rows[inside]) * num_nodes + ahead[inside],
                              weights=factor[inside] * s[inside], minlength=num_bins * rows_all * num_nodes)
    add_columns(columns_b, s * left_beyond[k, t], c_t)
    add_columns(columns_b, s * (right_beyond[k, t] + left_in_cell[k, c_t + 1]), c_t + 1)
    add_columns(columns_b, m * share_beta * kir_left[k, t], c_t)
    add_columns(columns_b, m * share_beta * kir_right[k, t], c_t + 1)
    add_by_bin('spread', -m * gamma * share)
    add_at_top(fraction * (m * share / tau * kir_beyond[k, t] - m * share_beta * kir[k, t]
                           + m * gamma * share * kir_total[k]))
    # through the supply: the energy (with the barrier top) and E_Fn at the exit
    add_at_top(scale[k] * share * (back - forward) * fraction / kT)
    add_columns(columns_f, -scale[k] * share * back * (1.0 - weight) / kT, cell)
    add_columns(columns_f, -scale[k] * share * back * weight / kT, cell + 1)
    # through the exit point of the turning points (the others are fixed)
    turn = np.nonzero(sp.turning)[0]
    if turn.size:
        i = t[turn]
        q = sp.u_eff[i] - energies[k[turn]]
        drop = sp.u_eff[i] - sp.u_eff[i + 1]
        geometry = (sp.positions[i + 1] - sp.positions[i]) / (x_nm[cell[turn] + 1] - x_nm[cell[turn]]) / drop ** 2
        through_supply = -scale[k[turn]] * share[turn] * back[turn] * sp.EFn_step[turn] / kT
        moved = amount[turn]
        for column, part in ((sp.cells[i], (energies[k[turn]] - sp.u_eff[i + 1]) * sp.left_weight[i]),
                             (sp.cells[i] + 1, (energies[k[turn]] - sp.u_eff[i + 1]) * sp.right_weight[i]),
                             (sp.cells[i + 1], q * sp.left_weight[i + 1]),
                             (sp.cells[i + 1] + 1, q * sp.right_weight[i + 1])):
            add_columns(columns_b, through_supply * geometry * part, column, turn, moved * geometry * part)
        top_part = -geometry * drop * fraction[turn]
        for rows, factor, moved_factor in patterns:
            at_top += np.bincount(rows[turn], weights=(factor[turn] * through_supply + moved_factor * moved) * top_part,
                                  minlength=rows_all)
    result_b = (columns_b.reshape(rows_all, num_nodes) + at_top[:, None] * sp.dtop_db[None, :]
                + by_bin['scale'].reshape(num_bins, rows_all).T @ (sp.dscale_db / Q)
                + by_bin['spread'].reshape(num_bins, rows_all).T @ node_sum
                + np.einsum('brn,bn->rn', np.cumsum(masked.reshape(num_bins, rows_all, num_nodes), axis=2),
                            node_sum))
    result_f = columns_f.reshape(rows_all, num_nodes)
    out.dgeneration_db = result_b[:num_nodes]
    out.dgeneration_df = result_f[:num_nodes]
    out.dface_flux_db = _face_sum(result_b[num_nodes:num_nodes + num_faces],
                                  result_b[2 * num_nodes:2 * num_nodes + num_faces])
    out.dface_flux_df = _face_sum(result_f[num_nodes:num_nodes + num_faces],
                                  result_f[2 * num_nodes:2 * num_nodes + num_faces])
    return out
