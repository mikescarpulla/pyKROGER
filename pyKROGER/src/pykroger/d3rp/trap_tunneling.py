"""Trap-assisted tunneling: traps near the left Schottky contact exchange
electrons with the metal by tunneling, and the electron and hole emission
and capture of chosen traps is raised by the electric field (Hurkx).

Both are off by default.  MATLAB twins: D3RP/D3RP_trap_tunneling_setup.m,
D3RP_trap_tunneling_terms.m, D3RP_field_enhancement_setup.m,
D3RP_field_enhancement_factor.m.

Exchange with the metal (conditions.schottky_trap_tunneling_reactions)
-----------------------------------------------------------------------
Each named reaction is an electron capture X + e -> X- (one band electron
and one other reactant, one product).  A trap X- / X at a node within
schottky_trap_tunneling_depth_nm of the contact (default 20 nm) trades an
electron with the metal at its own level, through the barrier between the
metal and the trap:

    R = M kf Nc P(E_T, x) [c_X f_m - c_X- (1 - f_m)]    (cm^-3 s^-1, metal -> trap)

kf (cm3/s) and K = kb/kf (cm^-3) are the reaction's own rate constants, Nc
the effective density of states of the electrons, M the coupling multiplier
schottky_trap_tunneling_coupling (default 1).  The metal is treated as Nc
states at the trap level, occupied with the metal's Fermi level:

    f_m = a_m/(K + a_m),   a_m = Nc exp(-b/kT),   b = E_c(x) - E_F(metal)

a_m is the electron activity (n e^delta) the node would have if E_Fn were the
metal Fermi level, so R vanishes when the trap is in equilibrium with the
metal (zero bias: no current).  The trap level is E_T - E_F(metal) = b +
kT ln(K/Nc).  P is the WKB transmission from the metal to the trap's node,

    P = exp(-2 int_0^x sqrt(2 m (U(x') - E_T))/hbar dx')  over U > E_T,

with U(x) = b(x) - q/(16 pi eps x) the image-force lowered barrier of
d3rp.schottky_tunneling (same mass schottky_tunneling_mass, same eps
schottky_ifl_eps_r, the barrier linear in each cell, midpoint sub-points).
The trap and its filled state are ordinary species: they may move, and their
charge is in the Poisson equation, so traps that drift to the contact change
both the barrier and the exchange.  The electrons cross the faces between
the contact and the trap's node: they are part of the total current.

Field enhancement (conditions.trap_field_enhancement_reactions)
---------------------------------------------------------------
Each named reaction is a capture of one band carrier by one other reactant
(SRH_e or SRH_h form).  Its forward and backward rates are both multiplied
by 1 + Gamma (Hurkx, Klaassen and Knuvers, IEEE Trans. Electron Devices 39,
331 (1992), https://doi.org/10.1109/16.121690), so detailed balance holds:

    Gamma = int_0^{dE/kT} exp(u - K u^{3/2}) du,
    K = (4/3) sqrt(2 m (kT)^3)/(q hbar F),

dE the depth of the level from the carrier's band, dE = -kT ln(K_r/N) with
K_r = kb/kf of the reaction and N the carrier's effective density of states,
F the field at the node (central difference), m the tunneling mass
trap_field_enhancement_mass_electron (default schottky_tunneling_mass) or
trap_field_enhancement_mass_hole (default schottky_tunneling_mass_hole;
d3rp.barrier.tunneling_mass).  The integral is taken where the integrand
lives (hurkx_gamma_with_depth): 8 panels of 16-point Gauss-Legendre around
the maximum of u - K u^{3/2} (inside [0, dE/kT] or at its end), in
v = sqrt(u) so that the u^{3/2} at u = 0 does not slow it; relative error
below 1e-13 (the former 1600-interval Simpson rule over the whole range was
good to 2e-7 and took most of the run time of a junction with field
enhancement on).
"""

import numpy as np

from ..struct import Struct
from .schottky import EPS0, HBAR, M0, Q
from .schottky_tunneling import _sigmoid, _sub_points

DEFAULT_DEPTH_NM = 20.0
DEFAULT_SUB_POINTS = 8
# the Hurkx and Poole-Frenkel factors take the field F through
# F_eff = F^2/sqrt(F^2 + F0^2), F0 = SMALLEST_FIELD_V_CM: the same as |F| to
# F0^2/(2 F^2) (5e-11 at 1e5 V/cm) and smooth through F = 0, where the
# factors' own slopes are infinite; a hard cut at F0 made the capture rates
# jump by ~3e-4 where the field crosses zero, which stalled Newton
SMALLEST_FIELD_V_CM = 1.0
# the Hurkx integral: panel ends at these multiples of the width around the
# maximum, and the 16-point Gauss-Legendre rule (nodes and weights of
# x >= 0; the rule is symmetric) on each panel
HURKX_PANEL_ENDS = np.array([-30.0, -12.0, -6.0, -3.0, 0.0, 3.0, 6.0, 12.0, 30.0])
_GAUSS_NODES = np.array([0.09501250983763744, 0.2816035507792589, 0.45801677765722737, 0.6178762444026438,
                         0.755404408355003, 0.8656312023878318, 0.9445750230732326, 0.9894009349916499])
_GAUSS_WEIGHTS = np.array([0.18945061045506864, 0.18260341504492364, 0.16915651939500265, 0.1495959888165767,
                           0.12462897125553407, 0.0951585116824926, 0.062253523938647456, 0.027152459411754176])
GAUSS_NODES = np.concatenate([-_GAUSS_NODES[::-1], _GAUSS_NODES])
GAUSS_WEIGHTS = np.concatenate([_GAUSS_WEIGHTS[::-1], _GAUSS_WEIGHTS])


def _names(value):
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value else []
    return [str(v) for v in np.atleast_1d(np.asarray(value, dtype=object)).ravel() if str(v)]


def _number(conditions, field, default):
    value = conditions.get(field, None)
    if value is None:
        return default
    array = np.atleast_1d(np.asarray(value, dtype=float)).ravel()
    return float(array[0]) if array.size else default


def _capture_parts(model, r):
    """(band carrier, other reactant, product) of a capture reaction r, or None."""
    rx = model.rx
    reactants = np.asarray(rx.reac[r], dtype=int)
    products = np.asarray(rx.prod[r], dtype=int)
    carrier = int(rx.jb[r]) if int(rx.rcode[r]) == 3 else -1
    if reactants.size != 2 or products.size != 1:
        return None
    if carrier < 0:
        band = [int(k) for k in reactants if int(k) in (int(model.ie), int(model.ih))]
        if len(band) != 1:
            return None
        carrier = int(band[0])
    others = [int(k) for k in reactants if int(k) != carrier]
    if len(others) != 1:
        return None
    return carrier, others[0], int(products[0])


def _reaction_index(model, name, field):
    labels = list(model.rx.label)
    if name not in labels:
        raise ValueError(f'conditions.{field}: no simulated reaction named {name}')
    return labels.index(name)


def trap_tunneling_setup(model, conditions, mesh, barrier=None):
    """The metal-trap exchange of conditions.schottky_trap_tunneling_reactions
    at one barrier (pykroger.d3rp.barrier; default: the left electron barrier):
    the reactions that capture the barrier's carrier (None when there are
    none)."""
    from .barrier import frame_positions_nm, make_barrier
    field = 'schottky_trap_tunneling_reactions'
    names = _names(conditions.get(field, None))
    if not names:
        return None
    if barrier is None:
        barrier = make_barrier(model, conditions, 'left electron')
    carrier_species = int(barrier.species)
    reactions, traps, filled, kept = [], [], [], []
    for name in names:
        r = _reaction_index(model, name, field)
        parts = _capture_parts(model, r)
        if parts is None or parts[0] not in (int(model.ie), int(model.ih)):
            raise ValueError(f'conditions.{field}: reaction {name} is not an electron capture X + e -> X- '
                             'or a hole capture X + h -> X+')
        if parts[0] != carrier_species:
            continue
        reactions.append(r)
        traps.append(parts[1])
        filled.append(parts[2])
        kept.append(name)
    if not reactions:
        return None
    reactions = np.array(reactions, dtype=int)
    depth_nm = _number(conditions, 'schottky_trap_tunneling_depth_nm', DEFAULT_DEPTH_NM)
    x_nm = frame_positions_nm(barrier, mesh.x)
    num_nodes = int(np.searchsorted(x_nm, depth_nm, side='right'))
    num_nodes = min(max(num_nodes, 2), x_nm.size)
    return Struct(reactions=reactions, trap=np.array(traps, dtype=int), filled=np.array(filled, dtype=int),
                  ln_kf=np.asarray(model.rx.lkf, dtype=float)[reactions],
                  ln_K=(np.asarray(model.rx.lkb, dtype=float) - np.asarray(model.rx.lkf, dtype=float))[reactions],
                  ln_N=float(model.lnN[carrier_species]), depth_nm=depth_nm, num_nodes=num_nodes,
                  coupling=_number(conditions, 'schottky_trap_tunneling_coupling', 1.0),
                  sub_points=DEFAULT_SUB_POINTS, names=kept, barrier=barrier)


def trap_tunneling_setups(model, conditions, mesh):
    """One trap_tunneling_setup for every barrier of conditions.schottky_barriers
    that has reactions; an error for a reaction whose carrier has no barrier."""
    from .barrier import schottky_barriers
    names = _names(conditions.get('schottky_trap_tunneling_reactions', None))
    if not names:
        return []
    barriers = schottky_barriers(model, conditions)
    setups = [trap_tunneling_setup(model, conditions, mesh, barrier) for barrier in barriers]
    setups = [setup for setup in setups if setup is not None]
    covered = {name for setup in setups for name in setup.names}
    missing = [name for name in names if name not in covered]
    if missing:
        raise ValueError('conditions.schottky_trap_tunneling_reactions: no barrier in conditions.schottky_barriers '
                         f'(default left electron) has the carrier of reaction(s) {", ".join(missing)}')
    return setups


def trap_tunneling_terms(setup, x_nm, barrier, c_trap, c_filled, volume, T, conditions, need_derivatives,
                         node_shifts=None):
    """The metal-trap exchange at the frame nodes 0..m-1 within the depth (m =
    setup.num_nodes), in the frame of setup.barrier (pykroger.d3rp.barrier).

    x_nm: node positions from the contact (nm); barrier: the barrier b = s
    (E_band - E_F(metal)) at the nodes (eV); c_trap, c_filled: the trap
    species and their filled states (reactions x m, cm^-3); volume: control
    volumes of the nodes 0..m-1 (cm).  Returns a Struct:
      rate        R (reactions x m, cm^-3 s^-1, metal -> trap)
      face_flux   carriers from the metal across the frame faces 0..m-2 (1/(cm2 s))
      J_A_cm2     the net exchange current of the traps beyond the contact
                  node, q e sum R V over the nodes 1..m-1 (A/cm2, q the
                  carrier's charge: -1 electrons, +1 holes): the part of the
                  current that the tunneling carries across the first face.
                  The traps at the contact node exchange with the metal
                  too, but that loop (metal, traps and the carriers the
                  contact holds there) crosses no face
      level_eV    s (E_T - E_F(metal)) (reactions x m)
      transmission P (reactions x m)
    and with need_derivatives: drate_db (reactions x m x m), drate_dtrap and
    drate_dfilled (reactions x m).

    node_shifts (position-dependent levels, d3rp.layer_bands and
    d3rp.image_potential; None: the material values at every node): a Struct
    with ln_K (reactions x m, ln K + sum_i S_ir s_i at the nodes), ln_N (m,
    ln N of the carrier at the nodes) and image (m, eV, the carrier's image
    energy image_g, which the barrier b leaves out).  The trap level is
    E_T = b + image + kT (ln K - ln N): its depth below the local band
    follows the shifts of the trap's own charge states."""
    mass = float(setup.barrier.constants.mass)
    eps_r = float(setup.barrier.constants.eps_r)
    kB_eV = conditions.kB
    kT = kB_eV * T
    m = setup.num_nodes
    nodes_x = np.asarray(x_nm, dtype=float)[:m]
    b = np.asarray(barrier, dtype=float)[:m]
    # sub-points of the cells between the nodes 0..m-1
    positions, lengths, cells, right_weight = _sub_points(nodes_x, np.inf, setup.sub_points)
    left_weight = 1.0 - right_weight
    u = left_weight * b[cells] + right_weight * b[cells + 1]
    image = Q / (16.0 * np.pi * eps_r * EPS0 * positions * 1e-9)
    u_eff = u - image
    kappa_scale = np.sqrt(2.0 * mass * M0 * Q) / HBAR * 1e-9
    R_count = setup.reactions.size
    if node_shifts is None:
        ln_K = setup.ln_K[:, None]
        ln_N = np.full(m, setup.ln_N)
        b_full = b
    else:
        ln_K = np.asarray(node_shifts.ln_K, dtype=float)[:, :m]
        ln_N = np.asarray(node_shifts.ln_N, dtype=float)[:m]
        b_full = b + np.asarray(node_shifts.image, dtype=float)[:m]
    ln_activity = ln_N[None, :] - b_full[None, :] / kT
    occupancy = _sigmoid(ln_activity - ln_K)                       # f_m
    level = b_full[None, :] + kT * (ln_K - ln_N[None, :])        # E_T - E_F(metal)
    # sub-points between the metal and node j: those in cells < j
    before = cells[None, :] < np.arange(m)[:, None]                 # m x S
    excess = u_eff[None, None, :] - level[:, :, None]               # R x m x S
    forbidden = (excess > 0) & before[None, :, :]
    root = np.sqrt(np.where(forbidden, excess, 0.0))
    exponent = 2.0 * kappa_scale * (root * lengths[None, None, :]).sum(axis=2)
    transmission = np.exp(-exponent)
    prefactor = setup.coupling * np.exp(setup.ln_kf[:, None] + ln_N[None, :])
    balance = c_trap * occupancy - c_filled * (1.0 - occupancy)
    rate = prefactor * transmission * balance
    per_area = rate * np.asarray(volume, dtype=float)[None, :m]
    node_flux = per_area.sum(axis=0)
    face_flux = np.cumsum(node_flux[::-1])[::-1][1:]               # face k: nodes j > k
    out = Struct(rate=rate, face_flux=face_flux, J_A_cm2=float(setup.barrier.charge * conditions.q * node_flux[1:].sum()),
                 level_eV=level,
                 transmission=transmission, num_nodes=m)
    if not need_derivatives:
        return out
    # d exponent_j / d b_k: through U at the sub-points and through E_T (= b_j + const)
    inverse_root = np.where(forbidden, lengths[None, None, :] / np.where(forbidden, root, 1.0), 0.0)
    dexponent_db = np.zeros((R_count, m, m))
    np.add.at(dexponent_db, (slice(None), slice(None), cells), kappa_scale * inverse_root * left_weight)
    np.add.at(dexponent_db, (slice(None), slice(None), cells + 1), kappa_scale * inverse_root * right_weight)
    diagonal = np.arange(m)
    dexponent_db[:, diagonal, diagonal] -= kappa_scale * inverse_root.sum(axis=2)
    drate_db = -(prefactor * balance * transmission)[:, :, None] * dexponent_db
    doccupancy_db = -occupancy * (1.0 - occupancy) / kT
    drate_db[:, diagonal, diagonal] += prefactor * transmission * (c_trap + c_filled) * doccupancy_db
    out.drate_db = drate_db
    out.drate_dtrap = prefactor * transmission * occupancy
    out.drate_dfilled = -prefactor * transmission * (1.0 - occupancy)
    return out


def trap_node_shifts(setup, model, band_shift, nodes):
    """The node_shifts of trap_tunneling_terms at the device nodes (frame
    order) of setup, or None without a band profile (band_shift None, the
    shifts s of d3rp.layer_bands.node_shift)."""
    profile = model.get('band_profile', None)
    if band_shift is None or profile is None:
        return None
    nodes = np.asarray(nodes, dtype=int)
    carrier = int(setup.barrier.species)
    image_g = profile.get('image_g', None)
    return Struct(ln_K=setup.ln_K[:, None] + (model.rx.S.T @ band_shift)[setup.reactions][:, nodes],
                  ln_N=setup.ln_N + profile.shift_lnN[carrier, nodes],
                  image=np.zeros(nodes.size) if image_g is None else image_g[carrier, nodes])


def field_enhancement_setup(model, conditions):
    """The field dependence of the rates of chosen capture reactions: the
    Hurkx enhancement of conditions.trap_field_enhancement_reactions and the
    Poole-Frenkel lowering of conditions.trap_poole_frenkel_reactions (None
    when there are none).  A reaction may be in both lists."""
    hurkx_field = 'trap_field_enhancement_reactions'
    pf_field = 'trap_poole_frenkel_reactions'
    hurkx_names = _names(conditions.get(hurkx_field, None))
    pf_names = _names(conditions.get(pf_field, None))
    if not hurkx_names and not pf_names:
        return None
    names = list(hurkx_names) + [name for name in pf_names if name not in hurkx_names]
    ie = int(model.ie)
    ih = int(model.ih) if 'ih' in model else -1
    reactions, depth, mass, carriers = [], [], [], []
    from .barrier import tunneling_mass
    kT = conditions.kB * conditions.T_anneal
    hurkx = np.array([name in hurkx_names for name in names], dtype=bool)
    poole_frenkel = np.array([name in pf_names for name in names], dtype=bool)
    mass_electron = tunneling_mass(conditions, 'electron', 'trap_field_enhancement_mass_electron') if np.any(hurkx) \
        else np.nan
    mass_hole = tunneling_mass(conditions, 'hole', 'trap_field_enhancement_mass_hole') if np.any(hurkx) else np.nan
    for k, name in enumerate(names):
        field = hurkx_field if hurkx[k] else pf_field
        r = _reaction_index(model, name, field)
        parts = _capture_parts(model, r)
        if parts is None or parts[0] not in (ie, ih):
            raise ValueError(f'conditions.{field}: reaction {name} is not the capture of a band carrier by a trap')
        carrier = parts[0]
        ln_K = float(model.rx.lkb[r] - model.rx.lkf[r])
        reactions.append(r)
        carriers.append(carrier)
        depth.append(-kT * (ln_K - float(model.lnN[carrier])))
        mass.append(mass_electron if carrier == ie else mass_hole)
    mass = np.array(mass, dtype=float)
    if np.any(~(mass[hurkx] > 0)):
        raise ValueError(f'conditions.{hurkx_field}: the tunneling mass of a carrier is missing '
                         '(trap_field_enhancement_mass_electron / _hole)')
    eps_r = float(conditions.get('trap_poole_frenkel_eps_r', None) or conditions.eps_r)
    if np.any(poole_frenkel) and not eps_r > 0:
        raise ValueError('conditions.trap_poole_frenkel_eps_r: the relative permittivity must be positive')
    # Poole-Frenkel lowering dE = sqrt(q F/(pi eps0 eps_r)) (eV, F in V/m):
    # dE = beta sqrt(F) with F in V/cm
    beta = float(np.sqrt(Q * 100.0 / (np.pi * EPS0 * eps_r)))
    return Struct(reactions=np.array(reactions, dtype=int), depth_eV=np.array(depth), mass=mass, names=names,
                  carrier=np.array(carriers, dtype=int), hurkx=hurkx, poole_frenkel=poole_frenkel,
                  poole_frenkel_beta=beta)


def node_depths(setup, model, kT):
    """The level depths of the reactions of a field_enhancement_setup at
    every node (reactions x J, eV) with the position-dependent levels of the
    band profile (d3rp.layer_bands, d3rp.image_potential), or None without a
    profile: depth - kT (sum_i S_ir s_i - dln N_carrier), the depth below the
    local band of the carrier, which follows the shifts of the trap's own
    charge states."""
    from .layer_bands import node_shift
    profile = model.get('band_profile', None)
    if profile is None:
        return None
    shift = node_shift(model, kT)
    delta_ln_K = (model.rx.S.T @ shift)[setup.reactions]
    return setup.depth_eV[:, None] - kT * (delta_ln_K - profile.shift_lnN[setup.carrier])


def hurkx_gamma(depth_eV, field_V_cm, mass, kT):
    """Gamma and dGamma/dF (per V/cm) of Hurkx et al. for one level depth
    (eV), the fields at the nodes (V/cm), the tunneling mass / m0 and kT (eV)."""
    gamma, dgamma, _ = hurkx_gamma_with_depth(depth_eV, field_V_cm, mass, kT)
    return gamma, dgamma


def smooth_field(field_V_cm):
    """F_eff = F^2/sqrt(F^2 + F0^2) and dF_eff/d|F| (F0 = SMALLEST_FIELD_V_CM):
    the field magnitude that the Hurkx and Poole-Frenkel factors take."""
    magnitude = np.abs(np.asarray(field_V_cm, dtype=float))
    square = magnitude ** 2 + SMALLEST_FIELD_V_CM ** 2
    effective = magnitude ** 2 / np.sqrt(square)
    derivative = magnitude * (magnitude ** 2 + 2.0 * SMALLEST_FIELD_V_CM ** 2) / square ** 1.5
    return effective, derivative


def hurkx_gamma_with_depth(depth_eV, field_V_cm, mass, kT):
    """Gamma, dGamma/dF (per V/cm) and dGamma/d depth (per eV) of Hurkx et al.
    for the level depth (eV; one value or one per node), the fields at the
    nodes (V/cm), the tunneling mass / m0 and kT (eV).  The field enters as
    F_eff (smooth_field)."""
    field, dfield = smooth_field(np.atleast_1d(np.asarray(field_V_cm, dtype=float)))
    depth = np.broadcast_to(np.asarray(depth_eV, dtype=float), field.shape)
    gamma = np.zeros(field.size)
    dgamma = np.zeros(field.size)
    dgamma_ddepth = np.zeros(field.size)
    # Gamma ~ (F_eff)^(2/3) below 1e-30 V/cm: zero there
    on = (field > 1e-30) & (depth > 0)
    if not np.any(on):
        return gamma, dgamma, dgamma_ddepth
    upper = depth[on] / kT
    kT_J = kT * Q
    K = 4.0 / 3.0 * np.sqrt(2.0 * mass * M0 * kT_J ** 3) / (Q * HBAR * field[on] * 100.0)
    # the integrand exp(u - K u^1.5) peaks at u = (2/(3K))^2, or at the upper
    # end when that is beyond it; its width there: the curvature
    # 1/sqrt(9 K^2/8) at a peak, K^(-2/3) for the fall exp(-K u^1.5) at high
    # K, and 1/slope where it still rises at the upper end
    peak = (2.0 / (3.0 * K)) ** 2
    width = np.maximum(1.0 / (np.sqrt(1.125) * K), K ** (-2.0 / 3.0))
    at_end = peak >= upper
    centre = np.where(at_end, upper, peak)
    slope = 1.0 - 1.5 * K * np.sqrt(upper)
    width = np.where(at_end & (slope > 0), np.minimum(width, 1.0 / np.maximum(slope, 1e-300)), width)
    ends = np.clip(centre[:, None] + width[:, None] * HURKX_PANEL_ENDS[None, :], 0.0, upper[:, None])
    # panels in v = sqrt(u): the integrand 2 v exp(v^2 - K v^3) is smooth at 0
    ends = np.sqrt(ends)
    half = 0.5 * (ends[:, 1:] - ends[:, :-1])
    middle = 0.5 * (ends[:, 1:] + ends[:, :-1])
    v = middle[:, :, None] + half[:, :, None] * GAUSS_NODES[None, None, :]
    u = v * v
    weights = 2.0 * v * half[:, :, None] * GAUSS_WEIGHTS[None, None, :]
    integrand = np.exp(u - K[:, None, None] * u * v)
    gamma[on] = np.sum(integrand * weights, axis=(1, 2))
    dgamma[on] = (K / field[on]) * np.sum(integrand * u * v * weights, axis=(1, 2)) * dfield[on]
    dgamma_ddepth[on] = np.exp(upper - K * upper ** 1.5) / kT
    return gamma, dgamma, dgamma_ddepth


def node_field(phi, x_cm, kT):
    """The field at the nodes (V/cm, central difference; one-sided at the ends)
    and its derivatives with respect to phi at the left and right neighbours
    (index arrays of those neighbours)."""
    phi = np.asarray(phi, dtype=float)
    x = np.asarray(x_cm, dtype=float)
    J = phi.size
    left = np.maximum(np.arange(J) - 1, 0)
    right = np.minimum(np.arange(J) + 1, J - 1)
    span = x[right] - x[left]
    field = -kT * (phi[right] - phi[left]) / span
    dfield_dright = -kT / span
    dfield_dleft = kT / span
    return field, left, right, dfield_dleft, dfield_dright


def field_enhancement_factors(setup, phi, x_cm, conditions, depth_nodes=None):
    """The factors of the forward (capture) and backward (emission) rates of
    the reactions of setup (reactions x J) and their derivatives with
    respect to phi at the left and right neighbour of each node:
    (forward, dforward_dleft, dforward_dright, left, right, backward,
    dbackward_dleft, dbackward_dright).  Hurkx: both times 1 + Gamma(F);
    Poole-Frenkel: the emission also times exp(dE/kT), dE = beta sqrt(F_eff) (smooth_field)
    (at most the depth), and Gamma at the lowered depth.  depth_nodes
    (reactions x J, eV; node_depths) gives the depth at every node, else
    setup.depth_eV holds at every node."""
    kT = conditions.kB * conditions.T_anneal
    field, left, right, dfield_dleft, dfield_dright = node_field(phi, x_cm, kT)
    R_count = setup.reactions.size
    J = field.size
    forward = np.ones((R_count, J))
    dforward = np.zeros((R_count, J))
    backward = np.ones((R_count, J))
    dbackward = np.zeros((R_count, J))
    magnitude = np.abs(field)
    sign = np.sign(field)
    hurkx = setup.get('hurkx', np.ones(R_count, dtype=bool))
    poole_frenkel = setup.get('poole_frenkel', np.zeros(R_count, dtype=bool))
    for k in range(R_count):
        depth = np.full(J, setup.depth_eV[k]) if depth_nodes is None else np.asarray(depth_nodes[k], dtype=float)
        lowering = np.zeros(J)
        dlowering = np.zeros(J)
        if poole_frenkel[k]:
            # dE = beta sqrt(F_eff) (smooth_field), at most the depth
            effective, deffective = smooth_field(magnitude)
            root = np.sqrt(effective)
            lowering = setup.poole_frenkel_beta * root
            below = (lowering < depth) & (root > 0)
            dlowering[below] = setup.poole_frenkel_beta * deffective[below] / (2.0 * root[below])
            lowering = np.minimum(lowering, np.maximum(depth, 0.0))
        if hurkx[k]:
            gamma, dgamma, dgamma_ddepth = hurkx_gamma_with_depth(depth - lowering, magnitude,
                                                                  setup.mass[k], kT)
            forward[k] = 1.0 + gamma
            dforward[k] = dgamma - dgamma_ddepth * dlowering
        emission = np.exp(lowering / kT)
        backward[k] = forward[k] * emission
        dbackward[k] = dforward[k] * emission + backward[k] * dlowering / kT
    dforward_dleft = dforward * sign * dfield_dleft
    dforward_dright = dforward * sign * dfield_dright
    dbackward_dleft = dbackward * sign * dfield_dleft
    dbackward_dright = dbackward * sign * dfield_dright
    return forward, dforward_dleft, dforward_dright, left, right, backward, dbackward_dleft, dbackward_dright
