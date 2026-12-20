"""Isothermal time integration of KROGER.D3RP1D.

MATLAB: D3RP/D3RP_transient.m.

 - variable-step BDF2 (BDF1 for the first step, after a mesh change, or
   after repeated Newton failures)
 - damped (chord) Newton iterations on (psi/kBT, ln c) with a sparse LU
 - local error control on ln(c) (weighted by c/(c+atol)) and psi/kBT using
   the predictor-corrector difference
 - output stored exactly at conditions.t_out
 - currents: after every accepted step the conduction current density of
   every species (e*q_i*Flux_i) and the displacement current (BDF
   derivative of eps*E, the same formula as the species balances, so the
   total current is the same at every face) are recorded at the two
   outermost faces, with the face profiles at the output times
 - applied bias (bias, from d3rp.time_dependent, KROGER.D3RP1D-TD): the
   floating-potential row becomes the external circuit
   vR = (V(t) - R_s*J)/kBT; the steps land on the breakpoints of V(t) and
   are limited to a voltage change bias.dV_max
 - light (d3rp.light): electron-hole pair generation in every control
   volume at the end of the step; the steps land on the breakpoints of the
   intensity and are limited to an intensity change light.dfactor_max
 - tunneling feedback (conditions.schottky_tunneling_feedback, full wafer):
   the electrons that tunnel through the left Schottky barrier enter the
   electron balance at their exit points (d3rp.schottky_tunneling); the
   energy floor of that source is found from the accepted state at the start
   of each step and held fixed during it, and the tunneled electrons' face
   current is part of the total current; the currents then hold J_tunneling
   (the net tunneling current, -e times the electrons from the metal),
   J_tunneling_forward (its metal-to-semiconductor part alone) and
   J_tunneling_left (its share at the first face), and J_faces J_tunneling
 - trap-assisted tunneling (conditions.schottky_trap_tunneling_reactions,
   full wafer, d3rp.trap_tunneling): traps near the left contact exchange
   electrons with the metal; their face current is part of the total
   current, and the currents hold J_trap_tunneling (-e times the electrons
   from the metal into the traps beyond the contact node: the part of the
   current that crosses the first face; the traps at the contact node
   exchange with the metal in a loop that crosses no face) and
   J_trap_tunneling_left (its share at the first face), and J_faces
   J_trap_tunneling.  Field enhancement
   (conditions.trap_field_enhancement_reactions) raises the rates of chosen
   capture reactions with the field (Hurkx), and Poole-Frenkel lowering
   (conditions.trap_poole_frenkel_reactions) raises their emission rates
 - defect generation (conditions.defect_generation, d3rp.defect_generation):
   a source of chosen species in every control volume; currents.generated
   holds the particles made in the interior nodes (cm^-2, steps x Ns)
 - after a step (jump) of the voltage, the light or a defect source the BDF
   history is restarted (BDF1, no extrapolation across the jump)
 - surface growth: for the element conditions.growth_element (e.g. Ga in
   Ga2O3) the net flux into each surface is accumulated; those atoms form
   new crystal with the ambient, so the surface advances by dN/n with
   n = sum(conditions.num_sites[conditions.growth_element_sites]).  With
   conditions.surface_growth_flag = 'On' surface nodes are added (in
   equilibrium with the ambient) or removed (keeping their non-exchanging
   species) as the surface moves.
"""

import time
import warnings

import numpy as np
import scipy.sparse as sparse
import scipy.sparse.linalg as sparse_linalg

from ..struct import Struct
from .assemble import assemble, node_matrix, tunneling_floor
from .geometry import mesh_from_nodes, surface_concentrations
from .defect_generation import defect_generation_setup, defect_generation_source, largest_factor_change
from .light import pair_species
from .barrier import contact_metal_fermi_level, schottky_barriers
from .band_to_band_tunneling import band_to_band_tunneling_setup
from .trap_tunneling import field_enhancement_setup, trap_tunneling_setups


def _lu(matrix):
    """Sparse LU with partial pivoting and no column reordering (the node-major ordering is banded)."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return sparse_linalg.splu(matrix.tocsc(), permc_spec='NATURAL', diag_pivot_thresh=1.0,
                                  options={'SymmetricMode': False})


def _index_sets(model, mesh, bcL, bcR, interface=None):
    nv = model.Ns + 1
    J = mesh.J
    is_u = np.ones((nv, J), dtype=bool)
    is_u[0, :] = False
    no_error = np.zeros((nv, J), dtype=bool)
    # a free surface Fermi level (phi_0), or phi_0 behind an interfacial layer,
    # is a dynamic unknown with error control
    phi0_free = bcL.get('EF_free', False) or (interface is not None and interface.layer is not None)
    no_error[0, 0] = not phi0_free
    no_error[1:, 0] = bcL.type == 1
    has_right = not mesh.symmetric
    if has_right:
        no_error[0, J - 1] = True
        no_error[1:, J - 1] = bcR.type == 1
    is_u = is_u.ravel(order='F')
    no_error = no_error.ravel(order='F')
    if interface is not None:
        # interface states: shifted-log sheet densities, with error control
        is_u = np.append(is_u, np.ones(interface.n_unknowns, dtype=bool))
        no_error = np.append(no_error, np.zeros(interface.n_unknowns, dtype=bool))
    if has_right:
        is_u = np.append(is_u, False)
        no_error = np.append(no_error, False)
    return is_u, ~is_u, no_error, is_u.size


def _reset_history(t, y, model, conditions, mesh, bcL, bcR, interface=None):
    ts0 = Struct(a0=1, dt=1, H=np.zeros((model.Ns, mesh.J)), HD=0)
    if interface is not None:
        ts0.interface = interface
    aux = assemble(y, model, conditions, mesh, bcL, bcR, ts0, False)[2]
    states = aux.interface_n if interface is not None else np.zeros(0)
    return [t], [y], [aux.c], [aux.D1], [aux.D_faces], [states]


def _growth_deficit(y, model, mesh, dm_growth, c0):
    """Growth-element content of the crystal relative to the perfect host (cm^-2)."""
    Y = node_matrix(y, model.Ns + 1, mesh.J)
    c = np.maximum(np.exp(Y[1:]) - c0, 0)
    return np.sum((dm_growth @ c) * mesh.V)


def _restore_charge(Y_new, volume_new, charge_before, model, c0, side):
    """Free surface Fermi level: restore the wafer's total charge after a mesh
    change or a rescaling of the dopants by a uniform relative change of the
    free electrons (or holes, if
    there are more of them) at every node but the surface node, so that the
    wafer stays neutral and no field appears at the surface (the analogue of
    the conservation fixer of the dopants)."""
    c = np.maximum(np.exp(Y_new[1:]) - c0, 0)
    excess = np.sum((model.q @ c) * volume_new) - charge_before
    inside = np.ones(c.shape[1], dtype=bool)
    inside[0 if side == 'left' else -1] = False
    band = [i for i in range(model.Ns) if model.carrier[i] >= 0 and model.car_is_band[model.carrier[i]]]
    amounts = [np.sum(c[i, inside] * volume_new[inside]) for i in band]
    i = band[int(np.argmax(amounts))]
    factor = 1 - excess / (model.q[i] * max(amounts[int(np.argmax(amounts))], 1e-300))
    factor = min(max(factor, 0.5), 2.0)
    c[i, inside] = c[i, inside] * factor
    Y_new = Y_new.copy()
    Y_new[1 + i, inside] = np.log(c[i, inside] + c0)
    return Y_new


def _insert(mesh, y, model, bc, side, h_insert, floating, c0):
    """A new surface node of freshly grown crystal in equilibrium with the ambient
    at the surface Fermi level.  With a free surface Fermi level the charge that
    the new node brings is taken back from the free carriers (_restore_charge)."""
    nv = model.Ns + 1
    J = mesh.J
    Y = node_matrix(y, nv, J)
    vR = y[-1] if floating else 0.0
    is_EF_free = bc.get('EF_free', False)
    if is_EF_free:
        c_before = np.maximum(np.exp(Y[1:]) - c0, 0)
        charge_before = np.sum((model.q @ c_before) * mesh.V)
    new_w = np.log(c0) * np.ones(model.Ns)
    dirichlet = bc.type == 1
    new_w[dirichlet] = np.log(bc.c[dirichlet] + c0)
    if side == 'left':
        column = np.concatenate([[bc.phi], new_w])
        Y = np.hstack([column[:, None], Y])
        x = np.concatenate([[mesh.x[0] - h_insert], mesh.x])
    else:
        column = np.concatenate([[bc.phi - vR], new_w])
        Y = np.hstack([Y, column[:, None]])
        x = np.concatenate([mesh.x, [mesh.x[-1] + h_insert]])
    mesh = mesh_from_nodes(mesh, x)
    if is_EF_free:
        Y = _restore_charge(Y, mesh.V, charge_before, model, c0, side)
    y = Y.ravel(order='F')
    if floating:
        y = np.append(y, vR)
    return mesh, y


def _remove(mesh, y, model, bc, side, floating, c0):
    """The surface receded past the first node: drop it, keeping the species
    that cannot leave (e.g. dopants) in the new surface node."""
    nv = model.Ns + 1
    J = mesh.J
    Y = node_matrix(y, nv, J).copy()
    vR = y[-1] if floating else 0.0
    c = np.maximum(np.exp(Y[1:]) - c0, 0)
    if side == 'left':
        j_gone, j_kept = 0, 1
        x = mesh.x[1:]
    else:
        j_gone, j_kept = J - 1, J - 2
        x = mesh.x[:-1]
    volume_old = mesh.V
    mesh2 = mesh_from_nodes(mesh, x)
    volume_kept = mesh2.V[0] if side == 'left' else mesh2.V[-1]
    keep_species = bc.type == 0
    # a free surface Fermi level: every species is merged, which conserves the
    # charge; the next step brings the surface node to the surface values
    if bc.get('EF_free', False):
        keep_species = np.ones(model.Ns, dtype=bool)
    c[keep_species, j_kept] = (c[keep_species, j_kept] * volume_old[j_kept] + c[keep_species, j_gone] * volume_old[j_gone]) / volume_kept
    dirichlet = (bc.type == 1) & ~keep_species
    c[dirichlet, j_kept] = bc.c[dirichlet]
    Y[1:] = np.log(c + c0)
    if side == 'left':
        Y[0, j_kept] = bc.phi
        Y = Y[:, 1:]
    else:
        Y[0, j_kept] = bc.phi - vR
        Y = Y[:, :-1]
    y = Y.ravel(order='F')
    if floating:
        y = np.append(y, vR)
    return mesh2, y


def _lagrange(times, values, t_new):
    out = np.zeros(values[0].shape)
    for a in range(len(times)):
        La = 1.0
        for b in range(len(times)):
            if b != a:
                La *= (t_new - times[b]) / (times[a] - times[b])
        out = out + La * values[a]
    return out


def _current_error(th_hist, Jh_hist, Sh_hist, t_new, dt, J_new, spread_new, rtol, atol):
    """Local error of the terminal current (the step control option
    current_step_control): the step's current against its extrapolation from
    the accepted steps since the last history reset (at most three, the same
    rule as the unknowns), scaled by rtol*(|J| + current_atol_A_cm2).  The
    part of the difference within the currents' own uncertainty, the spread
    of the total current between the faces of this step plus those of the
    steps extrapolated (Sh_hist) times the size of their Lagrange weights,
    is not counted: a current that the Newton
    tolerance leaves unresolved (e.g. near zero against large drift and
    diffusion currents) cannot be controlled by the step.  Zero while fewer
    than two currents are known."""
    known = [(time_point, current, spread) for time_point, current, spread
             in zip(th_hist[-3:], Jh_hist[-3:], Sh_hist[-3:]) if np.isfinite(current)]
    if len(known) < 2:
        return 0.0
    times = [time_point for time_point, _, _ in known]
    currents = [np.atleast_1d(current) for _, current, _ in known]
    J_predicted = _lagrange(times, currents, t_new)[0]
    if len(known) == 3:
        error_factor = dt / (t_new - times[0])
    else:
        error_factor = 0.5 * dt / (t_new - times[0])
    # the noise of the extrapolation: each history current enters with its
    # Lagrange weight at t_new
    weights = [np.prod([(t_new - times[j]) / (times[i] - times[j]) for j in range(len(times)) if j != i])
               for i in range(len(times))]
    uncertainty = spread_new + sum(abs(weight) * spread for weight, (_, _, spread) in zip(weights, known))
    deviation = max(abs(J_new - J_predicted) - uncertainty, 0.0)
    return deviation * error_factor / (rtol * (abs(J_new) + atol))


def transient(model, conditions, defects, mesh, bcL, bcR, Y0, bias=None, vR0=0.0, light=None, interface=None, Z0=None):
    """Integrates the anneal from the initial state Y0 (nv x J: psi/kBT, ln c).

    bias (optional, full wafer only): Struct with voltage(t) (V, left contact
    relative to the right one), breakpoints (s), dV_max (V per step), dt_max
    (s) and series_resistance (ohm cm^2); vR0: initial vR (units of kBT);
    light (optional): d3rp.light.LightSource.  interface (optional): the
    interface states (d3rp.interface_states.build_interface), with Z0 their
    starting unknowns ln(n + c0) (cm^-2); they follow the node unknowns in y.
    Returns a Struct with t (0 and conditions.t_out), Yc and Xc (unknowns and
    node positions at each output time), mesh_final, the currents (per step
    at the outer faces, per face at the output times: currents, J_faces),
    surface growth bookkeeping and solver statistics.
    """
    sv = conditions.solver
    Ns = model.Ns
    nv = Ns + 1
    floating = not mesh.symmetric
    has_right = not mesh.symmetric
    dm_growth = np.zeros(Ns)
    n_growth = 1.0
    has_growth_element = bool(conditions.get('growth_element', ''))
    if has_growth_element:
        i_growth = list(defects.element_names).index(conditions.growth_element)
        dm_growth = model.dm[:, i_growth]
        n_growth = np.sum(np.asarray(conditions.num_sites, dtype=float)[np.asarray(conditions.growth_element_sites, dtype=int)])
    grow_on = conditions.get('surface_growth_flag', 'Off') == 'On' and has_growth_element
    h_insert = conditions.mesh_h0_nm * 1e-7
    debug = bool(sv.get('debug', False))
    verbose = sv.get('verbose', 1)

    # ln(c) -> shifted-log variables w = ln(c + c0)
    c0 = sv.c_shift
    w_min = np.log(c0)
    Y0 = np.array(Y0, dtype=float)
    Y0[1:] = np.log(np.exp(Y0[1:]) + c0)
    y = Y0.ravel(order='F')
    if interface is not None:
        if mesh.symmetric:
            raise ValueError('D3RP transient: interface states need the full wafer (no symmetry)')
        y = np.concatenate([y, np.asarray(Z0, dtype=float).ravel()])
    if floating:
        y = np.append(y, vR0)
    if bias is not None and not floating:
        raise ValueError('D3RP transient: an applied bias needs the full wafer (no symmetry)')
    kT = conditions.kB * conditions.T_anneal
    e = conditions.q
    q = model.q
    # the displacement current that the Newton tolerance on the potential
    # (newton_tol_phi, units of kBT/q) allows across the wafer is
    # continuity_floor/dt: a spread of the total current below it is not
    # resolved by the solver, and continuity_error is relative to the larger
    # of it and the one-way current
    continuity_floor = conditions.eps_r * conditions.eps0 * kT * sv.newton_tol_phi / (mesh.x[-1] - mesh.x[0])

    t_out = np.sort(np.atleast_1d(np.asarray(conditions.t_out, dtype=float)).ravel())
    t_end = t_out[-1]
    n_out = t_out.size
    # step targets: the output times and the breakpoints of the bias and the light
    t_stops = t_out
    # generation of defects during the stage (d3rp.defect_generation)
    defect_source = defect_generation_setup(model, conditions)
    drives = [drive for drive in (bias, light, defect_source) if drive is not None]
    jump_times = np.concatenate([np.zeros(0)] + [np.asarray(drive.jump_times, dtype=float).ravel() for drive in drives])
    if light is not None:
        generation_species = pair_species(model, conditions)
    if drives:
        breakpoints = np.concatenate([np.asarray(drive.breakpoints, dtype=float).ravel() for drive in drives])
        breakpoints = breakpoints[(breakpoints > 0) & (breakpoints < t_end * (1 - 1e-12))]
        # a breakpoint within round-off of an output time is that output time
        distinct = [b for b in breakpoints if np.min(np.abs(t_out - b)) > 1e-12 * b]
        t_stops = np.unique(np.concatenate([t_out, distinct]))
    stop_is_output = np.array([np.min(np.abs(t_out - t_stop)) <= 1e-12 * max(t_stop, 1e-30) for t_stop in t_stops])
    i_stop = 0
    Yc = [None] * (n_out + 1)
    Xc = [None] * (n_out + 1)
    Yc[0] = y.copy()
    Xc[0] = mesh.x.copy()
    i_out = 0

    th_hist, yh_hist, ch_hist, Dh_hist, Dfaces_hist, ih_hist = _reset_history(0.0, y, model, conditions, mesh, bcL, bcR,
                                                                              interface)
    # terminal current of each history point (NaN where unknown: at a reset)
    Jh_hist = [np.nan]
    Sh_hist = [np.nan]
    current_control = bool(sv.get('current_step_control', False))
    current_atol = float(sv.get('current_atol_A_cm2', 1e-12))
    # tunneling feedback: field emission through every Schottky barrier
    # (d3rp.barrier: conditions.schottky_barriers, default the electrons at the
    # left contact), each from the Fermi level of its contact's metal
    tunneling_feedback = floating and bool(conditions.get('schottky_tunneling_feedback', False))
    barriers = schottky_barriers(model, conditions) if tunneling_feedback else []
    # solver.tunneling_floor_hold (off by default): each barrier's energy floor
    # is kept from step to step while it is still good, so that the source
    # does not jump at the start of every step
    hold_floor = bool(sv.get('tunneling_floor_hold', False))
    held_floors = [None] * len(barriers)
    # trap-assisted tunneling (d3rp.trap_tunneling): traps near a contact
    # exchange carriers with its metal; field enhancement of chosen capture
    # reactions
    trap_setups = trap_tunneling_setups(model, conditions, mesh) if floating else []
    trap_tunneling_on = len(trap_setups) > 0
    field_enhancement = field_enhancement_setup(model, conditions)
    band_to_band_tunneling = band_to_band_tunneling_setup(model, conditions)
    step_trap_tunneling = []
    # currents: per accepted step at the outer faces; per face at the output times
    step_currents = []
    step_tunneling = []
    # with conditions.schottky_barriers: the tunneling current of each barrier
    # (magnitude of the carriers' flow from its metal, net and forward)
    each_barrier = tunneling_feedback and 'schottky_barriers' in conditions
    step_tunneling_each = []
    right_barriers = any(b.side == 'right' for b in barriers) or any(s.barrier.side == 'right' for s in trap_setups)
    # particles carried through the first and last face, integrated with the
    # BDF formula of the steps (so that they balance the content changes exactly)
    transfer_hist = [np.zeros(2 * Ns)]
    # the particles made: in the interior nodes (Ns, as the transfers count
    # them) and in all nodes (Ns, for the elements with fixed totals)
    generated_hist = [np.zeros(2 * Ns)]
    step_generated = []
    J_faces = [None] * (n_out + 1)
    J_faces[0] = Struct(J_species=np.full((Ns, mesh.J - 1), np.nan), J_displacement=np.full(mesh.J - 1, np.nan),
                        flux=np.full((Ns, mesh.J - 1), np.nan))
    G_deficit_0 = _growth_deficit(y, model, mesh, dm_growth, c0)
    G_res_L = 0.0
    G_res_R = 0.0
    G_res_hist = [np.zeros(2)]
    G_inserted = 0.0
    EF_free = bool(bcL.get('EF_free', False))
    EFs_out = np.full(n_out + 1, np.nan)
    EFs_out[0] = bcL.EFs
    if EF_free:
        # total charge of the wafer (zero for a neutral start), held exactly
        c_start_charge = np.maximum(np.exp(node_matrix(y, nv, mesh.J)[1:]) - c0, 0)
        charge_target = np.sum((model.q @ c_start_charge) * mesh.V)
    n_eff_L = n_growth + dm_growth @ (bcL.c * (bcL.type == 1))
    n_eff_R = n_growth + dm_growth @ (bcR.c * (bcR.type == 1))
    growth_out = np.zeros((2, n_out + 1))
    G_res_out = np.zeros((2, n_out + 1))
    G_deficit_out = np.zeros(n_out + 1)
    G_deficit_out[0] = G_deficit_0
    n_inserted = [0, 0]
    n_removed = [0, 0]

    # elements with fixed totals that no species can carry through a surface
    fixed_index = []
    fixed_total = []
    if sv.get('conservation_fixer', 'On') == 'On':
        c_start = np.maximum(np.exp(node_matrix(y, nv, mesh.J)[1:]) - c0, 0)
        element_names = list(defects.element_names)
        for name in conditions.get('fixed_element_names', []):
            k_el = element_names.index(name)
            carriers_of_element = model.dm[:, k_el] != 0
            leaks = np.any(bcL.type[carriers_of_element] != 0) or (has_right and np.any(bcR.type[carriers_of_element] != 0))
            total = np.sum((model.dm[:, k_el] @ c_start) * mesh.V)
            # an element absent from the wafer (a total below 1 cm^-2, i.e. 0 up
            # to round-off) needs no fixing
            if not leaks and total >= 1:
                fixed_index.append(k_el)
                fixed_total.append(total)

    t = 0.0
    dt = sv.dt0
    n_steps = 0
    n_rejected = 0
    n_failed = 0
    n_full_newton = 0
    consecutive_failures = 0
    force_BDF1 = False
    n_positivity_retries = 0
    n_factorizations = 0
    have_LU = False
    a0dt_LU = 1.0
    last_converged_fast = False
    lu = None
    lu_size = -1
    row_scale = None
    stats = []
    a1 = a2 = 0.0
    tic = time.time()
    while t < t_end * (1 - 1e-12):
        J = mesh.J
        is_u, is_phi, no_error, N = _index_sets(model, mesh, bcL, bcR, interface)
        next_out = t_stops[i_stop]
        dt = min(dt, sv.dt_max)
        if bias is not None:
            dt = min(dt, bias.dt_max)
            # largest voltage change per step: slope of V(t) over the step
            slope = abs(bias.voltage(min(t + dt, next_out)) - bias.voltage_after(t)) / dt
            if slope * dt > bias.dV_max:
                dt = max(bias.dV_max / slope, sv.dt_min)
        if light is not None:
            change = abs(light.intensity.value(min(t + dt, next_out)) - light.intensity.value_after(t))
            if change > light.dfactor_max:
                dt = max(dt * light.dfactor_max / change, sv.dt_min)
        if defect_source is not None:
            change = largest_factor_change(defect_source, t, min(t + dt, next_out))
            if change > defect_source.dfactor_max:
                dt = max(dt * defect_source.dfactor_max / change, sv.dt_min)
        lands_on_stop = t + dt >= next_out * (1 - 1e-12)
        if lands_on_stop:
            dt = next_out - t
        nh = len(th_hist)
        use_BDF2 = (sv.bdf_order == 2) and (nh >= 2) and (consecutive_failures < 2) and not force_BDF1
        if use_BDF2:
            dt_previous = th_hist[-1] - th_hist[-2]
            ratio = dt / dt_previous
            a0 = (1 + 2 * ratio) / (1 + ratio)
            a1 = -(1 + ratio)
            a2 = ratio ** 2 / (1 + ratio)
            H = a1 * ch_hist[-1] + a2 * ch_hist[-2]
            HD = a1 * Dh_hist[-1] + a2 * Dh_hist[-2]
            H_interface = a1 * ih_hist[-1] + a2 * ih_hist[-2]
            order = 2
        else:
            a0 = 1.0
            H = -ch_hist[-1]
            HD = -Dh_hist[-1]
            H_interface = -ih_hist[-1]
            order = 1
        ts = Struct(a0=a0, dt=dt, H=H, HD=HD)
        if interface is not None:
            ts.interface = interface
            ts.H_interface = H_interface
        if trap_tunneling_on:
            ts.trap_tunneling = [Struct(setup=setup, metal_EF_eV=_metal_fermi_level(setup.barrier, bcL, bcR, kT))
                                 for setup in trap_setups]
        if field_enhancement is not None:
            ts.field_enhancement = field_enhancement
        if band_to_band_tunneling is not None:
            ts.band_to_band_tunneling = band_to_band_tunneling
        if tunneling_feedback:
            ts.tunneling = []
            for k_barrier, barrier in enumerate(barriers):
                metal_EF_eV = _metal_fermi_level(barrier, bcL, bcR, kT)
                vR_last = yh_hist[-1][-1] if barrier.side == 'right' else 0.0
                floor_eV = tunneling_floor(yh_hist[-1], model, conditions, mesh, barrier, metal_EF_eV, vR_last,
                                           held_floors[k_barrier] if hold_floor else None)
                held_floors[k_barrier] = floor_eV
                ts.tunneling.append(Struct(barrier=barrier, metal_EF_eV=metal_EF_eV, floor_eV=floor_eV))
        t_new = next_out if lands_on_stop else t + dt
        if bias is not None:
            ts.bias = Struct(V_over_kT=bias.voltage(t_new) / kT, R_over_kT=bias.series_resistance / kT)
        if light is not None:
            ts.generation = light.cell_generation(mesh, t_new)
            ts.generation_species = generation_species
        if defect_source is not None:
            ts.defect_source = defect_generation_source(defect_source, mesh.x, t_new)
        if nh >= 3:
            y_pred = _lagrange(th_hist[-3:], yh_hist[-3:], t_new)
            error_factor = dt / (t_new - th_hist[-3])
        elif nh == 2:
            y_pred = _lagrange(th_hist[-2:], yh_hist[-2:], t_new)
            error_factor = 0.5 * dt / (t_new - th_hist[-2])
        else:
            y_pred = yh_hist[-1].copy()
            error_factor = 0.0
        y_pred[is_u] = np.maximum(np.minimum(y_pred[is_u], sv.u_max), w_min)

        # Newton iterations (chord Newton: the LU factorization is reused while
        # the iteration contracts fast and refreshed when it does not)
        y_new = y_pred.copy()
        converged = False
        refresh = True
        if have_LU:
            same_size = lu_size == N
            ratio_ok = abs(np.log((a0 / dt) / a0dt_LU)) < np.log(sv.jac_reuse_ratio)
            refresh = not (same_size and ratio_ok and last_converged_fast)
        # a chord iteration that does not converge can cycle (a trace species
        # near its noise floor): the step is tried once more from the
        # predictor with full Newton before the time step is cut
        full_newton = False
        iteration_log = []
        it = 0
        for attempt in (1, 2):
            full_newton = attempt == 2
            if full_newton:
                y_new = y_pred.copy()
                refresh = True
                n_full_newton += 1
            d_previous = np.inf
            iteration_log = []
            for it in range(1, int(sv.newton_maxit) + 1):
                if refresh:
                    F, Jm, _ = assemble(y_new, model, conditions, mesh, bcL, bcR, ts, True)
                    # rows equilibrated (largest entry 1) before the LU: the
                    # Jacobian is badly conditioned (fast reactions next to slow
                    # transport); without it the potential updates are inaccurate
                    row_scale = 1 / np.asarray(abs(Jm).max(axis=1).todense()).ravel()
                    try:
                        lu = _lu(sparse.diags(row_scale) @ Jm)
                    except RuntimeError:
                        # singular Jacobian at a runaway iterate: a Newton failure
                        have_LU = False
                        break
                    lu_size = N
                    n_factorizations += 1
                    refresh = False
                    have_LU = True
                    a0dt_LU = a0 / dt
                    just_factored = True
                else:
                    F = assemble(y_new, model, conditions, mesh, bcL, bcR, ts, False)[0]
                    just_factored = False
                if not np.all(np.isfinite(F)):
                    break
                dy = -lu.solve(row_scale * F)
                if not np.all(np.isfinite(dy)):
                    break
                du = np.max(np.abs(dy[is_u]))
                dp = np.max(np.abs(dy[is_phi]))
                if verbose > 1 or debug:
                    k_max = int(np.argmax(np.abs(dy) * is_u))
                    k_phi = int(np.argmax(np.abs(dy) * is_phi))
                    iteration_log.append(
                        f'      it {it:2d}  max|du| = {du:9.3e} ({model.names[max(k_max % nv - 1, 0)]} at node {k_max // nv})  '
                        f'max|dphi| = {dp:9.3e} (node {k_phi // nv})  refresh {int(refresh)}')
                    if debug:
                        print(iteration_log[-1])
                # component-wise limiting of the update; clipping only blocks
                # convergence for species that are not negligible
                c_before = np.maximum(np.exp(y_new[is_u]) - c0, 0)
                weight_before = c_before / (c_before + sv.atol_conc)
                dy_u = dy[is_u]
                clipped_u = np.any((np.abs(dy_u) > sv.du_limit) & (weight_before > 1e-6))
                clipped = clipped_u or (dp > sv.dphi_limit)
                # a clipped step from a reused factorization is not applied: the
                # Jacobian is refreshed and the step recomputed
                if clipped and not just_factored:
                    refresh = True
                    continue
                dy[is_u] = np.clip(dy_u, -sv.du_limit, sv.du_limit)
                dy[is_phi] = np.clip(dy[is_phi], -sv.dphi_limit, sv.dphi_limit)
                y_old = y_new
                y_new = y_new + dy
                y_new[is_u] = np.maximum(np.minimum(y_new[is_u], sv.u_max), w_min)
                c_after = np.maximum(np.exp(y_new[is_u]) - c0, 0)
                weight = np.maximum(c_after / (c_after + sv.atol_conc), weight_before)
                # actual change (an update pushing a species below c = 0 is projected away)
                error_u = np.max(np.abs(y_new[is_u] - y_old[is_u]) * weight)
                d_now = max(error_u, dp / sv.newton_tol_phi * sv.newton_tol)
                is_converged = (not clipped) and (error_u < sv.newton_tol) and (dp < sv.newton_tol_phi)
                # roundoff floor: with a fresh Jacobian the update no longer
                # decreases although it is tiny -> converged to machine precision
                fresh_jacobian = (not refresh) and (it > 1) and just_factored
                stalled = fresh_jacobian and (not clipped) and (max(error_u, dp) < sv.newton_floor) and (d_now > 0.5 * d_previous)
                if is_converged or stalled:
                    converged = True
                    break
                if (d_now > sv.chord_rate * d_previous) or clipped:
                    refresh = True
                d_previous = d_now
                if full_newton:
                    refresh = True
            if converged:
                break
        last_converged_fast = converged and (it <= sv.jac_reuse_maxit) and not full_newton
        if not converged and verbose > 1:
            print(f'    Newton failure at t = {t:10.4e}, dt = {dt:9.3e} (order {order}):')
            for line in iteration_log[-5:]:
                print(line)
        if not converged:
            n_failed += 1
            consecutive_failures += 1
            dt = dt / 4
            if dt < sv.dt_min:
                raise RuntimeError(f'D3RP transient: time step below dt_min at t = {t:g} s')
            continue

        # positivity / conservation check: BDF2 is not positivity preserving;
        # if a species held at c = 0 violates its balance by more than
        # atol_conc, redo the step with BDF1
        ts_unscaled = Struct(ts)
        ts_unscaled.noscale = True
        Fu, _, aux_accepted = assemble(y_new, model, conditions, mesh, bcL, bcR, ts_unscaled, False)
        if use_BDF2:
            Fu_nodes = node_matrix(Fu, nv, J)
            concentration_error = np.abs(Fu_nodes[1:]) * dt / (a0 * mesh.V)
            no_error_nodes = node_matrix(no_error, nv, J)
            concentration_error[no_error_nodes[1:]] = 0
            Y_new = node_matrix(y_new, nv, J)
            at_clamp = Y_new[1:] <= w_min + 1e-9
            concentration_error[~at_clamp] = 0
            if np.max(concentration_error) > sv.atol_conc:
                force_BDF1 = True
                n_positivity_retries += 1
                continue

        # currents of the step: conduction e*q_i*Flux_i at every face
        # and the displacement current d(eps*E)/dt with the BDF formula of
        # the step (with the same formula in the species balances the total
        # is the same at every face)
        if use_BDF2:
            J_displacement = (a0 * aux_accepted.D_faces + a1 * Dfaces_hist[-1] + a2 * Dfaces_hist[-2]) / dt
        else:
            J_displacement = (aux_accepted.D_faces - Dfaces_hist[-1]) / dt
        J_species = e * q[:, None] * aux_accepted.Flux
        J_total = J_species.sum(axis=0) + J_displacement
        for entry in aux_accepted.get('tunneling', []) + aux_accepted.get('trap_tunneling', []):
            J_total = J_total + entry.face_current
        J_mean = np.mean(J_total)
        J_spread = float(np.max(np.abs(J_total - J_mean)))

        # local error estimate
        if error_factor > 0:
            error_vector = (y_new - y_pred) * error_factor
            c_new = np.maximum(np.exp(y_new[is_u]) - c0, 0)
            weights = np.ones(N)
            weights[is_u] = c_new / (c_new + sv.atol_conc)
            weights[no_error] = 0
            error_norm = np.max(np.abs(error_vector) * weights) / sv.rtol
        else:
            error_norm = 0.0
        # option: the terminal current controls the step too
        if current_control:
            error_norm = max(error_norm, _current_error(th_hist, Jh_hist, Sh_hist, t_new, dt, J_mean, J_spread, sv.rtol,
                                                        current_atol))
        if error_norm > 1:
            n_rejected += 1
            dt = dt * max(0.2, 0.9 * error_norm ** (-1 / (order + 1)))
            if dt < sv.dt_min or t + dt <= t:
                which = 'concentrations and terminal current' if current_control else 'concentrations'
                raise RuntimeError(f'D3RP transient: the error control ({which}) needs a time step below dt_min at '
                                   f't = {t:g} s')
            continue

        J_scale = np.max(aux_accepted.gross_current + np.abs(J_displacement))
        vR_now = y_new[-1] if floating else 0.0
        face_flux = np.concatenate([aux_accepted.Flux[:, 0], aux_accepted.Flux[:, -1]])
        for entry in aux_accepted.get('tunneling', []) + aux_accepted.get('trap_tunneling', []):
            # the carriers from the metals (tunneled into the band or into
            # traps) that cross the first and the last face
            species = entry.barrier.species
            face_flux[species] += entry.face_flux[0]
            face_flux[Ns + species] += entry.face_flux[-1]
        if use_BDF2:
            transfer_new = (dt * face_flux - a1 * transfer_hist[-1] - a2 * transfer_hist[-2]) / a0
        else:
            transfer_new = transfer_hist[-1] + dt * face_flux
        if defect_source is not None:
            # the particles made in the interior nodes and in all nodes, with
            # the same formula
            made = np.concatenate([ts.defect_source[:, 1:-1].sum(axis=1), ts.defect_source.sum(axis=1)])
            if use_BDF2:
                generated_new = (dt * made - a1 * generated_hist[-1] - a2 * generated_hist[-2]) / a0
            else:
                generated_new = generated_hist[-1] + dt * made
            step_generated.append(generated_new[:Ns])
        step_currents.append(np.concatenate([
            [t_new, bias.voltage(t_new) if bias is not None else np.nan, vR_now * kT, J_mean,
             np.max(np.abs(J_total - J_mean)) / max(J_scale, continuity_floor / dt, 1e-300), J_displacement[0], J_displacement[-1]],
            J_species[:, 0], J_species[:, -1], aux_accepted.Flux[:, 0], aux_accepted.Flux[:, -1], transfer_new,
            [aux_accepted.gross_current[0] + abs(J_displacement[0]),
             aux_accepted.gross_current[-1] + abs(J_displacement[-1])]]))
        if tunneling_feedback:
            entries = aux_accepted.tunneling
            step_tunneling.append([_total([b.J_A_cm2 for b in entries]), _total([b.J_forward_A_cm2 for b in entries]),
                                   _total([b.face_current[0] for b in entries]),
                                   _total([b.face_current[-1] for b in entries])])
            if each_barrier:
                step_tunneling_each.append([b.from_metal_A_cm2 for b in entries]
                                           + [b.forward_from_metal_A_cm2 for b in entries])
        if trap_tunneling_on:
            entries = aux_accepted.trap_tunneling
            step_trap_tunneling.append([_total([b.J_A_cm2 for b in entries]),
                                        _total([b.face_current[0] for b in entries]),
                                        _total([b.face_current[-1] for b in entries])])

        # accept the step
        consecutive_failures = 0
        force_BDF1 = False
        t = t_new
        n_steps += 1
        y = y_new
        th_hist.append(t)
        yh_hist.append(y)
        ch_hist.append(aux_accepted.c)
        ih_hist.append(aux_accepted.interface_n if interface is not None else np.zeros(0))
        Dh_hist.append(aux_accepted.D1)
        Dfaces_hist.append(aux_accepted.D_faces)
        transfer_hist.append(transfer_new)
        if defect_source is not None:
            generated_hist.append(generated_new)
        Jh_hist.append(J_mean)
        Sh_hist.append(J_spread)
        if len(th_hist) > 3:
            th_hist = th_hist[-3:]
            yh_hist = yh_hist[-3:]
            ch_hist = ch_hist[-3:]
            ih_hist = ih_hist[-3:]
            Dh_hist = Dh_hist[-3:]
            Dfaces_hist = Dfaces_hist[-3:]
            transfer_hist = transfer_hist[-3:]
            generated_hist = generated_hist[-3:]
            Jh_hist = Jh_hist[-3:]
            Sh_hist = Sh_hist[-3:]
        stats.append([t, dt, it, error_norm, order])
        if verbose > 1:
            print(f'    step {n_steps:5d}  t = {t:10.4e}  dt = {dt:9.3e}  order {order}  Newton {it:2d}  err {error_norm:6.3f}  '
                  f'(rej {n_rejected}, fail {n_failed}, pos {n_positivity_retries}, LU {n_factorizations})')

        # exact conservation of elements that cannot leave the wafer (e.g.
        # dopants): restore the conserved total by a uniform rescaling of the
        # species that contain the element
        dopants_rescaled = False
        if defect_source is not None:
            # the fixed totals grow by what the defect sources made in the step
            made_in_step = generated_hist[-1][Ns:] - generated_hist[-2][Ns:]
            for k_fixed, k_el in enumerate(fixed_index):
                fixed_total[k_fixed] += float(model.dm[:, k_el] @ made_in_step)
        for k_fixed, k_el in enumerate(fixed_index):
            dm_k = model.dm[:, k_el]
            total_now = np.sum((dm_k @ aux_accepted.c) * mesh.V)
            ratio = fixed_total[k_fixed] / total_now
            if abs(ratio - 1) > 1e-13:
                dopants_rescaled = True
                species_k = dm_k != 0
                Yk = node_matrix(y, nv, J).copy()
                ck = np.maximum(np.exp(Yk[1:]) - c0, 0)
                ck[species_k, :] = ck[species_k, :] * ratio
                Yk[1:] = np.log(ck + c0)
                y = y.copy()
                y[:nv * J] = Yk.ravel(order='F')
                aux_accepted.c = ck
                ch_hist[-1] = ck
                yh_hist[-1] = y

        # free surface Fermi level: the dopant rescaling also changes the charge
        # (the dopants are charged), which is restored from the free carriers
        if EF_free and dopants_rescaled:
            Yk = _restore_charge(node_matrix(y, nv, J), mesh.V, charge_target, model, c0, 'left')
            y = y.copy()
            y[:nv * J] = Yk.ravel(order='F')
            ck = np.maximum(np.exp(Yk[1:]) - c0, 0)
            aux_accepted.c = ck
            ch_hist[-1] = ck
            yh_hist[-1] = y

        # free surface Fermi level: the surface values of the accepted step (for
        # new surface nodes and the growth bookkeeping)
        if EF_free:
            bcL.phi = node_matrix(y, nv, J)[0, 0]
            bcL.EFs = bcL.E_ref + kT * bcL.phi
            bcL.c = surface_concentrations(model, conditions, bcL, bcL.EFs)
            n_eff_L = n_growth + dm_growth @ (bcL.c * (bcL.type == 1))

        # growth-element atoms delivered to the surfaces (atoms/cm2), integrated
        # with the BDF formula of the species equations (exact conservation)
        G_out = np.array([-dm_growth @ aux_accepted.Fin_L, 0.0])
        if has_right:
            G_out[1] = -dm_growth @ aux_accepted.Fin_R
        if use_BDF2:
            G_new = (dt * G_out - a1 * G_res_hist[-1] - a2 * G_res_hist[-2]) / a0
        else:
            G_new = G_res_hist[-1] + dt * G_out
        G_res_hist.append(G_new)
        if len(G_res_hist) > 3:
            G_res_hist = G_res_hist[-3:]
        G_res_L = G_new[0]
        G_res_R = G_new[1]

        # surface growth / recession by mesh-node insertion or removal
        mesh_changed = False
        G_deficit_before = _growth_deficit(y, model, mesh, dm_growth, c0)
        if grow_on:
            s_left = -G_res_L / n_eff_L
            if s_left < mesh.x[0] - 0.5 * h_insert:
                mesh, y = _insert(mesh, y, model, bcL, 'left', h_insert, floating, c0)
                n_inserted[0] += 1
                mesh_changed = True
            elif s_left > mesh.x[0] + 0.5 * (mesh.x[1] - mesh.x[0]):
                mesh, y = _remove(mesh, y, model, bcL, 'left', floating, c0)
                n_removed[0] += 1
                mesh_changed = True
            if has_right:
                s_right = mesh.L0 + G_res_R / n_eff_R
                if s_right > mesh.x[-1] + 0.5 * h_insert:
                    mesh, y = _insert(mesh, y, model, bcR, 'right', h_insert, floating, c0)
                    n_inserted[1] += 1
                    mesh_changed = True
                elif s_right < mesh.x[-1] - 0.5 * (mesh.x[-1] - mesh.x[-2]):
                    mesh, y = _remove(mesh, y, model, bcR, 'right', floating, c0)
                    n_removed[1] += 1
                    mesh_changed = True
        if mesh_changed:
            th_hist, yh_hist, ch_hist, Dh_hist, Dfaces_hist, ih_hist = _reset_history(t, y, model, conditions, mesh, bcL,
                                                                                      bcR, interface)
            Jh_hist = [np.nan]
            Sh_hist = [np.nan]
            transfer_hist = [transfer_hist[-1]]
            generated_hist = [generated_hist[-1]]
            G_res_hist = [G_res_hist[-1]]
            G_inserted += _growth_deficit(y, model, mesh, dm_growth, c0) - G_deficit_before

        reached_stop = abs(t - next_out) <= 1e-12 * max(next_out, 1e-30)
        is_output = reached_stop and stop_is_output[i_stop]
        if reached_stop:
            i_stop += 1
        if is_output:
            i_out += 1
            Yc[i_out] = y.copy()
            Xc[i_out] = mesh.x.copy()
            if mesh_changed:
                J_faces[i_out] = Struct(J_species=np.full((Ns, mesh.J - 1), np.nan), J_displacement=np.full(mesh.J - 1, np.nan),
                                        flux=np.full((Ns, mesh.J - 1), np.nan))
            else:
                J_faces[i_out] = Struct(J_species=J_species, J_displacement=J_displacement, flux=aux_accepted.Flux.copy())
                if tunneling_feedback:
                    J_faces[i_out].J_tunneling = _total([b.face_current for b in aux_accepted.tunneling]).copy()
                if trap_tunneling_on:
                    J_faces[i_out].J_trap_tunneling = _total([b.face_current for b in aux_accepted.trap_tunneling]).copy()
            growth_out[:, i_out] = [G_res_L / n_eff_L, G_res_R / n_eff_R]
            EFs_out[i_out] = bcL.EFs
            G_res_out[:, i_out] = [G_res_L, G_res_R]
            G_deficit_out[i_out] = _growth_deficit(y, model, mesh, dm_growth, c0) - G_inserted
            if verbose:
                print(f't = {t:10.4e} s  step {n_steps:5d}  dt = {dt:9.3e} s  Newton {it:2d}  rej {n_rejected}  fail {n_failed}  '
                      f'growth {1e7 * G_res_L / n_eff_L:7.3f} nm  {time.time() - tic:6.1f} s')

        # next step size
        if error_norm > 0:
            factor = min(sv.dt_growth_max, max(0.2, 0.9 * error_norm ** (-1 / (order + 1))))
        else:
            factor = sv.dt_growth_max
        if it > sv.newton_slow:
            factor = min(factor, 1)
        if use_BDF2:
            factor = min(factor, 2.0)
        if mesh_changed:
            factor = min(factor, 1)
        dt = dt * factor
        # a step of the source voltage: restart the integration (BDF1, no
        # extrapolation across the jump) with a small step
        if reached_stop and np.any(np.abs(jump_times - t) <= 1e-12 * max(t, 1e-30)):
            th_hist, yh_hist, ch_hist, Dh_hist, Dfaces_hist, ih_hist = _reset_history(t, y, model, conditions, mesh, bcL,
                                                                                      bcR, interface)
            Jh_hist = [np.nan]
            Sh_hist = [np.nan]
            transfer_hist = [transfer_hist[-1]]
            generated_hist = [generated_hist[-1]]
            G_res_hist = [G_res_hist[-1]]
            dt = sv.dt0

    sol = Struct()
    sol.t = np.concatenate([[0.0], t_out])
    sol.Yc = Yc
    sol.Xc = Xc
    sol.mesh_final = mesh
    columns = np.array(step_currents).reshape(-1, 9 + 6 * Ns)
    sol.currents = Struct(t=columns[:, 0], V_applied=columns[:, 1], V_device=columns[:, 2], J_total=columns[:, 3],
                          continuity_error=columns[:, 4], J_displacement_left=columns[:, 5],
                          J_displacement_right=columns[:, 6], J_species_left=columns[:, 7:7 + Ns],
                          J_species_right=columns[:, 7 + Ns:7 + 2 * Ns], flux_left=columns[:, 7 + 2 * Ns:7 + 3 * Ns],
                          flux_right=columns[:, 7 + 3 * Ns:7 + 4 * Ns], transferred_left=columns[:, 7 + 4 * Ns:7 + 5 * Ns],
                          transferred_right=columns[:, 7 + 5 * Ns:7 + 6 * Ns],
                          gross_current_left=columns[:, 7 + 6 * Ns], gross_current_right=columns[:, 8 + 6 * Ns])
    if defect_source is not None:
        sol.currents.generated = np.array(step_generated, dtype=float).reshape(-1, Ns)
    if tunneling_feedback:
        tunneling_columns = np.array(step_tunneling, dtype=float).reshape(-1, 4)
        sol.currents.J_tunneling = tunneling_columns[:, 0]
        sol.currents.J_tunneling_forward = tunneling_columns[:, 1]
        sol.currents.J_tunneling_left = tunneling_columns[:, 2]
        if right_barriers:
            sol.currents.J_tunneling_right = tunneling_columns[:, 3]
        if each_barrier:
            each = np.array(step_tunneling_each, dtype=float).reshape(-1, 2 * len(barriers))
            sol.currents.tunneling_barriers = [b.name for b in barriers]
            sol.currents.J_tunneling_from_metal = each[:, :len(barriers)]
            sol.currents.J_tunneling_forward_from_metal = each[:, len(barriers):]
    if trap_tunneling_on:
        trap_columns = np.array(step_trap_tunneling, dtype=float).reshape(-1, 3)
        sol.currents.J_trap_tunneling = trap_columns[:, 0]
        sol.currents.J_trap_tunneling_left = trap_columns[:, 1]
        if right_barriers:
            sol.currents.J_trap_tunneling_right = trap_columns[:, 2]
    sol.J_faces = J_faces
    sol.interface = interface
    sol.surface_growth_cm = growth_out
    sol.EFs_left_t = EFs_out
    sol.G_to_surface_cm2 = G_res_out
    sol.G_deficit_cm2 = G_deficit_out
    sol.nodes_inserted = np.array(n_inserted)
    sol.nodes_removed = np.array(n_removed)
    sol.nsteps = n_steps
    sol.nrejected = n_rejected
    sol.nfailed = n_failed
    sol.full_newton_retries = n_full_newton
    sol.n_positivity_retries = n_positivity_retries
    sol.n_factorizations = n_factorizations
    sol.step_stats = np.array(stats).reshape(-1, 5)
    sol.wall_time = time.time() - tic
    return sol


def _metal_fermi_level(barrier, bcL, bcR, kT):
    """Fermi level of the metal of a barrier's contact (eV, the bands' scale;
    the right contact's moves with the device voltage vR, added by the frame)."""
    return contact_metal_fermi_level(barrier, bcL if barrier.side == 'left' else bcR, kT)


def _total(values):
    """Sum of the barriers' values, starting from the first (so that a single
    barrier gives its value unchanged)."""
    total = values[0]
    for value in values[1:]:
        total = total + value
    return total
