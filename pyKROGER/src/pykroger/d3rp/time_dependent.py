"""pyKROGER.D3RP1D-TD (pykroger.D3RP1D_TD): time-dependent KROGER.D3RP1D with an
applied bias, light, and the currents of every mobile charged species.

The wafer model is that of D3RP1D (carriers and defects on an equal footing,
Scharfetter-Gummel fluxes, defect reactions with detailed balance, Poisson,
fully coupled BDF2 with chord Newton).  D3RP1D-TD adds a voltage source
with series resistance across the wafer, light, and device protocols.

Ideas taken from two device solvers (independent implementations; no code
from either is used):
* Driftfusion (Calado, Gelmetti, Barnes et al., github.com/barnesgroupICL/
  Driftfusion, AGPL-3.0): voltage protocols (J-V sweeps, steps, sine for
  impedance), contact surface recombination velocities, series resistance,
  current decomposition with the displacement current, volume exclusion of
  the ions (here: site exclusion, d3rp.site_exclusion), Beer-Lambert light.
* The ASU solvers (Unified Solver and PVRD-FASP: Vasileska, Ringhofer,
  Brinkman, Sankin, Shaik et al.): carriers and defects treated alike with
  formation-energy detailed balance (already the D3RP1D model), separation
  of the electronic and the defect time scales - device characteristics
  (J-V, C-V) "measured" on a fixed defect configuration
  (conditions.frozen_species_names) between long stress periods - light
  soaking and bias stress, thermionic-emission contacts, and the staircase
  I-V schedule from a snapshot (d3rp.protocols.bias_table_staircase).
  Their engine decouples the reaction, diffusion and Poisson solvers in
  Gummel loops (operator splitting, a "DAE" Poisson form) for 2D meshes
  with ~1e6 unknowns; in 1D the fully implicit, fully coupled BDF2 used here
  is already L-stable for the stiff reactions (it gives the fast-reaction
  limit without splitting errors), keeps the discrete current continuous
  and has local error control, so no splitting is used.

Conventions
-----------
* V (volts) is the potential of the left contact (x = 0) relative to the
  right contact (x = L).  It equals vR*kBT of D3RP1D, so the floating
  D3RP1D reports its open-circuit voltage on the same scale.
* Current densities (A/cm^2) are along +x (from the left contact through
  the wafer to the right one): a resistor has J = V/R > 0.
* External circuit: V_device = V_source(t) - R_s*A*J, with R_s
  (conditions.bias_series_resistance_ohm, ohm, required: no default) and the
  device area A (conditions.device_area_cm2; 1 cm^2 with a warning when not
  given; d3rp.series_resistance).  R_s -> infinity gives the floating
  (open-circuit) wafer of D3RP1D.  result.currents.I_total_A = A*J_total.

Inputs (conditions)
-------------------
bias_times_s, bias_voltages_V : piecewise-linear V_source(t) (d3rp.protocols:
    a time listed twice is a step).  Held at its last value after the table.
bias_function : instead of the table, a callable f(t, conditions) -> V or a
    registered name; 'sine' is built in (bias_sine_offset_V,
    bias_sine_amplitude_V, bias_sine_frequency_Hz).
bias_breakpoints_s : (optional, with bias_function) times the steps must hit.
bias_dV_max : largest change of V_source per time step (V, default 0.01).
bias_dt_max_s : largest time step (s; default: 1/50 period for 'sine', inf).
bias_series_resistance_ohm : series resistance of the external circuit (ohm;
    required, 0 for none; d3rp.series_resistance).
device_area_cm2 : device area (cm^2): R_s*area is the solver's ohm cm^2 and
    area*J the current in A (result.currents.I_total_A).  Without it 1 cm^2,
    with a warning on the screen and in result.warnings.
Light (d3rp.light), carrier contact velocities
(carrier_surface_velocity_left_cm_s / _right_cm_s; see
thermionic_emission_velocity), frozen species and the rest are those of
D3RP1D; both faces are always simulated.
interface_defects : (optional) electronic states on the left contact and on
    layer boundaries (d3rp.interface_states).  A run without a start begins
    with them in equilibrium; a run from a start takes their densities and
    phi_metal from start.interface_states, so the entries must be the same.
    result.interface_states holds their densities, charges and the barrier
    E_c(0) - E_F,metal (eV) at the output times.
"""

import numpy as np

from ..struct import Struct
from .geometry import d3rp_mesh, mesh_from_nodes
from .initial import initial_profile
from .interface_states import (build_interface, equilibrium_densities, interface_entries, interface_outputs,
                               set_metal_potential)
from .layer_bands import attach_band_profile, contact_surface_bc
from .light import LightSource, has_light
from .postprocess import postprocess
from .problem_check import check_conditions, decide
from .protocols import PiecewiseProtocol
from .run import build_model, finish_result
from .series_resistance import DEVICE_AREA_MISSING, device_area, series_resistance_ohm_cm2
from .reduced_solver import transient_frozen_defects
from .steady_state import steady_state

from ..constants import ELECTRON_MASS_KG


def _sine(t, conditions):
    return conditions.bias_sine_offset_V + conditions.bias_sine_amplitude_V * np.sin(
        2 * np.pi * conditions.bias_sine_frequency_Hz * t)


class BiasProtocol:
    """V_source(t), dV_max, dt_max and series resistance of a run."""

    def __init__(self, conditions):
        self.dV_max = float(conditions.get('bias_dV_max', 0.01))
        # series resistance times device area (ohm cm^2); raises without R_s
        self.series_resistance = series_resistance_ohm_cm2(conditions)
        self.device_area_cm2, self.device_area_given = device_area(conditions)
        dt_max = conditions.get('bias_dt_max_s', None)
        if 'bias_function' in conditions:
            function = conditions.bias_function
            if isinstance(function, str) and function == 'sine':
                function = _sine
                if dt_max is None:
                    dt_max = 1 / (50 * conditions.bias_sine_frequency_Hz)
            protocol = PiecewiseProtocol(conditions, function=function, breakpoints=conditions.get('bias_breakpoints_s', []),
                                         name='bias')
        else:
            protocol = PiecewiseProtocol(conditions, times=conditions.bias_times_s, values=conditions.bias_voltages_V,
                                         name='bias')
        self.protocol = protocol
        self.voltage = protocol.value
        self.voltage_after = protocol.value_after
        self.breakpoints = protocol.breakpoints
        self.jump_times = protocol.jump_times
        self.dt_max = np.inf if dt_max is None else float(dt_max)


def thermionic_emission_velocity(conditions, carrier_index):
    """Thermionic-emission (Richardson) velocity sqrt(kBT/(2*pi*m*)) (cm/s) of a
    carrier, for conditions.carrier_surface_velocity_<side>_cm_s of a Schottky
    contact (A* T^2/(q*N) of the Richardson constant).  With
    conditions.schottky_thermionic_emission_contact the solver derives the
    band-carrier velocities of a Schottky contact itself
    (d3rp.thermionic_contact)."""
    mass = conditions.carrier_mstar_th[carrier_index] * ELECTRON_MASS_KG
    energy = conditions.kB * conditions.T_anneal * conditions.q
    return 100 * np.sqrt(energy / (2 * np.pi * mass))


# ---------------------------------------------------------------- driver
def _start_state(start, model, conditions):
    """Unknowns (nv x J), mesh and vR (kBT) of the last output of a previous run."""
    if list(start.names) != list(model.names):
        raise ValueError('D3RP1D_TD: the start result has a different species list')
    if start.symmetric:
        raise ValueError('D3RP1D_TD: the start result is a symmetric half wafer; it needs both faces')
    kT = conditions.kB * conditions.T_anneal
    P = start.prof[-1]
    mesh = mesh_from_nodes(Struct(), P.x_um * 1e-4, conditions)
    mesh.symmetric = False
    mesh.L0 = mesh.x[-1]
    Y0 = np.vstack([P.psi / kT, np.log(np.maximum(P.C.T, 1e-200))])
    return Y0, mesh, start.vR[-1] / kT


def D3RP1D_TD(conditions, defects, rxns, start=None, precips=None, accept_warnings=False, check_problem=True,
              keep_start_reference=True):
    """pyKROGER.D3RP1D-TD: time-dependent D3RP1D with a voltage source across the
    wafer (and optional light).

    start (optional): a previous result of D3RP1D or D3RP1D_TD (same database,
    both faces simulated); the run starts from its last profile, mesh and
    terminal voltage, at t = 0, and the reference Fermi level E_ref of the
    ohmic faces of start (keep_start_reference=False: the bulk Fermi level of
    this run's conditions instead, for a start at another temperature,
    d3rp.temperature_ramp).  Without start the initial state is that of
    D3RP1D (initial bulk, quasi-equilibrium band bending, V = 0).  The source
    follows the protocol of the conditions (module help); output profiles at
    conditions.t_out.

    Returns the D3RP1D result plus V_applied (source voltage at the output
    times) and currents (one row per time step: t, V_applied, V_device,
    J_total, continuity_error, conduction current of every species and the
    displacement current at the first and last face; see d3rp.postprocess);
    each profile has J_species, J_displacement and J_total at the faces.

    The run starts with the problem checker (d3rp.problem_check): errors stop
    it with one message listing every problem; warnings are printed and the
    user is asked whether to go on, unless accept_warnings (scripts and batch
    runs, which otherwise stop).  check_problem=False skips the checker
    (run_problem checks the whole problem before its stages).
    """
    from .layer_databases import resolve_layer_databases
    defects, rxns, layer_databases = resolve_layer_databases(conditions, defects, rxns)
    if check_problem:
        decide(check_conditions(conditions, defects, rxns, 'D3RP1D_TD', start), 'D3RP1D_TD', accept_warnings)
    if conditions.get('surface_growth_flag', 'Off') == 'On':
        raise ValueError('D3RP1D_TD: surface growth is not supported with an applied bias')
    bias = BiasProtocol(conditions)
    light = LightSource(conditions) if has_light(conditions) else None
    setup = build_model(conditions, defects, rxns, precips, layer_databases)
    model = setup.model
    E_ref = setup.E_ref
    # bulk Fermi level at each face (an ohmic face is held at it): that of the
    # layer at the face of a layered wafer (conditions.layers), E_ref otherwise
    has_layers = setup.layer_bulk is not None
    if start is not None:
        Y0, mesh, vR0 = _start_state(start, model, conditions)
        if keep_start_reference:
            E_ref = start.E_ref
            setup.E_ref = E_ref
        EF_left = setup.layer_bulk.EF[0] if has_layers else E_ref
        EF_right = setup.layer_bulk.EF[-1] if has_layers else E_ref
        print(f'Start: last profile of the previous run ({mesh.J} nodes), V = {vR0 * conditions.kB * conditions.T_anneal:+.4f} V')
        attach_band_profile(model, conditions, mesh)
        bcL = contact_surface_bc(model, conditions, defects, 'left', E_ref, EF_left)
        bcR = contact_surface_bc(model, conditions, defects, 'right', E_ref, EF_right)
    else:
        EF_left = setup.layer_bulk.EF[0] if has_layers else E_ref
        EF_right = setup.layer_bulk.EF[-1] if has_layers else E_ref
        mesh = d3rp_mesh(conditions, False)
        attach_band_profile(model, conditions, mesh)
        bcL = contact_surface_bc(model, conditions, defects, 'left', E_ref, EF_left)
        bcR = contact_surface_bc(model, conditions, defects, 'right', E_ref, EF_right)
        interface = build_interface(conditions, model, mesh, bcL, bcR, defects.element_names)
        Y0, info0 = initial_profile(model, conditions, mesh, setup.cbulk, E_ref, bcL, bcR, setup.layer_bulk, interface)
        if setup.has_precips:
            Y0[1 + model.precips_index, :] = np.log(setup.z0 + conditions.solver.c_shift)[:, None]
        vR0 = 0.0
        print(f'Mesh: {mesh.J} nodes; initial band bending solved ({info0.qe_iterations} Newton iterations)')
    # interface states (conditions.interface_defects): their densities at the
    # start, in equilibrium with E_ref at the initial state, or those of the
    # start result; with an interfacial layer, the metal potential that makes
    # the starting state satisfy Gauss's law across the layer
    kT = conditions.kB * conditions.T_anneal
    if start is not None:
        interface = build_interface(conditions, model, mesh, bcL, bcR, defects.element_names)
    Z0 = None
    if interface is not None:
        previous = start.get('interface_states', None) if start is not None else None
        # a start result without interface states (e.g. a stage before the
        # interfaces of conditions.interfaces are added): the states start in
        # equilibrium with E_ref at the start profile, the sheet species at
        # their initial densities
        new_states = start is None or (previous is None and not interface_entries(conditions))
        if new_states:
            states = equilibrium_densities(interface, Y0[0], E_ref, kT)[0]
            set_metal_potential(interface, model, conditions, mesh, Y0[0], np.exp(Y0[1:]), states)
        else:
            if previous is None or np.asarray(previous.density_cm2).shape[0] != interface.n_unknowns:
                raise ValueError('D3RP1D_TD: conditions.interface_defects or conditions.interfaces differ from those '
                                 'of the start result')
            states = np.asarray(previous.density_cm2, dtype=float)[:, -1]
            interface.phi_metal = float(previous.phi_metal)
        Z0 = np.log(states + conditions.solver.c_shift)
    elif start is not None and start.get('interface_states', None) is not None:
        raise ValueError('D3RP1D_TD: the start result has interface states and conditions.interface_defects is empty')
    V0 = bias.voltage(0.0)
    print(f'Bias: V(0) = {V0:+.4f} V, series resistance {float(np.ravel(conditions.bias_series_resistance_ohm)[0]):g} ohm '
          f'({bias.series_resistance:g} ohm cm2 over {bias.device_area_cm2:g} cm2), dV_max {bias.dV_max:g} V'
          + ('; light on' if light is not None else ''))
    run_warnings = [] if bias.device_area_given else [DEVICE_AREA_MISSING]
    for message in run_warnings:
        print(f'Warning: {message}')
    steady_info = None
    if conditions.get('steady_state', False):
        # 1D.SS: start from the steady state at the drive of t = 0 (d3rp.steady_state)
        Y0, vR0, Z0, steady_info = steady_state(model, conditions, defects, mesh, bcL, bcR, Y0, bias=bias, vR0=vR0,
                                                light=light, interface=interface, Z0=Z0)
    sol = transient_frozen_defects(model, conditions, defects, mesh, bcL, bcR, Y0, bias=bias, vR0=vR0, light=light,
                    interface=interface, Z0=Z0)
    result = postprocess(sol, model, conditions, defects)
    if steady_info is not None:
        result.steady_state = steady_info
    if interface is not None:
        result.interface_states = interface_outputs(interface, sol.Yc, sol.Xc, model.Ns + 1, conditions, model)
        # sheet charge of states inside the wafer (the left contact's is part of sigma_L)
        inside = [k for k, info in enumerate(interface.entries) if 0 < info.node < mesh.J - 1]
        if inside:
            sheet = np.sum(result.interface_states.charge_C_cm2[inside], axis=0)
            result.Q_bulk = result.Q_bulk + sheet
            result.Q_total = result.Q_total + sheet
    result.V_applied = np.array([bias.voltage(t) for t in result.t])
    result = finish_result(result, sol, conditions, defects, setup, False, bcL, bcR)
    result.warnings = run_warnings
    currents = result.currents
    currents.I_total_A = bias.device_area_cm2 * np.asarray(currents.J_total)
    print(f'Currents: largest |J| {np.max(np.abs(currents.J_total)):.3e} A/cm2, '
          f'largest continuity error {np.max(currents.continuity_error):.1e}')
    return result


# ---------------------------------------------------------------- analysis
def lockin(t, signal, frequency_Hz, periods=2):
    """Complex amplitude A of signal ~ offset + drift*t + Re(A*exp(i*2*pi*f*t))
    over the last `periods` periods of (t, signal) (least squares)."""
    t = np.asarray(t, dtype=float)
    signal = np.asarray(signal, dtype=float)
    window = t >= t[-1] - periods / frequency_Hz
    tw = t[window]
    omega = 2 * np.pi * frequency_Hz
    basis = np.column_stack([np.ones(tw.size), tw - tw[0], np.cos(omega * tw), np.sin(omega * tw)])
    coefficients = np.linalg.lstsq(basis, signal[window], rcond=None)[0]
    return coefficients[2] - 1j * coefficients[3]


def small_signal_impedance(result, frequency_Hz, periods=2):
    """Impedance Z = V/J (ohm cm^2, complex) of a sine run (bias_function
    'sine') from the per-step device voltage and total current."""
    currents = result.currents
    V = lockin(currents.t, currents.V_device, frequency_Hz, periods)
    J = lockin(currents.t, currents.J_total, frequency_Hz, periods)
    return V / J


def capacitance_voltage(conditions, defects, rxns, start, voltages_V, frequency_Hz, amplitude_V=0.005,
                        hold_s=1e-3, periods=3, quiet=True, accept_warnings=False):
    """C-V: at each DC voltage, hold (step from the previous voltage, hold_s)
    and superpose a sine of amplitude_V at frequency_Hz for `periods`
    periods.  Returns a Struct with V, Z (ohm cm^2), C (F/cm^2: Im(1/Z)/omega,
    parallel equivalent circuit), G (S/cm^2: Re(1/Z)) and the last result.
    The conditions are used as given (their bias and t_out fields are set
    on a copy); use conditions.frozen_species_names for a fixed defect
    configuration.  The problem check (problem_check) runs once, on the first
    hold, before the quiet runs; accept_warnings as in D3RP1D_TD."""
    import contextlib
    import copy
    import io
    run_conditions = copy.deepcopy(conditions)
    for name in ('bias_function', 'bias_breakpoints_s', 'bias_dt_max_s'):
        run_conditions.pop(name, None)
    state = start
    V_previous = start.vR[-1]
    Z = []
    for V_dc in np.atleast_1d(voltages_V):
        hold = copy.deepcopy(run_conditions)
        hold.bias_times_s = [0.0, 0.0, hold_s]
        hold.bias_voltages_V = [V_previous, V_dc, V_dc]
        hold.t_out = [hold_s]
        sine = copy.deepcopy(run_conditions)
        sine.pop('bias_times_s', None)
        sine.pop('bias_voltages_V', None)
        sine.bias_function = 'sine'
        sine.bias_sine_offset_V = V_dc
        sine.bias_sine_amplitude_V = amplitude_V
        sine.bias_sine_frequency_Hz = frequency_Hz
        sine.t_out = [periods / frequency_Hz]
        if state is start:
            decide(check_conditions(hold, defects, rxns, 'D3RP1D_TD', start), 'capacitance_voltage', accept_warnings)
        output = io.StringIO() if quiet else None
        with (contextlib.redirect_stdout(output) if quiet else contextlib.nullcontext()):
            state = D3RP1D_TD(hold, defects, rxns, start=state, check_problem=False)
            result = D3RP1D_TD(sine, defects, rxns, start=state, check_problem=False)
        Z.append(small_signal_impedance(result, frequency_Hz, periods=min(2, periods)))
        V_previous = V_dc
    Z = np.array(Z)
    admittance = 1 / Z
    return Struct(V=np.atleast_1d(np.asarray(voltages_V, dtype=float)), Z=Z, C=admittance.imag / (2 * np.pi * frequency_Hz),
                  G=admittance.real, last=result)
