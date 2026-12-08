"""KROGER.D3RP1D with an applied bias: time-dependent drift-diffusion-reaction-
Poisson with a voltage source (and optional series resistance) across the
wafer, and the currents of every mobile charged species.

The device-model features (voltage protocols, contact recombination
velocities, series resistance, conduction + displacement currents,
small-signal impedance) follow those of Driftfusion (Calado, Gelmetti,
Barnes et al., github.com/barnesgroupICL/Driftfusion, J. Comput. Electron.
2022); this is an independent implementation on top of the D3RP1D
discretization, no Driftfusion code is used.

Conventions
-----------
* V (volts) is the potential of the left contact (x = 0) relative to the
  right contact (x = L).  It equals vR*kBT of D3RP1D, the offset of the
  electron electrochemical potential at x = L relative to x = 0, so the
  floating D3RP1D reports its open-circuit voltage on the same scale.
* Current densities (A/cm^2) are along +x (from the left contact through
  the wafer to the right one): a resistor has J = V/R > 0.
* External circuit: V_device = V_source(t) - R_s*J (conditions.
  bias_series_resistance_ohm_cm2, default 0).  R_s -> infinity gives the
  floating (open-circuit) wafer of D3RP1D.

Inputs (conditions)
-------------------
bias_times_s, bias_voltages_V : piecewise-linear V_source(t); a time listed
    twice is a step (left-continuous: the jump happens just after it).
    The protocol is held at its last value after the table ends.
bias_function : instead of the table, a callable f(t, conditions) -> V or
    a registered function name; 'sine' is built in (bias_sine_offset_V,
    bias_sine_amplitude_V, bias_sine_frequency_Hz) for impedance.
bias_breakpoints_s : (optional, with bias_function) times the steps must hit.
bias_dV_max : largest change of V_source per time step (V, default 0.01).
bias_dt_max_s : largest time step (s; default: 1/50 period for 'sine', inf).
The surfaces, ambients and the rest are those of D3RP1D (both faces are
always simulated); conditions.carrier_surface_velocity_left_cm_s /
_right_cm_s give finite surface recombination velocities to the carriers.
"""

import numpy as np

from ..functions import resolve
from ..struct import Struct
from .geometry import d3rp_mesh, mesh_from_nodes, surface_bc
from .initial import initial_profile
from .postprocess import postprocess
from .run import build_model, finish_result
from .transient import transient


# ---------------------------------------------------------------- protocols
def bias_table_cyclic_sweep(V_start, V_turns, scan_rate_V_s, cycles=1, t_start=0.0, hold_start_s=0.0):
    """Piecewise-linear table (times, voltages) of a cyclic sweep at constant
    scan rate: V_start -> V_turns[0] -> V_turns[1] -> ... -> V_start, repeated
    `cycles` times, after an optional hold at V_start."""
    corners = [V_start] + list(np.atleast_1d(V_turns)) + [V_start]
    times = [t_start]
    voltages = [V_start]
    if hold_start_s > 0:
        times.append(t_start + hold_start_s)
        voltages.append(V_start)
    for _ in range(int(cycles)):
        for V_next in corners[1:]:
            times.append(times[-1] + abs(V_next - voltages[-1]) / scan_rate_V_s)
            voltages.append(V_next)
    return np.array(times), np.array(voltages)


def bias_table_steps(step_times_s, step_voltages_V, V_initial=0.0):
    """Table of voltage steps: V_initial until step_times_s[0], then
    step_voltages_V[k] from step_times_s[k] on (instantaneous jumps)."""
    times = [0.0]
    voltages = [V_initial]
    for t_step, V_step in zip(np.atleast_1d(step_times_s), np.atleast_1d(step_voltages_V)):
        times.extend([t_step, t_step])
        voltages.extend([voltages[-1], V_step])
    return np.array(times), np.array(voltages)


def _sine(t, conditions):
    return conditions.bias_sine_offset_V + conditions.bias_sine_amplitude_V * np.sin(
        2 * np.pi * conditions.bias_sine_frequency_Hz * t)


class BiasProtocol:
    """V_source(t) of a run (from the conditions; nothing is copied into them)."""

    def __init__(self, conditions):
        self.dV_max = float(conditions.get('bias_dV_max', 0.01))
        self.series_resistance = float(conditions.get('bias_series_resistance_ohm_cm2', 0.0))
        dt_max = conditions.get('bias_dt_max_s', None)
        self.jump_times = np.zeros(0)
        if 'bias_function' in conditions:
            function = conditions.bias_function
            if isinstance(function, str) and function == 'sine':
                function = _sine
                if dt_max is None:
                    dt_max = 1 / (50 * conditions.bias_sine_frequency_Hz)
            elif isinstance(function, str):
                function = resolve(function)
            self._function = lambda t: float(function(t, conditions))
            self.breakpoints = np.asarray(conditions.get('bias_breakpoints_s', []), dtype=float).ravel()
            self._times = None
        else:
            times = np.asarray(conditions.bias_times_s, dtype=float).ravel()
            voltages = np.asarray(conditions.bias_voltages_V, dtype=float).ravel()
            if times.size != voltages.size or times.size == 0:
                raise ValueError('conditions.bias_times_s and bias_voltages_V need the same (nonzero) length')
            if np.any(np.diff(times) < 0):
                raise ValueError('conditions.bias_times_s must not decrease')
            self._times = times
            self._voltages = voltages
            self.breakpoints = np.unique(times)
            self.jump_times = times[1:][np.diff(times) == 0]
        self.dt_max = np.inf if dt_max is None else float(dt_max)

    def voltage(self, t):
        """V_source(t), left-continuous at the steps."""
        if self._times is None:
            return self._function(t)
        times = self._times
        if t <= times[0]:
            return self._voltages[0]
        if t > times[-1]:
            return self._voltages[-1]
        k = int(np.searchsorted(times, t, side='left'))     # times[k-1] < t <= times[k] (first of equal times)
        t0 = times[k - 1]
        t1 = times[k]
        V0 = self._voltages[k - 1]
        V1 = self._voltages[k]
        if t == t1:
            return V1
        return V0 + (V1 - V0) * (t - t0) / (t1 - t0)

    def voltage_after(self, t):
        """Right limit of V_source at t (differs from voltage(t) at a step)."""
        if self._times is None:
            return self._function(t)
        times = self._times
        k = int(np.searchsorted(times, t, side='right')) - 1
        if 0 <= k < times.size and abs(times[k] - t) <= 1e-12 * max(abs(t), 1e-30):
            return self._voltages[k]
        return self.voltage(t)


# ---------------------------------------------------------------- driver
def _start_state(start, model, conditions):
    """Unknowns (nv x J), mesh and vR (kBT) of the last output of a previous run."""
    if list(start.names) != list(model.names):
        raise ValueError('D3RP1D_bias: the start result has a different species list')
    if start.symmetric:
        raise ValueError('D3RP1D_bias: the start result is a symmetric half wafer; it needs both faces')
    kT = conditions.kB * conditions.T_anneal
    P = start.prof[-1]
    mesh = mesh_from_nodes(Struct(), P.x_um * 1e-4)
    mesh.symmetric = False
    mesh.L0 = mesh.x[-1]
    Y0 = np.vstack([P.psi / kT, np.log(np.maximum(P.C.T, 1e-200))])
    return Y0, mesh, start.vR[-1] / kT


def D3RP1D_bias(conditions, defects, rxns, start=None, precips=None):
    """Time-dependent D3RP1D with a voltage source across the wafer.

    start (optional): a previous result of D3RP1D or D3RP1D_bias (same
    conditions and database, both faces simulated); the run starts from its
    last profile, mesh and terminal voltage, at t = 0.  Without start the
    initial state is that of D3RP1D (initial bulk, quasi-equilibrium band
    bending, V = 0).  The source follows the protocol of the conditions (see
    the module help); output profiles at conditions.t_out.

    Returns the D3RP1D result plus V_applied (source voltage at the output
    times) and currents (one row per time step: t, V_applied, V_device,
    J_total, continuity_error, conduction current of every species and the
    displacement current at the first and last face; see d3rp.postprocess);
    each profile has J_species, J_displacement and J_total at the faces.
    """
    if conditions.get('surface_growth_flag', 'Off') == 'On':
        raise ValueError('D3RP1D_bias: surface growth is not supported with an applied bias')
    bias = BiasProtocol(conditions)
    setup = build_model(conditions, defects, rxns, precips)
    model = setup.model
    E_ref = setup.E_ref
    if start is not None:
        Y0, mesh, vR0 = _start_state(start, model, conditions)
        E_ref = start.E_ref
        setup.E_ref = E_ref
        print(f'Start: last profile of the previous run ({mesh.J} nodes), V = {vR0 * conditions.kB * conditions.T_anneal:+.4f} V')
        bcL = surface_bc(model, conditions, defects, 'left', E_ref)
        bcR = surface_bc(model, conditions, defects, 'right', E_ref)
    else:
        mesh = d3rp_mesh(conditions, False)
        bcL = surface_bc(model, conditions, defects, 'left', E_ref)
        bcR = surface_bc(model, conditions, defects, 'right', E_ref)
        Y0, info0 = initial_profile(model, conditions, mesh, setup.cbulk, E_ref, bcL, bcR)
        if setup.has_precips:
            Y0[1 + model.precips_index, :] = np.log(setup.z0 + conditions.solver.c_shift)[:, None]
        vR0 = 0.0
        print(f'Mesh: {mesh.J} nodes; initial band bending solved ({info0.qe_iterations} Newton iterations)')
    V0 = bias.voltage(0.0)
    print(f'Bias: V(0) = {V0:+.4f} V, series resistance {bias.series_resistance:g} ohm cm2, dV_max {bias.dV_max:g} V')
    sol = transient(model, conditions, defects, mesh, bcL, bcR, Y0, bias=bias, vR0=vR0)
    result = postprocess(sol, model, conditions, defects)
    result.V_applied = np.array([bias.voltage(t) for t in result.t])
    result = finish_result(result, sol, conditions, defects, setup, False, bcL, bcR)
    currents = result.currents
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
