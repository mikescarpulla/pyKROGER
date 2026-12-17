"""Self-heating of the wafer during a stage of a D3RP problem (off by
default): one uniform wafer temperature T_w from the heat balance

    C dT_w/dt = P_electrical + P_other - (T_w - T_sink)/R_th,

with the stage fields
  self_heating_flag                    'On' or 'Off' (default)
  self_heating_thermal_resistance_K_W  R_th, wafer to heat sink (K/W)
  self_heating_heat_capacity_J_K       C, the wafer and what heats with it (J/K)
  self_heating_power_W                 P_other, other heat into the wafer, such
                                       as an ion beam (W; one value, or a
                                       table with self_heating_power_times_s,
                                       piecewise linear, a time listed twice
                                       is a step; default 0)
  self_heating_power_times_s           the times of that table (s from the
                                       start of the stage)
  self_heating_dT_max_K                the largest change of T_w over one
                                       piece (default 1 K)
P_electrical is the electrical power delivered to the device, A J V_device
(A = device_area_cm2, J = J_total, V_device the voltage across the device
without the series resistor), all of it counted as heat: in a steady state
that is exact.  At a change of the bias the energy that charges the device
capacitance (at most about C_device V^2 per change) is counted as heat too,
and on discharge it comes back as negative power; with a heat capacity of a
real wafer (1e-3 J/K and up) that moves T_w by microkelvins.  A device that
gives power out, such as a lit solar cell, heats less.
Where in the wafer the heat is made does not matter for one uniform T_w,
so Joule, recombination and contact (Peltier) heat are all in A J V.

T_sink is the stage's temperature: the temperature table of the stage (T_anneal with T_anneal_times_s,
d3rp.temperature_ramp) or one temperature (the stage's or the material's
T_anneal).  The wafer starts at the sink temperature, or at the wafer
temperature the stage before ended at when that stage had self-heating too.

run_problem runs such a stage as consecutive pieces, each a D3RP1D_TD run at
one temperature, as for a temperature table: every quantity that depends on
the temperature is evaluated at the piece's temperature, and each piece
starts from the last profile of the one before.  The temperature is updated
between pieces, outside the Newton iteration: the length of the next piece
is chosen so that T_w changes by about self_heating_dT_max_K over it (at
most the time to the next breakpoint of the tables, and at most 4 times the
piece before; the pieces are also cut at the output times and at the times
of the drive tables), the piece runs at the mean of T_w at its start and its
predicted end, and after it the heat balance is integrated exactly over the
piece with the piece's mean electrical power and P_other and T_sink as
their tables (linear between breakpoints).  A piece whose T_w changed by
more than 1.5 self_heating_dT_max_K is run again at half the length.

Each piece's result holds result.self_heating: Struct(t_from_s, t_to_s
(from the start of the stage), T_run_K (the temperature the piece ran at),
T_start_K, T_end_K (the wafer temperature at its ends), electrical_power_W,
other_power_W, sink_T_K (means over the piece)).  self_heating_history
gathers them into the wafer temperature against time.  The run's
conditions are never changed: each piece's own copy of the conditions has
its temperature, as for a temperature table.

MATLAB: D3RP/D3RP_self_heating_*.m.
"""

import math

import numpy as np

from ..struct import Struct
from .protocols import PiecewiseProtocol

FIELDS = ('self_heating_flag', 'self_heating_thermal_resistance_K_W', 'self_heating_heat_capacity_J_K',
          'self_heating_power_W', 'self_heating_power_times_s', 'self_heating_dT_max_K')
DEFAULT_DT_MAX_K = 1.0
# a piece whose temperature changed by more than this many dT_max is run again at half the length
REDO_FACTOR = 1.5
MAX_HALVINGS = 8
# the next piece is at most this many times longer than the one before
GROWTH = 4.0


def self_heating_on(stage):
    """True when the stage's self_heating_flag is 'On' (default 'Off')."""
    value = stage.get('self_heating_flag', None)
    return value is not None and str(value) == 'On'


def _given(stage, field):
    return stage.get(field, None) is not None


def _number(stage, field):
    value = np.atleast_1d(np.asarray(stage.get(field), dtype=float)).ravel()
    return value


def self_heating_problems(stage):
    """Errors of the self-heating fields of one stage (empty when none)."""
    errors = []
    used = [field for field in FIELDS if _given(stage, field)]
    if not used:
        return errors
    flag = stage.get('self_heating_flag', None)
    if flag is not None and str(flag) not in ('On', 'Off'):
        return ["self_heating_flag must be 'On' or 'Off'"]
    if not self_heating_on(stage):
        return errors
    for field, unit in (('self_heating_thermal_resistance_K_W', 'K/W'), ('self_heating_heat_capacity_J_K', 'J/K')):
        if not _given(stage, field):
            errors.append(f'self-heating needs {field} ({unit}, > 0)')
            continue
        value = _number(stage, field)
        if value.size != 1 or not np.isfinite(value[0]) or value[0] <= 0:
            errors.append(f'{field} must be one positive number ({unit})')
    if _given(stage, 'self_heating_dT_max_K'):
        step = _number(stage, 'self_heating_dT_max_K')
        if step.size != 1 or not np.isfinite(step[0]) or step[0] <= 0:
            errors.append('self_heating_dT_max_K must be one positive number (K)')
    if _given(stage, 'self_heating_power_W'):
        power = _number(stage, 'self_heating_power_W')
        if _given(stage, 'self_heating_power_times_s'):
            times = _number(stage, 'self_heating_power_times_s')
            if times.size == 0 or power.size != times.size or np.any(~np.isfinite(times)) \
                    or np.any(np.diff(times) < 0) or np.any(~np.isfinite(power)):
                errors.append('self_heating_power_times_s, self_heating_power_W: nondecreasing times (s) and as many '
                              'powers (W)')
        elif power.size != 1 or not np.isfinite(power[0]):
            errors.append('self_heating_power_W without self_heating_power_times_s is one power (W)')
    elif _given(stage, 'self_heating_power_times_s'):
        errors.append('self_heating_power_times_s needs self_heating_power_W')
    for field in ('bias_function', 'generation_function'):
        if stage.get(field, None) is not None:
            errors.append(f'self-heating cannot be used with {field}: a function of time cannot be cut into the '
                          'pieces of the run (give a table instead)')
    if stage.get('steady_state', False):
        errors.append('self-heating cannot be used in a steady-state stage (steady_state true)')
    return errors


def _table(times, values, name):
    return PiecewiseProtocol(Struct(), times=times, values=values, name=name)


class SelfHeating:
    """The heat balance of one stage: the inputs, the tables of P_other and
    T_sink, and the wafer temperature as the pieces go."""

    def __init__(self, stage, T_sink, T_start=None):
        self.R = float(_number(stage, 'self_heating_thermal_resistance_K_W')[0])
        self.C = float(_number(stage, 'self_heating_heat_capacity_J_K')[0])
        self.dT_max = float(_number(stage, 'self_heating_dT_max_K')[0]) if _given(stage, 'self_heating_dT_max_K') \
            else DEFAULT_DT_MAX_K
        self.duration = float(np.max(np.atleast_1d(stage.output_times_s)))
        if _given(stage, 'self_heating_power_W'):
            power = _number(stage, 'self_heating_power_W')
            times = _number(stage, 'self_heating_power_times_s') if _given(stage, 'self_heating_power_times_s') \
                else np.zeros(1)
        else:
            power, times = np.zeros(1), np.zeros(1)
        self.power = _table(times, power, 'self_heating_power_W')
        # T_sink: a table (times, T) or one temperature
        self.sink = _table(T_sink[0], T_sink[1], 'T_anneal')
        times = [self.power.breakpoints, self.sink.breakpoints, _drive_times(stage)]
        cuts = [float(t) for t in np.concatenate(times) if 0 < t < self.duration * (1 - 1e-12)]
        self.cuts = sorted(set(cuts)) + [self.duration]
        self.T = float(self.sink.value_after(0.0)) if T_start is None else float(T_start)
        self.t = 0.0
        self.electrical_power = 0.0
        self.last_length = None

    def _mean(self, table, a, b):
        """The mean of a piecewise-linear table over [a, b] (no breakpoint
        inside: the pieces are cut at them)."""
        return 0.5 * (table.value_after(a) + table.value(b))

    def advance(self, length, electrical_power):
        """The wafer temperature after length seconds from the present one,
        exact for a constant electrical power and P_other and T_sink linear in
        time (as their tables are between breakpoints), and the means of
        P_other and T_sink over that time."""
        a, b = self.t, self.t + length
        other = self._mean(self.power, a, b)
        sink = self._mean(self.sink, a, b)
        # the drive u = T_sink + R (P_electrical + P_other), linear over the piece
        u_start = self.sink.value_after(a) + self.R * (electrical_power + self.power.value_after(a))
        u_end = self.sink.value(b) + self.R * (electrical_power + self.power.value(b))
        tau = self.R * self.C
        lag = (u_end - u_start) / length * tau if length > 0 else 0.0
        T_end = u_end - lag + (self.T - u_start + lag) * math.exp(-length / tau)
        return T_end, other, sink

    def next_length(self):
        """The length of the next piece: to the next breakpoint, about dT_max of
        change at the present rate, at most GROWTH times the piece before."""
        remaining_to_cut = min(c for c in self.cuts if c > self.t * (1 + 1e-12) + 1e-300) - self.t
        _, other, sink = self.advance(remaining_to_cut, self.electrical_power)
        rate = (self.electrical_power + other - (self.T - sink) / self.R) / self.C
        length = remaining_to_cut
        if rate != 0:
            length = min(length, self.dT_max / abs(rate))
        # the exponential approach: one piece may not cross much of the time constant at a large change
        if self.last_length is not None:
            length = min(length, GROWTH * self.last_length)
        # do not leave a sliver before the breakpoint
        if remaining_to_cut - length < 1e-3 * remaining_to_cut:
            length = remaining_to_cut
        return max(length, 1e-12 * max(self.duration, 1e-30))

    def piece_temperature(self, length):
        """The temperature to run the next piece at: the mean of T_w at its
        start and its predicted end (with the last electrical power)."""
        T_end, _, _ = self.advance(length, self.electrical_power)
        return 0.5 * (self.T + T_end)

    def done(self):
        return self.t >= self.duration * (1 - 1e-12)


def _drive_times(stage):
    """The output times and the times of the drive tables of a stage (s)."""
    times = [np.atleast_1d(np.asarray(stage.output_times_s, dtype=float)).ravel()]
    for field in ('bias_times_s', 'light_times_s', 'bias_breakpoints_s'):
        if stage.get(field, None) is not None:
            times.append(np.atleast_1d(np.asarray(stage[field], dtype=float)).ravel())
    entries = stage.get('defect_generation', None)
    if entries is not None:
        for entry in ([entries] if isinstance(entries, dict) else list(entries)):
            if entry.get('times_s', None) is not None:
                times.append(np.atleast_1d(np.asarray(entry['times_s'], dtype=float)).ravel())
    return np.concatenate(times)


def electrical_power_W(result, conditions):
    """The mean electrical power delivered to the device over a run (W): A
    times the integral of J_total V_device over the steps (trapezoid rule),
    over the run's length."""
    from .series_resistance import device_area
    currents = result.get('currents', None)
    if currents is None:
        return 0.0
    t = np.ravel(np.asarray(currents.t, dtype=float))
    p = np.ravel(np.asarray(currents.J_total, dtype=float)) * np.ravel(np.asarray(currents.V_device, dtype=float))
    area = device_area(conditions)[0]
    if t.size < 2 or t[-1] <= t[0]:
        return float(area * p[-1]) if p.size else 0.0
    return float(area * np.trapezoid(p, t) / (t[-1] - t[0]))


def self_heating_history(results):
    """The wafer temperature of the pieces of a run_problem run with
    self-heating: Struct(t_s (from the start of the run), T_K, and per piece
    T_run_K, electrical_power_W, other_power_W, sink_T_K, t_from_s, t_to_s)."""
    t, T, rows = [], [], []
    for result in results:
        record = result.get('self_heating', None)
        if record is None:
            continue
        start = float(result.get('stage_start_s', 0.0)) - record.t_from_s
        if not t:
            t.append(start + record.t_from_s)
            T.append(record.T_start_K)
        t.append(start + record.t_to_s)
        T.append(record.T_end_K)
        rows.append([start + record.t_from_s, start + record.t_to_s, record.T_run_K, record.electrical_power_W,
                     record.other_power_W, record.sink_T_K])
    rows = np.array(rows) if rows else np.zeros((0, 6))
    return Struct(t_s=np.array(t), T_K=np.array(T), t_from_s=rows[:, 0], t_to_s=rows[:, 1], T_run_K=rows[:, 2],
                  electrical_power_W=rows[:, 3], other_power_W=rows[:, 4], sink_T_K=rows[:, 5])
