"""Time protocols of KROGER.D3RP1D-TD: piecewise-linear tables (sweeps, steps)
or functions of time, used for the source voltage and the light intensity.

A table (times, values) is linear between its points and held at its end
values outside them; a time listed twice is a step, left-continuous (the
value jumps just after that time).  The transient lands on every table
time and restarts its BDF history after each step.
"""

import numpy as np

from ..functions import resolve


class PiecewiseProtocol:
    """value(t) from a table or a function f(t, conditions); nothing is copied
    into the conditions."""

    def __init__(self, conditions, times=None, values=None, function=None, breakpoints=None, name='protocol'):
        self.jump_times = np.zeros(0)
        if function is not None:
            if isinstance(function, str):
                function = resolve(function)
            self._function = lambda t: float(function(t, conditions))
            self.breakpoints = np.asarray([] if breakpoints is None else breakpoints, dtype=float).ravel()
            self._times = None
            return
        times = np.asarray(times, dtype=float).ravel()
        values = np.asarray(values, dtype=float).ravel()
        if times.size != values.size or times.size == 0:
            raise ValueError(f'{name}: the time and value tables need the same (nonzero) length')
        if np.any(np.diff(times) < 0):
            raise ValueError(f'{name}: the times must not decrease')
        self._times = times
        self._values = values
        self.breakpoints = np.unique(times)
        self.jump_times = times[1:][np.diff(times) == 0]

    def value(self, t):
        """Value at t, left-continuous at the steps."""
        if self._times is None:
            return self._function(t)
        times = self._times
        if t <= times[0]:
            return self._values[0]
        if t > times[-1]:
            return self._values[-1]
        k = int(np.searchsorted(times, t, side='left'))     # times[k-1] < t <= times[k] (first of equal times)
        if t == times[k]:
            return self._values[k]
        t0 = times[k - 1]
        V0 = self._values[k - 1]
        return V0 + (self._values[k] - V0) * (t - t0) / (times[k] - t0)

    def value_after(self, t):
        """Right limit at t (differs from value(t) at a step)."""
        if self._times is None:
            return self._function(t)
        times = self._times
        k = int(np.searchsorted(times, t, side='right')) - 1
        if 0 <= k < times.size and abs(times[k] - t) <= 1e-12 * max(abs(t), 1e-30):
            return self._values[k]
        return self.value(t)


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


def bias_table_steps(step_times_s, step_values, V_initial=0.0):
    """Table of steps: V_initial until step_times_s[0], then step_values[k]
    from step_times_s[k] on (instantaneous jumps).  Also usable for the light
    intensity (light_times_s, light_factors)."""
    times = [0.0]
    values = [V_initial]
    for t_step, value in zip(np.atleast_1d(step_times_s), np.atleast_1d(step_values)):
        times.extend([t_step, t_step])
        values.extend([values[-1], value])
    return np.array(times), np.array(values)


def bias_table_staircase(V_start, V_end, n_steps, step_duration_s, t_first_s=None):
    """Staircase J-V protocol (the I-V schedule of the ASU PVRD-FASP solver,
    measured from a snapshot of a previous run): V_start until t_first_s
    (default step_duration_s), then n_steps equal steps to V_end, each held
    step_duration_s.  Returns (times, voltages, measurement_times): the
    table and the end of every hold (V_start and each step), where the
    quasi-steady current is read (left-continuous: the value before the next
    step)."""
    if t_first_s is None:
        t_first_s = step_duration_s
    step_times = t_first_s + step_duration_s * np.arange(n_steps)
    step_values = V_start + (V_end - V_start) * np.arange(1, n_steps + 1) / n_steps
    times, voltages = bias_table_steps(step_times, step_values, V_initial=V_start)
    end = step_times[-1] + step_duration_s
    times = np.append(times, end)
    voltages = np.append(voltages, V_end)
    measurement_times = np.append(step_times, end)
    return times, voltages, measurement_times
