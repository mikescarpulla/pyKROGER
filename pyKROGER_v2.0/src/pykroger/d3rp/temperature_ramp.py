"""Temperature that changes during a stage of a D3RP problem (off by
default): the stage fields temperature_times_s and temperature_K, a
piecewise-linear table of the temperature against the time from the start
of the stage (held at its end values outside the table; a time listed twice
is a step, left-continuous), and temperature_dT_max_K (default 1 K).

run_problem splits such a stage into consecutive pieces, each a D3RP1D_TD
run at one temperature: the mean of the table over the piece, with the
pieces cut at the table's times and short enough that the temperature
changes by at most temperature_dT_max_K over each.  Every quantity that
depends on the temperature (bands, effective densities of states, rate
constants, diffusivities, contact and tunneling terms) is then evaluated at
that piece's temperature, and each piece starts from the last profile of the
one before, with the bulk Fermi level of its own temperature at the ohmic
faces (D3RP1D_TD keep_start_reference=False).  The drive tables of the stage
(bias_times_s and bias_voltages_V, light_times_s and light_factors, the
times_s and factors of conditions.defect_generation, bias_breakpoints_s) are
cut to each piece and shifted to its start, so the drive is the same as in
one run.  Each piece's outputs are the stage's output times inside it and
its end.  A drive given as a function (bias_function, generation_function)
cannot be cut and is refused, as is a steady-state stage.

A stage without the table runs at conditions.T_anneal, the temperature of
the material section.

MATLAB: D3RP/D3RP_temperature_ramp_pieces.m, D3RP_temperature_ramp_window.m.
"""

import math

import numpy as np

from ..struct import Struct
from .protocols import PiecewiseProtocol

FIELDS = ('temperature_times_s', 'temperature_K', 'temperature_dT_max_K')

# drive tables of a stage that are cut to each piece: (times, values)
_TABLES = (('bias_times_s', 'bias_voltages_V'), ('light_times_s', 'light_factors'))


def has_temperature_ramp(stage):
    return stage.get('temperature_times_s', None) is not None or stage.get('temperature_K', None) is not None


def temperature_problems(stage):
    """Errors of the temperature fields of one stage (empty when none)."""
    if not has_temperature_ramp(stage):
        return []
    errors = []
    times = np.atleast_1d(np.asarray(stage.get('temperature_times_s', np.nan), dtype=float)).ravel()
    values = np.atleast_1d(np.asarray(stage.get('temperature_K', np.nan), dtype=float)).ravel()
    if times.size == 0 or values.size != times.size or np.any(~np.isfinite(times)) or np.any(np.diff(times) < 0) \
            or np.any(~np.isfinite(values)) or np.any(values <= 0):
        errors.append('temperature_times_s, temperature_K: nondecreasing times (s) and as many temperatures > 0 (K)')
    if 'temperature_dT_max_K' in stage:
        step = np.atleast_1d(np.asarray(stage.temperature_dT_max_K, dtype=float)).ravel()
        if step.size != 1 or not np.isfinite(step[0]) or step[0] <= 0:
            errors.append('temperature_dT_max_K must be one positive number (K)')
    for field in ('bias_function', 'generation_function'):
        if stage.get(field, None) is not None:
            errors.append(f'temperature_times_s cannot be used with {field}: a function of time cannot be cut into '
                          'the pieces of the temperature table (give a table instead)')
    if stage.get('steady_state', False):
        errors.append('temperature_times_s cannot be used in a steady-state stage (steady_state true)')
    return errors


def temperature_pieces(stage):
    """The pieces of a stage with a temperature table: a list of Structs with
    t_from, t_to (s from the start of the stage) and T_K (the mean of the
    table over the piece)."""
    duration = float(np.max(np.atleast_1d(stage.output_times_s)))
    table = PiecewiseProtocol(Struct(), times=stage.temperature_times_s, values=stage.temperature_K,
                              name='temperature_times_s, temperature_K')
    step = float(stage.get('temperature_dT_max_K', 1.0))
    cuts = [0.0] + [float(t) for t in table.breakpoints if 0 < t < duration * (1 - 1e-12)] + [duration]
    pieces = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        # linear between a and b: the change over the interval sets the number of pieces
        change = abs(table.value(b) - table.value_after(a))
        n = max(1, int(math.ceil(change / step - 1e-9)))
        edges = np.linspace(a, b, n + 1)
        for t_from, t_to in zip(edges[:-1], edges[1:]):
            mean = 0.5 * (table.value_after(float(t_from)) + table.value(float(t_to)))
            pieces.append(Struct(t_from=float(t_from), t_to=float(t_to), T_K=float(mean)))
    return pieces


def _window_table(times, values, t_from, t_to):
    """The table (times, values) on [t_from, t_to], shifted to start at 0
    (exact: the same value at every time of the piece, steps included)."""
    table = PiecewiseProtocol(Struct(), times=times, values=values, name='table')
    times = np.atleast_1d(np.asarray(times, dtype=float)).ravel()
    values = np.atleast_1d(np.asarray(values, dtype=float)).ravel()
    tol = 1e-12 * max(abs(t_to), 1e-30)
    new_times = [0.0]
    new_values = [table.value_after(t_from)]
    for t, v in zip(times, values):
        if t_from + tol < t < t_to - tol:
            new_times.append(t - t_from)
            new_values.append(v)
    new_times.append(t_to - t_from)
    new_values.append(table.value(t_to))
    return np.array(new_times), np.array(new_values)


def window_stage(stage, piece, first, name):
    """The stage of one piece: the stage's fields with its drive tables cut to
    the piece and shifted to its start, its output times inside the piece and
    its end, and add_at_start only in the first piece."""
    t_from, t_to = piece.t_from, piece.t_to
    out = Struct()
    for field, value in stage.items():
        if field in FIELDS:
            continue
        out[field] = value
    for times_field, values_field in _TABLES:
        if stage.get(times_field, None) is not None and stage.get(values_field, None) is not None:
            out[times_field], out[values_field] = _window_table(stage[times_field], stage[values_field], t_from, t_to)
    if stage.get('bias_breakpoints_s', None) is not None:
        points = np.atleast_1d(np.asarray(stage.bias_breakpoints_s, dtype=float)).ravel()
        out.bias_breakpoints_s = points[(points > t_from) & (points < t_to)] - t_from
    if stage.get('defect_generation', None) is not None:
        entries = stage.defect_generation
        single = isinstance(entries, dict)
        entries = [entries] if single else list(entries)
        windowed = []
        for entry in entries:
            entry = Struct(entry)
            if entry.get('times_s', None) is not None:
                entry.times_s, entry.factors = _window_table(entry.times_s, entry.get('factors', np.nan), t_from, t_to)
            windowed.append(entry)
        out.defect_generation = windowed[0] if single else windowed
    outputs = np.atleast_1d(np.asarray(stage.output_times_s, dtype=float)).ravel()
    tol = 1e-12 * max(t_to, 1e-30)
    inside = outputs[(outputs > t_from + tol) & (outputs < t_to - tol)] - t_from
    out.output_times_s = np.concatenate([inside, [t_to - t_from]])
    if not first:
        out.pop('add_at_start', None)
    out.name = name
    return out
