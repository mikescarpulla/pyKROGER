"""Generation of defects during a stage of KROGER.D3RP1D-TD (off by default):
a source term in the balances of chosen species, for example the Frenkel
pairs an ion beam makes while it is on.

Inputs (conditions.defect_generation: one struct or a list of them)
---------------------------------------------------------------------
species        names of the species made (each at the rate below), e.g.
               ['Ga_{i}^{+3}', 'V_{Ga}^{-3}'] for Ga Frenkel pairs
rate_cm3_s     the rate at the peak of the depth profile (cm^-3 s^-1): one
               number, or one per species
x_from_um, x_to_um
               a uniform rate between these positions (um from the left
               face; default the whole wafer), or instead
profile_x_um, profile_values
               a depth profile, piecewise linear between the table points,
               relative to rate_cm3_s and zero outside the table
times_s, factors
               the relative rate in time, piecewise linear and held at its
               end values outside the table (a time listed twice is a step;
               default 1 at all times; d3rp.protocols)
name           optional label

The rate is integrated exactly over each control volume (the profile is
piecewise linear), so the total made per unit area does not depend on the
mesh.  The species made enter the residual as -source*volume, like the
light's electron-hole pairs (d3rp.light).  The transient lands on the times
of the table, restarts its BDF history after a step, and limits the change
of each factor per step to defect_generation_dfactor_max (default 0.05).
It also integrates the particles made in the interior nodes with the BDF
formula of the steps (currents.generated), which the solution checker counts
in the conservation of the elements and the charge.

Not in steady-state stages, whose element totals are conserved.
MATLAB: D3RP/D3RP_defect_generation_setup.m, D3RP_defect_generation_source.m.
"""

import numpy as np

from ..struct import Struct
from .protocols import PiecewiseProtocol

FIELD = 'defect_generation'


def _entries(conditions):
    value = conditions.get(FIELD, None)
    if value is None:
        return []
    if isinstance(value, dict):
        return [Struct(value)]
    return [Struct(entry) for entry in value if entry is not None]


def _text_list(value):
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return [str(v) for v in np.atleast_1d(np.asarray(value, dtype=object)).ravel()]


def has_defect_generation(conditions):
    return len(_entries(conditions)) > 0


def defect_generation_setup(model, conditions):
    """The defect sources of conditions.defect_generation (None when there are none)."""
    entries = _entries(conditions)
    if not entries:
        return None
    names = list(model.names)
    sources = []
    for k, entry in enumerate(entries):
        label = f'conditions.{FIELD}[{k}]'
        species_names = _text_list(entry.get('species', None))
        if not species_names:
            raise ValueError(f'{label}.species: name the species made')
        missing = [name for name in species_names if name not in names]
        if missing:
            raise ValueError(f'{label}.species: not simulated species: ' + ', '.join(missing))
        species = np.array([names.index(name) for name in species_names], dtype=int)
        rate = np.atleast_1d(np.asarray(entry.get('rate_cm3_s', np.nan), dtype=float)).ravel()
        if rate.size == 1:
            rate = np.full(species.size, rate[0])
        if rate.size != species.size or np.any(~np.isfinite(rate)) or np.any(rate < 0):
            raise ValueError(f'{label}.rate_cm3_s: one rate >= 0 (cm^-3 s^-1), or one per species')
        if 'profile_x_um' in entry:
            x_table = np.asarray(entry.profile_x_um, dtype=float).ravel() * 1e-4
            values = np.asarray(entry.get('profile_values', np.nan), dtype=float).ravel()
            if x_table.size < 2 or values.size != x_table.size or np.any(np.diff(x_table) <= 0) or \
                    np.any(~np.isfinite(values)) or np.any(values < 0):
                raise ValueError(f'{label}.profile_x_um, profile_values: two or more increasing positions (um) '
                                 'and as many values >= 0')
        else:
            x_from = float(entry.get('x_from_um', -np.inf)) * 1e-4
            x_to = float(entry.get('x_to_um', np.inf)) * 1e-4
            if not x_to > x_from:
                raise ValueError(f'{label}.x_from_um, x_to_um: x_to_um must be above x_from_um')
            x_table = np.array([x_from, x_to])
            values = np.ones(2)
        if 'times_s' in entry:
            intensity = PiecewiseProtocol(conditions, times=entry.times_s, values=entry.get('factors', None),
                                          name=f'{label} (times_s, factors)')
        else:
            intensity = PiecewiseProtocol(conditions, times=[0.0], values=[1.0], name=label)
        sources.append(Struct(name=str(entry.get('name', f'source {k + 1}')), species=species, rate=rate,
                              x_table=x_table, values=values, intensity=intensity))
    breakpoints = np.concatenate([source.intensity.breakpoints for source in sources])
    jump_times = np.concatenate([source.intensity.jump_times for source in sources])
    return Struct(sources=sources, Ns=int(model.Ns), breakpoints=breakpoints, jump_times=jump_times,
                  dfactor_max=float(conditions.get('defect_generation_dfactor_max', 0.05)))


def profile_cell_integrals(x_table, values, x):
    """Integral of the piecewise-linear profile (x_table, values; zero
    outside) over each control volume of the nodes x (cm), exact."""
    x = np.asarray(x, dtype=float)
    edges = np.concatenate([[x[0]], 0.5 * (x[1:] + x[:-1]), [x[-1]]])
    lo = max(x_table[0], edges[0])
    hi = min(x_table[-1], edges[-1])
    if not hi > lo:
        return np.zeros(x.size)
    inside = x_table[(x_table > lo) & (x_table < hi)]
    clipped = np.clip(edges, lo, hi)
    points = np.unique(np.concatenate([[lo, hi], inside, clipped]))
    if np.isinf(x_table[0]) or np.isinf(x_table[-1]):
        profile = np.full(points.size, float(values[0]))
    else:
        profile = np.interp(points, x_table, values)
    cumulative = np.concatenate([[0.0], np.cumsum(0.5 * (profile[1:] + profile[:-1]) * np.diff(points))])
    at_edges = np.interp(clipped, points, cumulative)
    return np.diff(at_edges)


def defect_generation_source(setup, x, t):
    """Particles made per unit area in each control volume (Ns x J, cm^-2 s^-1) at time t."""
    source = np.zeros((setup.Ns, np.asarray(x).size))
    for entry in setup.sources:
        factor = entry.intensity.value(t)
        if factor == 0:
            continue
        cells = profile_cell_integrals(entry.x_table, entry.values, x) * factor
        np.add.at(source, entry.species, entry.rate[:, None] * cells[None, :])
    return source


def largest_factor_change(setup, t, t_next):
    """Largest change of a source's relative rate between t (right limit) and t_next."""
    return max(abs(entry.intensity.value(t_next) - entry.intensity.value_after(t)) for entry in setup.sources)
