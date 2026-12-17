"""The eight KROGER solver names and the choice between them (pyKROGER).

Every KROGER problem is one of eight kinds: 0D (one uniform crystal) or 1D (a
wafer resolved in depth), solved for equilibrium (EQ), steady state (SS), a
transient under constant drive (TR) or a fully time-dependent drive (TD).
Each name runs an existing engine, so its results are exactly those of the
engine called directly:

    0D.EQ   EQ                 defect equilibrium at conditions.T_equilibrium
    0D.SS   qfl_steady_state   chargestates at fixed quasi-Fermi levels (qfl_T)
    0D.TR   DK                 0D kinetics, one temperature, constant generation
    0D.TD   DK (or SQ)         0D kinetics with a temperature history, timed
                               generation or light (SQ for SQ_time cooling)
    1D.EQ   (not built yet)    the wafer in equilibrium
    1D.SS   D3RP1D_TD with conditions.steady_state: the wafer starts from its
                               steady state under the drive at t = 0
                               (d3rp.steady_state), then runs to t_out
    1D.TR   D3RP1D, or D3RP1D_TD with constant bias and light
    1D.TD   D3RP1D_TD          bias, light or generation that change in time
                               (D3RP1D for an anneal whose defect generation,
                               conditions.defect_generation, changes in time)

TR is TD with constant drive: the same engine, and the name only tells the
checker to confirm that the drive is constant.  solver_choice(conditions)
reads the conditions and returns the name that fits; solver_problems(name,
conditions) lists what does not fit a given name; solve(name, ...) checks,
then runs the engine.  MATLAB: KROGER.solve, solver_choice.m,
solver_problems.m, solver_names.m (core).
"""
import numpy as np

from .struct import Struct

SOLVER_NAMES = ('0D.EQ', '0D.SS', '0D.TR', '0D.TD', '1D.EQ', '1D.SS', '1D.TR', '1D.TD')
NOT_BUILT = ('1D.EQ',)
# fields that only a D3RP1D_TD run reads (d3rp.time_dependent.BiasProtocol, d3rp.light)
DEVICE_FIELDS = ('bias_times_s', 'bias_voltages_V', 'bias_function', 'bias_series_resistance_ohm',
                 'light_photon_flux_cm2_s', 'generation_function')


def _has(conditions, field):
    """True when the field is present and not empty."""
    if field not in conditions:
        return False
    value = conditions[field]
    if value is None:
        return False
    if isinstance(value, str):
        return len(value) > 0
    if callable(value):
        return True
    return np.size(value) > 0


def _changes(conditions, field):
    """True when a numeric table in the field holds more than one value."""
    if not _has(conditions, field):
        return False
    values = np.atleast_1d(np.asarray(conditions[field], dtype=float)).ravel()
    return bool(np.unique(values).size > 1)


def _device_drive_changes(conditions):
    """Reasons why the bias, light or generation of a D3RP1D_TD run change in time."""
    reasons = []
    for field in ('bias_function', 'generation_function'):
        if _has(conditions, field):
            reasons.append(f'{field} is given')
    if _changes(conditions, 'bias_voltages_V'):
        reasons.append('bias_voltages_V changes')
    if _has(conditions, 'light_photon_flux_cm2_s') and _changes(conditions, 'light_factors'):
        reasons.append('light_factors changes')
    return reasons + _defect_generation_changes(conditions)


def _defect_generation_changes(conditions):
    """Reasons why the defect generation (conditions.defect_generation,
    d3rp.defect_generation) of a wafer run changes in time: an entry whose
    factors table holds more than one value."""
    value = conditions.get('defect_generation', None)
    if value is None:
        return []
    entries = [value] if isinstance(value, dict) else [entry for entry in value if entry is not None]
    reasons = []
    for k, entry in enumerate(entries):
        if _has(entry, 'times_s') and _changes(entry, 'factors'):
            label = 'defect_generation' if len(entries) == 1 else f'defect_generation[{k}]'
            reasons.append(f'{label} changes')
    return reasons


def _dk_drive_changes(conditions):
    """Reasons why the temperature, generation or light of a DK run change in
    time: the shared fields (T_anneal, light_times_s and light_factors,
    defect_generation) or the old names."""
    reasons = []
    if _has(conditions, 'DK_T'):
        if _changes(conditions, 'DK_T'):
            reasons.append('DK_T changes')
    elif _changes(conditions, 'T_anneal'):
        reasons.append('T_anneal changes')
    if _has(conditions, 'light_times_s') and _changes(conditions, 'light_factors'):
        reasons.append('light_factors changes')
    if _has(conditions, 'DK_light_time'):
        reasons.append('DK_light_time is given')
    reasons += _defect_generation_changes(conditions)
    sources = conditions.get('DK_generation', None)
    if sources is not None:
        for source in (sources if isinstance(sources, (list, tuple)) else [sources]):
            if np.size(source.get('time', [])) > 0:
                reasons.append(f"generation {source.get('name', '')} has a time table".replace('  ', ' '))
    return reasons


def solver_choice(conditions):
    """The solver name that fits the conditions, and why.

    Returns a Struct: name, engine (the function that runs it) and reason (one
    sentence).  The fields read are the ones each engine needs, in this
    order: bias, light or generation fields (D3RP1D_TD), SQ_time (SQ),
    DK_time (DK), qfl_T (qfl_steady_state), T_anneal and t_out (D3RP1D), else
    T_equilibrium (EQ).
    """
    device = [field for field in DEVICE_FIELDS if _has(conditions, field)]
    if device and conditions.get('steady_state', False):
        return Struct(name='1D.SS', engine='D3RP1D_TD',
                      reason='a wafer started from its steady state under the drive at t = 0 (steady_state)')
    if device:
        changes = _device_drive_changes(conditions)
        if changes:
            return Struct(name='1D.TD', engine='D3RP1D_TD', reason='a wafer where ' + ', '.join(changes))
        return Struct(name='1D.TR', engine='D3RP1D_TD', reason='a wafer with constant bias and light')
    if _has(conditions, 'SQ_time'):
        return Struct(name='0D.TD', engine='SQ', reason='a cooling history (SQ_time)')
    if _has(conditions, 'DK_time'):
        changes = _dk_drive_changes(conditions)
        if changes:
            return Struct(name='0D.TD', engine='DK', reason='0D kinetics where ' + ', '.join(changes))
        return Struct(name='0D.TR', engine='DK', reason='0D kinetics at one temperature with constant generation')
    if _has(conditions, 'qfl_T'):
        return Struct(name='0D.SS', engine='qfl_steady_state', reason='fixed quasi-Fermi levels (qfl_T)')
    if _has(conditions, 'T_anneal') and _has(conditions, 't_out'):
        changes = _defect_generation_changes(conditions)
        if changes:
            return Struct(name='1D.TD', engine='D3RP1D',
                          reason='an isothermal wafer anneal where ' + ', '.join(changes))
        return Struct(name='1D.TR', engine='D3RP1D', reason='an isothermal wafer anneal (T_anneal, t_out)')
    return Struct(name='0D.EQ', engine='EQ', reason='no time, drive or wafer fields (T_equilibrium)')


def solver_problems(name, conditions):
    """What does not fit the solver name for these conditions: a list of
    Structs (level 'error' or 'warning', message).  Errors: an unknown name,
    a solver not built yet, a 0D name for a wafer problem or the reverse.
    Errors also for another kind (EQ, SS) than solver_choice picks.  Warning:
    TR named for a drive that changes (it runs as TD).  TD named for a
    constant drive is fine: TD covers it."""
    problems = []
    if name not in SOLVER_NAMES:
        problems.append(Struct(level='error', message=f"solver '{name}' is not one of {', '.join(SOLVER_NAMES)}"))
        return problems
    if name in NOT_BUILT:
        problems.append(Struct(level='error', message=f"solver '{name}' is not built yet; run '1D.TR' or '1D.TD' "
                                                       "to long times meanwhile"))
        return problems
    choice = solver_choice(conditions)
    if name == '1D.SS' and choice.name in ('1D.SS', '1D.TR', '1D.TD'):
        # the steady state is found for the drive at t = 0; the run after it follows the drive
        changes = _device_drive_changes(conditions)
        if changes:
            problems.append(Struct(level='warning', message=f"solver '1D.SS' finds the steady state of the drive at t = 0, "
                                                             f"but the drive then changes ({', '.join(changes)})"))
        return problems
    if choice.name == '1D.SS' and name in ('1D.TR', '1D.TD'):
        problems.append(Struct(level='error', message=f"solver '{name}' does not fit these conditions: steady_state is set, "
                                                       "which is '1D.SS'"))
        return problems
    if name[:2] != choice.name[:2]:
        problems.append(Struct(level='error', message=f"solver '{name}' does not fit these conditions: they describe "
                                                       f"{choice.reason}, which is '{choice.name}'"))
        return problems
    if name == choice.name or (name[3:] == 'TD' and choice.name[3:] == 'TR'):
        # TD covers a constant drive too
        return problems
    if name[3:] == 'TR' and choice.name[3:] == 'TD':
        problems.append(Struct(level='warning', message=f"solver '{name}' asks for a constant drive, but these conditions "
                                                         f"describe {choice.reason}; it runs as '{choice.name}'"))
        return problems
    problems.append(Struct(level='error', message=f"solver '{name}' does not fit these conditions: they describe "
                                                   f"{choice.reason}, which is '{choice.name}'"))
    return problems


def solve(name, conditions, defects, rxns=None, start=None, precips=None, dbt_params=None, accept_warnings=False):
    """Runs a KROGER problem by its solver name ('0D.EQ' ... '1D.TD', or None
    or 'auto' for the one solver_choice picks).  The problems of
    solver_problems act as those of the D3RP problem checker: errors stop the
    run, warnings ask whether to go on unless accept_warnings.  Returns the
    engine's result unchanged."""
    from .d3rp.problem_check import decide, new_report
    choice = solver_choice(conditions)
    if name is None or name == 'auto':
        name = choice.name
        print(f'Solver: {name} ({choice.reason})')
    report = new_report()
    for problem in solver_problems(name, conditions):
        report[problem.level + 's'].append(problem.message)
    decide(report, 'solve', accept_warnings)
    engine = choice.engine
    if name == '1D.SS':
        import copy
        conditions = copy.copy(conditions)
        conditions.steady_state = True
        engine = 'D3RP1D_TD'
    if engine == 'EQ':
        from .equilibrium import EQ
        return EQ(conditions, defects)
    if engine == 'qfl_steady_state':
        from .d3rp.qfl import qfl_steady_state
        return qfl_steady_state(conditions, defects, rxns)
    if engine == 'SQ':
        from .kinetics.dk import SQ
        return SQ(conditions, defects, rxns, precips)
    if engine == 'DK':
        from .kinetics.dk import DK
        return DK(conditions, defects, rxns, precips, dbt_params)
    if engine == 'D3RP1D':
        from .d3rp.run import D3RP1D
        return D3RP1D(conditions, defects, rxns, precips, accept_warnings=accept_warnings)
    from .d3rp.time_dependent import D3RP1D_TD
    return D3RP1D_TD(conditions, defects, rxns, start, precips, accept_warnings=accept_warnings)
