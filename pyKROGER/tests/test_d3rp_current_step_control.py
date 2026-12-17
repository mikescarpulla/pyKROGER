"""Terminal current in the time-step control of D3RP1D_TD (solver option
current_step_control, pykroger.d3rp.transient; MATLAB D3RP/D3RP_transient.m)."""

import contextlib
import copy
import io

import numpy as np
import pytest

from pykroger.d3rp import hypothetical_ab
from pykroger.d3rp.common import set_solver_defaults
from pykroger.d3rp.problem_check import check_conditions
from pykroger.d3rp.run import D3RP1D
from pykroger.d3rp.time_dependent import D3RP1D_TD
from pykroger.d3rp.transient import _current_error
from pykroger.struct import Struct

# end current (A/cm2) of the AB run below with the time-step tolerance
# rtol = 2e-6 (converged in rtol), and of the MATLAB code (Octave 8.4,
# examples/E36_current_step_control.m) with current_step_control at the
# default rtol = 0.02 (340 steps there, 341 here: the uncertainty taken off
# the current's error is the spread of the current between the faces, which
# is round-off, so the two codes can choose different steps; the ends then
# agree to 3e-4, far inside the 8 % time error of rtol 0.02)
CONVERGED_END_CURRENT = 4.633e-6
MATLAB_END_CURRENT_CONTROLLED = 4.2654663e-6


def _quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


@pytest.fixture(scope='module')
def ab_start():
    conditions, defects, rxns = _quiet(hypothetical_ab.setup)
    # the loose tolerance (the default before December 2026), where the end
    # current is far off without the control; the KROGER numbers were made there
    conditions.solver.rtol = 0.02
    start = _quiet(D3RP1D, conditions, defects, rxns, accept_warnings=True)
    return conditions, defects, rxns, start


def _biased_run(ab_start, solver_changes):
    """2 V on the AB wafer (Schottky contact on the left) for 1 us."""
    conditions, defects, rxns, start = ab_start
    run = copy.deepcopy(conditions)
    run.bias_times_s = [0, 1e-9, 1e-6]
    run.bias_voltages_V = [0, 2.0, 2.0]
    run.t_out = [1e-9, 1e-7, 1e-6]
    run.bias_series_resistance_ohm = 0.0
    run.device_area_cm2 = 1.0
    for field, value in solver_changes.items():
        if value is None:
            del run.solver[field]
        else:
            run.solver[field] = value
    return _quiet(D3RP1D_TD, run, defects, rxns, start, accept_warnings=True)


def test_defaults_are_off():
    conditions = set_solver_defaults(Struct())
    assert conditions.solver.current_step_control is False
    assert conditions.solver.current_atol_A_cm2 == 1e-12


def test_current_error_of_the_extrapolation():
    # a current linear in time is extrapolated exactly
    times = [0.0, 1.0, 2.0]
    currents = [1.0, 2.0, 3.0]
    exact = [0.0, 0.0, 0.0]
    assert _current_error(times, currents, exact, 3.0, 1.0, 4.0, 0.0, 0.02, 1e-12) == pytest.approx(0.0, abs=1e-12)
    # the error of a step that departs from the quadratic extrapolation:
    # |J - J_pred| * dt / (t_new - t_first) / (rtol * |J|)
    assert _current_error(times, currents, exact, 3.0, 1.0, 5.0, 0.0, 0.02, 1e-12) == \
        pytest.approx(1.0 / 3.0 / (0.02 * 5.0))
    # with two known currents (one point after a history reset unknown) the
    # linear extrapolation and its factor 0.5 dt / (t_new - t_first)
    assert _current_error([0.0, 1.0, 2.0], [np.nan, 2.0, 3.0], exact, 3.0, 1.0, 5.0, 0.0, 0.02, 1e-12) == \
        pytest.approx(1.0 * 0.5 / 2.0 / (0.02 * 5.0))
    # fewer than two known currents: no control
    assert _current_error([0.0, 1.0], [np.nan, 2.0], exact, 2.0, 1.0, 9.0, 0.0, 0.02, 1e-12) == 0.0
    # the currents' own uncertainty (their spread between the faces) is not
    # counted: spread 0.1 in this step and 0.05 in each history step, whose
    # Lagrange weights at t = 3 are 1, -3 and 3 (7 * 0.05 + 0.1 = 0.45)
    spreads = [0.05, 0.05, 0.05]
    assert _current_error(times, currents, spreads, 3.0, 1.0, 5.0, 0.1, 0.02, 1e-12) == \
        pytest.approx((1.0 - 0.45) / 3.0 / (0.02 * 5.0))
    assert _current_error(times, currents, spreads, 3.0, 1.0, 4.3, 0.1, 0.02, 1e-12) == 0.0


def test_off_by_default_gives_the_same_run(ab_start):
    default = _biased_run(ab_start, {'current_step_control': None, 'current_atol_A_cm2': None})
    off = _biased_run(ab_start, {'current_step_control': False})
    assert np.array_equal(np.ravel(default.currents.t), np.ravel(off.currents.t))
    assert np.array_equal(np.ravel(default.currents.J_total), np.ravel(off.currents.J_total))


def test_current_control_brings_the_end_current_close_to_converged(ab_start):
    off = _biased_run(ab_start, {'current_step_control': False})
    on = _biased_run(ab_start, {'current_step_control': True})
    J_off = float(np.ravel(off.currents.J_total)[-1])
    J_on = float(np.ravel(on.currents.J_total)[-1])
    # without the control the default rtol leaves the end current ~2.5x low
    assert abs(J_off - CONVERGED_END_CURRENT) > 0.5 * CONVERGED_END_CURRENT
    assert abs(J_on - CONVERGED_END_CURRENT) < 0.15 * CONVERGED_END_CURRENT
    # MATLAB = Python (to the time error, see MATLAB_END_CURRENT_CONTROLLED)
    assert J_on == pytest.approx(MATLAB_END_CURRENT_CONTROLLED, rel=1e-3)


def test_checker_messages(ab_start):
    conditions = copy.deepcopy(ab_start[0])
    conditions.solver.current_step_control = 'yes'
    conditions.solver.current_atol_A_cm2 = -1
    report = check_conditions(conditions, solver='D3RP1D_TD')
    assert 'conditions.solver.current_step_control must be true or false' in report.errors
    assert any(error.startswith('conditions.solver.current_atol_A_cm2') for error in report.errors)
    conditions.solver.current_step_control = True
    conditions.solver.current_atol_A_cm2 = 1e-10
    report = check_conditions(conditions, solver='D3RP1D_TD')
    assert not [error for error in report.errors if 'current_' in error]


def test_unresolved_current_does_not_stop_the_run(ab_start):
    # at zero bias the terminal current is only noise against the drift and
    # diffusion currents; the control no longer drives the step below dt_min
    # (examples/E36_current_step_control.m part c)
    conditions, defects, rxns, start = ab_start
    run = copy.deepcopy(conditions)
    run.bias_times_s = [0, 1e-9, 1e-6]
    run.bias_voltages_V = [0, 0.0, 0.0]
    run.t_out = [1e-9, 1e-7, 1e-6]
    run.bias_series_resistance_ohm = 0.0
    run.device_area_cm2 = 1.0
    run.solver.current_step_control = True
    result = _quiet(D3RP1D_TD, run, defects, rxns, start, accept_warnings=True)
    assert np.ravel(result.currents.t)[-1] == pytest.approx(1e-6, rel=1e-12)
