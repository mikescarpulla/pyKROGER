"""The steady state solver 1D.SS (pykroger.d3rp.steady_state): conditions.steady_state
starts D3RP1D_TD from the steady state at the drive of t = 0, which must be the
state a long transient reaches; the conserved combinations of species are held
at their start values; the forced continuation and pseudo-transient paths agree.
KROGER's twin is D3RP/D3RP_steady_state.m (examples/E28_steady_state.m)."""

import contextlib
import copy
import io

import numpy as np
import pytest

from pykroger.d3rp import hypothetical_ab
from pykroger.d3rp.steady_state import rref
from pykroger.d3rp.time_dependent import D3RP1D_TD


def _quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def _lit_diode(**changes):
    """The AB test diode under light at a reverse bias of 0.5 V through 10 ohm."""
    conditions, defects, rxns = _quiet(hypothetical_ab.setup)
    conditions.bias_series_resistance_ohm = 10.0
    conditions.device_area_cm2 = 1.0
    conditions.light_photon_flux_cm2_s = 1e17
    conditions.light_absorption_cm = 1e4
    for name, value in changes.items():
        conditions[name] = value
    return conditions, defects, rxns


def _steady(conditions, defects, rxns, method='auto'):
    run = copy.deepcopy(conditions)
    run.bias_times_s = [0.0]
    run.bias_voltages_V = [-0.5]
    run.t_out = [1e-3]
    run.steady_state = True
    run.solver.steady_state_method = method
    return _quiet(D3RP1D_TD, run, defects, rxns, accept_warnings=True)


def _long_transient(conditions, defects, rxns, end_s):
    run = copy.deepcopy(conditions)
    run.bias_times_s = [0.0, 1e-6]
    run.bias_voltages_V = [0.0, -0.5]
    run.t_out = [1e-6, 1e2, end_s]
    return _quiet(D3RP1D_TD, run, defects, rxns, accept_warnings=True)


def _relative_difference(first, second):
    return np.max(np.abs(first.C - second.C) / (np.abs(second.C) + 1e8))


@pytest.mark.parametrize('changes', [dict(frozen_processes={'defect_transport': True}), dict()],
                         ids=['frozen defect transport', 'mobile ions'])
def test_steady_state_is_where_a_long_transient_ends(changes):
    conditions, defects, rxns = _lit_diode(**changes)
    steady = _steady(conditions, defects, rxns)
    transient = _long_transient(conditions, defects, rxns, 1e6)
    assert steady.steady_state.converged
    assert steady.steady_state.relative_residual < 1e-9
    assert _relative_difference(steady.prof[0], transient.prof[-1]) < 1e-7
    assert np.max(np.abs(steady.prof[0].psi - transient.prof[-1].psi)) < 1e-8
    assert steady.vR[0] == pytest.approx(transient.vR[-1], rel=1e-9)
    # the transient from the steady state stays there
    assert _relative_difference(steady.prof[-1], steady.prof[0]) < 1e-8


def test_closed_ions_keep_their_amount():
    """With no exchange at the surfaces the amount of the mobile ions in the
    wafer is a global conservation law."""
    conditions, defects, rxns = _lit_diode(ambient_right=[float('nan')] * 4)
    steady = _steady(conditions, defects, rxns)
    assert steady.steady_state.converged
    assert steady.steady_state.laws == ['M_{i}^{+1} + M_{i}^{0} (in the wafer)', 'X_{B}^{0} + X_{B}^{-1}']
    dark = copy.deepcopy(conditions)
    dark.light_photon_flux_cm2_s = 0.0
    dark.bias_times_s = [0.0]
    dark.bias_voltages_V = [0.0]
    dark.t_out = [1e-12]
    start = _quiet(D3RP1D_TD, dark, defects, rxns, accept_warnings=True)
    names = list(steady.names)
    ions = [names.index('M_{i}^{+1}'), names.index('M_{i}^{0}')]
    x_cm = steady.prof[0].x_um * 1e-4
    lit_amount = np.trapezoid(steady.prof[0].C[:, ions].sum(axis=1), x_cm)
    start_amount = np.trapezoid(start.prof[0].C[:, ions].sum(axis=1), x_cm)
    assert lit_amount == pytest.approx(start_amount, rel=1e-6)
    # the light moved the ions (the law is not trivially kept)
    assert np.max(np.abs(steady.prof[0].C[:, ions[0]] - start.prof[0].C[:, ions[0]])) > 1e9


def test_forced_paths_agree():
    conditions, defects, rxns = _lit_diode(frozen_processes={'defect_transport': True})
    by_continuation = _steady(conditions, defects, rxns, 'continuation')
    by_time = _steady(conditions, defects, rxns, 'pseudo-transient')
    assert by_continuation.steady_state.method == 'continuation'
    assert by_time.steady_state.method.startswith('pseudo-transient')
    assert _relative_difference(by_time.prof[0], by_continuation.prof[0]) < 1e-7
    assert by_time.vR[0] == pytest.approx(by_continuation.vR[0], rel=1e-9)


def test_off_by_default():
    conditions, defects, rxns = _lit_diode(frozen_processes={'defect_transport': True})
    run = copy.deepcopy(conditions)
    run.bias_times_s = [0.0]
    run.bias_voltages_V = [0.0]
    run.t_out = [1e-6]
    result = _quiet(D3RP1D_TD, run, defects, rxns, accept_warnings=True)
    assert result.get('steady_state') is None


def test_rref():
    A = np.array([[1.0, 2.0, 1.0], [2.0, 4.0, 0.0], [1.0, 2.0, 3.0]])
    R, pivots = rref(A)
    assert list(pivots) == [0, 2]
    np.testing.assert_allclose(R, [[1, 2, 0], [0, 0, 1], [0, 0, 0]], atol=1e-14)


def test_steady_state_with_tunneling_feedback():
    """The steady state solver with conditions.schottky_tunneling_feedback and
    trap-assisted tunneling on (one tunneling floor per Schottky barrier, the
    AB wafer with a 1 eV barrier of test_d3rp_trap_tunneling) gives a finite
    state, the state a long transient at the same bias reaches."""
    from test_d3rp_trap_tunneling import _ab
    conditions, defects, rxns, _ = _ab()
    conditions.schottky_tunneling_feedback = True
    conditions.bias_series_resistance_ohm = 10.0
    conditions.device_area_cm2 = 1.0
    conditions.frozen_processes = {'defect_transport': True}
    steady = _steady(conditions, defects, rxns)
    assert steady.steady_state.converged
    assert np.all(np.isfinite(steady.prof[0].C))
    transient = _long_transient(conditions, defects, rxns, 1e5)
    assert _relative_difference(steady.prof[0], transient.prof[-1]) < 1e-5
    assert steady.vR[0] == pytest.approx(transient.vR[-1], rel=1e-6)
