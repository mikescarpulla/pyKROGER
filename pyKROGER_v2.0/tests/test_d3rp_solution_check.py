"""Post-run solution checks of D3RP1D and D3RP1D_TD
(pykroger.d3rp.solution_check; MATLAB D3RP/D3RP_solution_check_run.m)."""

import contextlib
import copy
import io

import numpy as np
import pytest

from pykroger.d3rp import hypothetical_ab
from pykroger.d3rp.run import D3RP1D
from pykroger.d3rp.solution_check import SOLUTION_CHECK_TOLERANCES, check_solution, format_checks
from pykroger.d3rp.time_dependent import D3RP1D_TD


def _quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


@pytest.fixture(scope='module')
def equilibrium():
    conditions, defects, rxns = hypothetical_ab.setup(hypothetical_ab.default_parameters())
    result = _quiet(D3RP1D, conditions, defects, rxns)
    return conditions, defects, rxns, result


def _status(rows):
    return {row.name: row.status for row in rows}


def test_equilibrium_run_stores_checks_with_no_failure(equilibrium):
    conditions, defects, rxns, result = equilibrium
    status = _status(result.checks)
    assert 'fail' not in status.values(), format_checks(result.checks)
    for name in ('Poisson residual', 'charge balance', 'current continuity', 'contact conditions',
                 'site occupancy', 'quasi-Fermi levels', 'output times'):
        assert status[name] == 'pass', format_checks(result.checks)
    assert status['detailed balance'] == 'info'


def test_biased_run_passes_external_circuit(equilibrium):
    conditions, defects, rxns, start = equilibrium
    biased = copy.deepcopy(conditions)
    biased.bias_times_s = [0, 1e-9, 1e-6]
    biased.bias_voltages_V = [0, 0.5, 0.5]
    biased.bias_series_resistance_ohm = 0.0
    biased.device_area_cm2 = 1.0
    biased.t_out = [1e-9, 1e-7, 1e-6]
    result = _quiet(D3RP1D_TD, biased, defects, rxns, start)
    status = _status(result.checks)
    assert 'fail' not in status.values(), format_checks(result.checks)
    assert status['external circuit'] == 'pass'


def test_recheck_matches_stored_checks(equilibrium):
    conditions, defects, rxns, result = equilibrium
    rows = check_solution(result, conditions, defects, rxns, print_summary=False)
    stored = {row.name: row for row in result.checks}
    for row in rows:
        assert row.status == stored[row.name].status
        if np.isfinite(row.value):
            assert row.value == pytest.approx(stored[row.name].value, rel=1e-9, abs=1e-30)


def test_tampered_potential_fails_and_warns(equilibrium):
    conditions, defects, rxns, result = equilibrium
    tampered = copy.deepcopy(result)
    tampered.prof[1].psi = np.asarray(tampered.prof[1].psi) * 1.01
    rows = check_solution(tampered, conditions, defects, rxns, print_summary=False)
    status = _status(rows)
    assert status['Poisson residual'] == 'fail'
    assert status['quasi-Fermi levels'] == 'fail'
    assert 'WARNING' in format_checks(rows)


def test_expect_equilibrium_judges_detailed_balance(equilibrium):
    conditions, defects, rxns, result = equilibrium
    judged = copy.deepcopy(conditions)
    judged.expect_equilibrium = True
    rows = check_solution(result, judged, defects, rxns, print_summary=False)
    assert _status(rows)['detailed balance'] == 'pass'


def test_tolerances_are_named_once():
    for name in ('poisson_residual_kT', 'charge_balance', 'element_conservation', 'current_continuity',
                 'external_circuit', 'detailed_balance', 'rejected_steps_per_step'):
        assert SOLUTION_CHECK_TOLERANCES[name] > 0
