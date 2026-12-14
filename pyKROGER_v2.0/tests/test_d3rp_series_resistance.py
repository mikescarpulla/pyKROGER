"""Series resistance in ohms and the device area of D3RP1D_TD
(d3rp.series_resistance; MATLAB D3RP/D3RP_series_resistance.m and its helpers)."""

import contextlib
import io
import os

import numpy as np
import pytest

from pykroger.d3rp import hypothetical_ab
from pykroger.d3rp.problem import load_problem, problem_conditions
from pykroger.d3rp.problem_check import check_conditions, check_stages
from pykroger.d3rp.series_resistance import (DEVICE_AREA_MISSING, checked_series_resistance_ohm_cm2, device_area,
                                             series_resistance_ohm_cm2)
from pykroger.struct import Struct

HERE = os.path.dirname(os.path.abspath(__file__))
AG_TID = os.path.join(HERE, '..', 'problems', 'ag_tid_sim')


def _quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def _biased(conditions):
    conditions.bias_times_s = np.array([0.0])
    conditions.bias_voltages_V = np.array([-1.0])
    conditions.t_out = np.array([1.0])
    return conditions


def test_series_resistance_in_ohms_times_the_area():
    assert series_resistance_ohm_cm2(Struct(bias_series_resistance_ohm=2.0, device_area_cm2=0.5)) == 1.0
    assert device_area(Struct()) == (1.0, False)
    assert device_area(Struct(device_area_cm2=0.01)) == (0.01, True)
    assert series_resistance_ohm_cm2(Struct(bias_series_resistance_ohm=3.0)) == 3.0
    with pytest.raises(ValueError, match='bias_series_resistance_ohm .* is missing'):
        series_resistance_ohm_cm2(Struct())
    # a finished run of an older version is re-checked with its own input
    assert checked_series_resistance_ohm_cm2(Struct(bias_series_resistance_ohm_cm2=5.0)) == 5.0
    assert checked_series_resistance_ohm_cm2(Struct()) == 0.0


def test_series_resistance_is_checked_before_the_run():
    conditions, defects, rxns = _quiet(hypothetical_ab.setup)
    _biased(conditions)
    report = check_conditions(conditions, defects, rxns, 'D3RP1D_TD')
    assert any('bias_series_resistance_ohm (ohm, of the external circuit) is missing' in m for m in report.errors)
    # the equilibrium solver has no external circuit
    assert not any('series resistance' in m for m in check_conditions(conditions, defects, rxns, 'D3RP1D').errors)
    conditions.bias_series_resistance_ohm = 0.0
    report = check_conditions(conditions, defects, rxns, 'D3RP1D_TD')
    assert report.errors == [] and report.notes == [DEVICE_AREA_MISSING]
    conditions.device_area_cm2 = 1e-2
    assert check_conditions(conditions, defects, rxns, 'D3RP1D_TD').notes == []
    for field, value, text in (('bias_series_resistance_ohm', -1.0, 'must be one finite number, zero or positive'),
                               ('device_area_cm2', 0.0, 'device_area_cm2 (the device area) must be one positive'),
                               ('bias_series_resistance_ohm_cm2', 1.0, 'is no longer an input')):
        bad = Struct(conditions)
        bad[field] = value
        assert any(text in m for m in check_conditions(bad, defects, rxns, 'D3RP1D_TD').errors), field


def test_problem_stage_with_the_old_input_is_refused():
    problem, folder = load_problem(os.path.join(AG_TID, 'Ag_TID_sim_v7_problem.json'))
    conditions, defects, rxns = problem_conditions(problem, folder)
    assert check_stages(problem, conditions, defects, rxns).errors == []
    for stage in problem.stages:
        del stage['bias_series_resistance_ohm']
    errors = check_stages(problem, conditions, defects, rxns).errors
    assert any(m.startswith('every stage: the series resistance') for m in errors)
    for stage in problem.stages:
        stage.bias_series_resistance_ohm_cm2 = 0
    errors = check_stages(problem, conditions, defects, rxns).errors
    assert any('bias_series_resistance_ohm_cm2 is no longer an input' in m for m in errors)


def _resistor():
    parameters = hypothetical_ab.default_parameters()
    parameters.donor_total_cm3 = 1e5
    parameters.donor_mobility_cm2_Vs = 0.0
    parameters.right_donor_concentration_cm3 = 1e5
    conditions, defects, rxns = _quiet(hypothetical_ab.setup, parameters)
    conditions.EFs_ref = 'bulk'
    conditions.bias_times_s = [0, 1e-9, 1e-6]
    conditions.bias_voltages_V = [0, 0.1, 0.1]
    conditions.t_out = [1e-9, 1e-7, 1e-6]
    return conditions, defects, rxns


def test_area_scales_the_resistance_and_gives_the_current():
    from pykroger import D3RP1D_TD
    conditions, defects, rxns = _resistor()
    conditions.bias_series_resistance_ohm = 0.0
    result = _quiet(D3RP1D_TD, conditions, defects, rxns)
    assert result.warnings == [DEVICE_AREA_MISSING]
    row = [row for row in result.checks if row.name == 'device area'][0]
    assert row.status == 'info' and row.detail == DEVICE_AREA_MISSING
    J_open = float(result.currents.J_total[-1])
    # R_s * area equal to the wafer's resistance (ohm cm2) halves the current
    conditions.device_area_cm2 = 4.0
    conditions.bias_series_resistance_ohm = (0.1 / J_open) / 4.0
    result = _quiet(D3RP1D_TD, conditions, defects, rxns)
    assert result.warnings == []
    assert abs(float(result.currents.J_total[-1]) / (0.5 * J_open) - 1) < 1e-8
    assert np.allclose(result.currents.I_total_A, 4.0 * np.asarray(result.currents.J_total), rtol=0, atol=0)
    status = {row.name: row.status for row in result.checks}
    assert status['external circuit'] == 'pass'
    assert [row for row in result.checks if row.name == 'device area'][0].detail == 'cm2, from the problem'
