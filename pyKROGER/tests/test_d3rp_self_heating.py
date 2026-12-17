"""Self-heating of the wafer in a stage of a problem (self_heating_flag,
self_heating_thermal_resistance_K_W, self_heating_heat_capacity_J_K,
self_heating_power_W, self_heating_power_times_s, self_heating_dT_max_K;
pykroger.d3rp.self_heating, MATLAB D3RP_self_heating_*.m): off by default,
the checks, the exact heat balance with other power only, a wafer that
follows a sink temperature table, the temperature carried into a next
stage, and the electrothermal steady state T = T_sink + R_th A J V of the
AB wafer in forward bias."""

import math

import numpy as np
import pytest

import pykroger.d3rp.problem as problem_module
from pykroger.d3rp.problem import run_problem
from pykroger.d3rp.problem_check import check_conditions, new_report
from pykroger.d3rp.self_heating import SelfHeating, self_heating_history, self_heating_on, self_heating_problems
from pykroger.struct import Struct

from test_d3rp_trap_tunneling import _ab, _quiet

# KROGER examples/E39_self_heating.m: (c) the number of pieces of the two
# stages; (d) the number of pieces, the wafer temperature above the sink at
# the end (K) and the end J_total (A/cm2)
MATLAB_BEAM_PIECES = 30
MATLAB_FORWARD = (13, 8.821317275173e-01, -1.764263453664e-02)


def _stage(V=0.0, end=1e-6, **fields):
    stage = Struct(name='heat', output_times_s=[0.1 * end, end], bias_times_s=[0.0, 1e-9, end],
                   bias_voltages_V=[0.0, V, V])
    stage.update(fields)
    return stage


def _heat(**fields):
    base = dict(self_heating_flag='On', self_heating_thermal_resistance_K_W=1000.0,
                self_heating_heat_capacity_J_K=1e-10)
    base.update(fields)
    return base


def test_off_by_default():
    assert not self_heating_on(_stage())
    assert not self_heating_on(_stage(self_heating_flag='Off'))
    assert self_heating_problems(_stage()) == []
    assert self_heating_problems(_stage(self_heating_flag='Off')) == []
    assert self_heating_on(_stage(**_heat()))
    assert self_heating_problems(_stage(**_heat())) == []


def test_checks():
    def problems(**fields):
        return ' '.join(self_heating_problems(_stage(**fields)))
    assert "'On' or 'Off'" in problems(self_heating_flag='yes')
    assert 'self_heating_thermal_resistance_K_W' in problems(self_heating_flag='On',
                                                             self_heating_heat_capacity_J_K=1e-6)
    assert 'self_heating_heat_capacity_J_K' in problems(**_heat(self_heating_heat_capacity_J_K=-1.0))
    assert 'self_heating_dT_max_K' in problems(**_heat(self_heating_dT_max_K=0.0))
    assert 'as many' in problems(**_heat(self_heating_power_W=[0.0, 1.0], self_heating_power_times_s=[0.0]))
    assert 'needs self_heating_power_W' in problems(**_heat(self_heating_power_times_s=[0.0]))
    assert 'one power' in problems(**_heat(self_heating_power_W=[0.0, 1.0]))
    assert 'bias_function' in problems(**_heat(bias_function='sine'))
    assert 'steady-state' in problems(**_heat(steady_state=True))
    # a single run (not a stage of a problem) refuses the fields
    conditions = _quiet(_ab, trap=False, enhance=False)[0]
    conditions.self_heating_flag = 'On'
    report = _quiet(check_conditions, conditions, solver='D3RP1D_TD')
    assert any('stage of a problem' in text for text in report.errors)


def test_heat_balance_is_exact():
    stage = _stage(**_heat(self_heating_power_W=[0.0, 0.02, 0.02, 0.0], self_heating_power_times_s=[0.0, 0.0, 5e-7, 5e-7]))
    heat = SelfHeating(stage, (np.zeros(1), np.array([300.0])))
    assert heat.T == 300.0 and heat.R * heat.C == pytest.approx(1e-7, rel=1e-14)
    # the pieces are cut at the power step, the output times and the bias times
    assert 5e-7 in heat.cuts and 1e-7 in heat.cuts and 1e-9 in heat.cuts and heat.cuts[-1] == 1e-6
    T_end, other, sink = heat.advance(3e-8, 0.005)
    assert other == pytest.approx(0.02, rel=1e-14) and sink == 300.0
    assert T_end == pytest.approx(300.0 + 25.0 * (1.0 - math.exp(-0.3)), rel=1e-14)
    # about dT_max at the present rate, no further than the next cut
    heat.electrical_power = 0.0
    assert heat.next_length() == pytest.approx(1e-9, rel=1e-12)
    heat.t, heat.last_length = 1e-9, 1e-9
    assert heat.next_length() == pytest.approx(4e-9, rel=1e-12)
    heat.last_length = 1.0
    assert heat.next_length() == pytest.approx(1.0 / 2e8, rel=1e-12)


@pytest.fixture(scope='module')
def ab_problem():
    conditions, defects, rxns, model = _ab(trap=False, enhance=False)
    conditions.bias_series_resistance_ohm = 0.0
    conditions.device_area_cm2 = 1.0
    return conditions, defects, rxns, float(conditions.T_anneal)


def _run(ab_problem, monkeypatch, stages, **options):
    conditions, defects, rxns, T0 = ab_problem
    monkeypatch.setattr(problem_module, 'check_files', lambda problem, folder: new_report())
    monkeypatch.setattr(problem_module, 'problem_conditions', lambda problem, folder: (Struct(conditions), defects, rxns))
    return _quiet(run_problem, Struct(solver='D3RP1D_TD', stages=stages), '.', accept_warnings=True, **options)


def _steps_within_limit(history, dT_max=1.0):
    return np.all(np.abs(np.diff(history.T_K)) <= 1.5 * dT_max)


def test_other_power_heats_and_the_next_stage_cools(ab_problem, monkeypatch, tmp_path):
    """At zero bias the device makes no heat: 0.01 W of other power for 10
    R C, then none for 10 R C, follow the heat balance exactly, and the
    second stage starts at the wafer temperature the first ended at."""
    T0 = ab_problem[3]
    stages = [_stage(name='beam', **_heat(self_heating_power_W=0.01)), _stage(name='after', **_heat())]
    prefix = str(tmp_path / 'heat')
    results, run_conditions, _, _ = _run(ab_problem, monkeypatch, stages, save_prefix=prefix)
    history = self_heating_history(results)
    rise = 10.0 * (1.0 - math.exp(-10.0))
    first = [r for r in results if r.stage_name.startswith('beam')]
    assert first[-1].self_heating.T_end_K - T0 == pytest.approx(rise, rel=1e-9)
    assert history.T_K[-1] - T0 == pytest.approx(rise * math.exp(-10.0), rel=1e-6)
    assert np.all(history.electrical_power_W == 0.0)
    assert len(results) == MATLAB_BEAM_PIECES
    assert _steps_within_limit(history)
    # each piece ran at its own temperature; the conditions of the problem are not changed
    assert [c.T_anneal for c in run_conditions] == pytest.approx(list(history.T_run_K), rel=1e-14)
    assert ab_problem[0].T_anneal == T0 and 'self_heating_flag' not in ab_problem[0]
    # history times run on from piece to piece over both stages
    assert history.t_s[0] == 0.0 and history.t_s[-1] == pytest.approx(2e-6, rel=1e-12)
    assert np.all(np.diff(history.t_s) > 0)
    # resume loads every piece and gives the same history
    resumed = _run(ab_problem, monkeypatch, stages, save_prefix=prefix, resume=True)[0]
    assert np.array_equal(self_heating_history(resumed).T_K, history.T_K)


def test_the_wafer_follows_the_sink_table(ab_problem, monkeypatch):
    """A sink that rises 10 K over 10 R C: the wafer lags it by the rate
    times R C."""
    T0 = ab_problem[3]
    stage = _stage(**_heat(T_anneal_times_s=[0.0, 1e-6], T_anneal=[T0, T0 + 10.0]))
    results = _run(ab_problem, monkeypatch, [stage])[0]
    history = self_heating_history(results)
    lag = 1e7 * 1e-7 * (1.0 - math.exp(-10.0))
    assert history.T_K[-1] == pytest.approx(T0 + 10.0 - lag, abs=1e-6)
    assert np.all(np.diff(history.T_K) > 0) and _steps_within_limit(history)


def test_forward_bias_heats_to_the_electrothermal_steady_state(ab_problem, monkeypatch):
    """-0.5 V (forward) through 1 cm2 with R_th 100 K/W: the current grows as
    the wafer warms, and after 10 R C the wafer sits at T_sink + R_th A J V."""
    T0 = ab_problem[3]
    stage = _stage(V=-0.5, end=1e-2, **_heat(self_heating_thermal_resistance_K_W=100.0,
                                              self_heating_heat_capacity_J_K=1e-6))
    results = _run(ab_problem, monkeypatch, [stage])[0]
    history = self_heating_history(results)
    current = results[-1].currents
    P_end = -np.ravel(current.J_total)[-1] * 0.5
    assert history.T_K[-1] - T0 == pytest.approx(100.0 * P_end, rel=1e-3)
    assert history.T_K[-1] - T0 > 0.5
    # warmer, more current
    assert history.electrical_power_W[-1] > 1.03 * history.electrical_power_W[4]
    assert _steps_within_limit(history)
    # MATLAB = Python
    assert len(results) == MATLAB_FORWARD[0]
    assert history.T_K[-1] - T0 == pytest.approx(MATLAB_FORWARD[1], rel=1e-8)
    assert np.ravel(current.J_total)[-1] == pytest.approx(MATLAB_FORWARD[2], rel=1e-8)
