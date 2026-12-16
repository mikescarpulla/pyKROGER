"""Temperature that changes during a stage of a problem
(T_anneal_times_s, T_anneal, T_anneal_dT_max_K, or the old temperature_ names;
pykroger.d3rp.temperature_ramp, MATLAB D3RP_temperature_ramp_*.m): the
pieces and their temperatures, the drive tables cut to each piece, the
checks, and a run of the AB wafer whose pieces equal runs chained by hand."""

import numpy as np
import pytest

import pykroger.d3rp.problem as problem_module
from pykroger.d3rp.problem import run_problem
from pykroger.d3rp.problem_check import check_stages, new_report
from pykroger.d3rp.protocols import PiecewiseProtocol
from pykroger.d3rp.temperature_ramp import (_window_table, has_temperature_ramp, temperature_pieces,
                                            temperature_problems, window_stage)
from pykroger.d3rp.time_dependent import D3RP1D_TD
from pykroger.struct import Struct

from test_d3rp_trap_tunneling import _ab, _quiet


# KROGER examples/E32_temperature_ramp.m, second piece: M_i^0 summed over the
# nodes within 50 nm (cm^-3), end J_total (A/cm2), E_ref (eV)
MATLAB_RUN = (1.004805229505e+06, -2.519245603102e+01, 0.244232509099)


def _stage(**fields):
    stage = Struct(name='ramp', output_times_s=[1e-7, 1e-6], bias_times_s=[0.0, 1e-9, 1e-6],
                   bias_voltages_V=[0.0, -2.0, -2.0])
    stage.update(fields)
    return stage


def test_off_by_default():
    assert not has_temperature_ramp(_stage())
    assert temperature_problems(_stage()) == []


def test_pieces_follow_the_table():
    stage = _stage(temperature_times_s=[0.0, 1e-6], temperature_K=[310.0, 300.0], temperature_dT_max_K=2.5)
    pieces = temperature_pieces(stage)
    assert len(pieces) == 4
    assert [p.T_K for p in pieces] == pytest.approx([308.75, 306.25, 303.75, 301.25], rel=1e-14)
    assert pieces[0].t_from == 0 and pieces[-1].t_to == pytest.approx(1e-6, rel=1e-14)
    # a step of the table cuts the pieces there, and a held end needs one piece
    stage = _stage(temperature_times_s=[0.0, 4e-7, 4e-7], temperature_K=[300.0, 300.0, 350.0])
    pieces = temperature_pieces(stage)
    assert [(p.t_from, p.t_to, p.T_K) for p in pieces] == [(0.0, 4e-7, 300.0), (4e-7, 1e-6, 350.0)]


def test_tables_are_cut_exactly():
    times = np.array([0.0, 1e-9, 5e-7, 5e-7, 1e-6])
    values = np.array([0.0, -2.0, -2.0, -1.0, -3.0])
    table = PiecewiseProtocol(Struct(), times=times, values=values)
    for t_from, t_to in ((0.0, 2e-7), (2e-7, 5e-7), (5e-7, 8e-7), (3e-7, 1e-6)):
        cut_times, cut_values = _window_table(times, values, t_from, t_to)
        cut = PiecewiseProtocol(Struct(), times=cut_times, values=cut_values)
        for t in np.linspace(0, t_to - t_from, 37):
            assert cut.value(t) == pytest.approx(table.value(t_from + t) if t > 0 else table.value_after(t_from),
                                                 rel=1e-12, abs=1e-15)


def test_window_stage():
    stage = _stage(temperature_times_s=[0.0, 1e-6], temperature_K=[310.0, 300.0], temperature_dT_max_K=5.0,
                   add_at_start=Struct(species=['e^{-}'], concentrations_cm3=[1.0], x_from_um=0, x_to_um=1),
                   defect_generation=Struct(species=['X_{B}^{0}'], rate_cm3_s=1.0, times_s=[0, 3e-7, 3e-7],
                                            factors=[1, 1, 0]))
    pieces = temperature_pieces(stage)
    first = window_stage(stage, pieces[0], True, 'a')
    second = window_stage(stage, pieces[1], False, 'b')
    assert 'temperature_K' not in first and 'add_at_start' in first and 'add_at_start' not in second
    assert list(first.output_times_s) == pytest.approx([1e-7, 5e-7])
    assert list(second.output_times_s) == pytest.approx([5e-7])
    assert list(first.defect_generation.factors) == [1, 1, 0, 0]
    assert list(second.defect_generation.factors) == [0, 0]
    assert list(second.bias_voltages_V) == [-2.0, -2.0]


def test_checks():
    assert temperature_problems(_stage(temperature_times_s=[0, 1], temperature_K=[300.0])) != []
    assert any('bias_function' in text for text in
               temperature_problems(_stage(temperature_times_s=[0], temperature_K=[300.0], bias_function='sine')))
    assert any('steady-state' in text for text in
               temperature_problems(_stage(temperature_times_s=[0], temperature_K=[300.0], steady_state=True)))
    assert any('temperature_dT_max_K' in text for text in
               temperature_problems(_stage(temperature_times_s=[0], temperature_K=[300.0], temperature_dT_max_K=0)))


@pytest.fixture(scope='module')
def ab_problem():
    conditions, defects, rxns, model = _ab(trap=False, enhance=False)
    conditions.bias_series_resistance_ohm = 0.0
    conditions.device_area_cm2 = 1.0
    T0 = float(conditions.T_anneal)
    stages = [_stage(name='ramp', temperature_times_s=[0.0, 1e-6], temperature_K=[T0, T0 + 10.0],
                     temperature_dT_max_K=5.0)]
    return conditions, defects, rxns, Struct(solver='D3RP1D_TD', stages=stages), T0


def _run(ab_problem, monkeypatch, stages=None):
    conditions, defects, rxns, problem, T0 = ab_problem
    if stages is not None:
        problem = Struct(problem, stages=stages)
    monkeypatch.setattr(problem_module, 'check_files', lambda problem, folder: new_report())
    monkeypatch.setattr(problem_module, 'problem_conditions', lambda problem, folder: (Struct(conditions), defects, rxns))
    return _quiet(run_problem, problem, '.', accept_warnings=True)


def test_run_in_pieces_equals_runs_chained_by_hand(ab_problem, monkeypatch):
    conditions, defects, rxns, problem, T0 = ab_problem
    results, run_conditions, _, _ = _run(ab_problem, monkeypatch)
    assert len(results) == 2
    assert [c.T_anneal for c in run_conditions] == pytest.approx([T0 + 2.5, T0 + 7.5], rel=1e-14)
    assert results[1].stage_start_s == pytest.approx(5e-7, rel=1e-14)
    assert results[0].stage_name.startswith('ramp (T ')
    # by hand: the first half at T0 + 2.5 K, the second at T0 + 7.5 K from its end
    first = Struct(conditions, T_anneal=T0 + 2.5, bias_times_s=[0.0, 1e-9, 5e-7], bias_voltages_V=[0.0, -2.0, -2.0],
                   t_out=[1e-7, 5e-7])
    by_hand = _quiet(D3RP1D_TD, first, defects, rxns, accept_warnings=True)
    second = Struct(conditions, T_anneal=T0 + 7.5, bias_times_s=[0.0, 5e-7], bias_voltages_V=[-2.0, -2.0],
                    t_out=[5e-7])
    by_hand_2 = _quiet(D3RP1D_TD, second, defects, rxns, start=by_hand, accept_warnings=True,
                       keep_start_reference=False)
    for result, expected in ((results[0], by_hand), (results[1], by_hand_2)):
        assert np.array_equal(np.asarray(result.prof[-1].C), np.asarray(expected.prof[-1].C))
        assert np.array_equal(np.ravel(result.currents.J_total), np.ravel(expected.currents.J_total))
    # the second piece's ohmic face takes the bulk Fermi level of its own temperature
    fresh = _quiet(D3RP1D_TD, second, defects, rxns, accept_warnings=True)
    assert results[1].E_ref == fresh.E_ref and results[1].E_ref != results[0].E_ref
    # the same run in KROGER (examples/E32_temperature_ramp.m)
    names = list(results[1].names)
    near = np.asarray(results[1].prof[-1].x_um) < 0.05
    m_near = float(np.sum(np.asarray(results[1].prof[-1].C)[near, names.index('M_{i}^{0}')]))
    assert m_near == pytest.approx(MATLAB_RUN[0], rel=1e-9)
    assert float(np.ravel(results[1].currents.J_total)[-1]) == pytest.approx(MATLAB_RUN[1], rel=1e-7)
    assert float(results[1].E_ref) == pytest.approx(MATLAB_RUN[2], rel=1e-12)
    for result in results:
        status = {row.name: row.status for row in result.checks}
        for name in ('Poisson residual', 'element conservation', 'charge conservation', 'current continuity'):
            assert status[name] == 'pass', name


def test_a_constant_table_is_one_plain_run(ab_problem, monkeypatch):
    conditions, defects, rxns, problem, T0 = ab_problem
    plain = _run(ab_problem, monkeypatch, [_stage(name='plain')])[0][0]
    held = _run(ab_problem, monkeypatch, [_stage(name='held', temperature_times_s=[0.0], temperature_K=[T0])])[0]
    assert len(held) == 1
    assert np.array_equal(np.asarray(held[0].prof[-1].C), np.asarray(plain.prof[-1].C))


def test_a_step_between_stages_warns(ab_problem):
    conditions, defects, rxns, problem, T0 = ab_problem
    stages = [_stage(name='ramp', temperature_times_s=[0.0, 1e-6], temperature_K=[T0, T0 + 10.0]), _stage(name='after')]
    report = _quiet(check_stages, Struct(problem, stages=stages), conditions, defects, rxns)
    assert any('stage 2' in text and 'a step of the temperature' in text for text in report.warnings)
    report = _quiet(check_stages, problem, conditions, defects, rxns)
    assert not any('step of the temperature' in text for text in report.warnings)


def test_T_anneal_names_match_the_old_names():
    # T_anneal, T_anneal_times_s and T_anneal_dT_max_K (shared with the 0D kinetics)
    new = _stage(T_anneal_times_s=[0.0, 1e-6], T_anneal=[310.0, 300.0], T_anneal_dT_max_K=2.5)
    old = _stage(temperature_times_s=[0.0, 1e-6], temperature_K=[310.0, 300.0], temperature_dT_max_K=2.5)
    with pytest.warns(FutureWarning, match='T_anneal_times_s'):
        old_pieces = temperature_pieces(old)
    assert has_temperature_ramp(new) and temperature_problems(new) == []
    assert temperature_pieces(new) == old_pieces
    window = window_stage(new, temperature_pieces(new)[1], False, 'second')
    assert not any(field in window for field in ('T_anneal', 'T_anneal_times_s', 'T_anneal_dT_max_K'))
    # one T_anneal with no times: the stage runs at that temperature
    pieces = temperature_pieces(_stage(T_anneal=320.0))
    assert [(p.t_from, p.t_to, p.T_K) for p in pieces] == [(0.0, 1e-6, 320.0)]
    # both names, or times without temperatures: errors
    assert any('once' in text for text in temperature_problems(_stage(T_anneal=300.0, temperature_K=[300.0],
                                                                       temperature_times_s=[0.0])))
    assert any('T_anneal_times_s, T_anneal' in text for text in temperature_problems(_stage(T_anneal_times_s=[0, 1])))


def test_a_stage_T_anneal_equals_the_old_table(ab_problem, monkeypatch):
    conditions, defects, rxns, problem, T0 = ab_problem
    old = _run(ab_problem, monkeypatch, [_stage(name='held', temperature_times_s=[0.0], temperature_K=[T0 + 5.0])])[0]
    new = _run(ab_problem, monkeypatch, [_stage(name='held', T_anneal=T0 + 5.0)])[0]
    assert len(new) == 1
    assert np.array_equal(np.asarray(new[0].prof[-1].C), np.asarray(old[0].prof[-1].C))


def test_a_run_takes_one_T_anneal(ab_problem):
    from pykroger.d3rp.problem_check import check_conditions
    conditions, defects, rxns, problem, T0 = ab_problem
    report = _quiet(check_conditions, Struct(conditions, T_anneal=[T0, T0 + 1.0]), defects, rxns, 'D3RP1D_TD')
    assert any('T_anneal_times_s' in text for text in report.errors)
