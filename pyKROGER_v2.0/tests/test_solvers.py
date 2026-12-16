"""The eight solver names (pykroger.solvers; MATLAB KROGER.solve,
solver_choice.m, solver_problems.m): the choice from the conditions, the
checks of a given name, a run by name equal to the engine called directly,
and the solver name of a problem file."""

import contextlib
import copy
import io
import os

import numpy as np
import pytest

from pykroger import SOLVER_NAMES, solve, solver_choice, solver_problems
from pykroger.d3rp import hypothetical_ab
from pykroger.d3rp.problem import load_problem, problem_conditions, run_problem
from pykroger.d3rp.problem_check import check_stages
from pykroger.d3rp.time_dependent import D3RP1D_TD
from pykroger.struct import Struct

HERE = os.path.dirname(os.path.abspath(__file__))
AG_TID = os.path.join(HERE, '..', 'problems', 'ag_tid_sim')


def _quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def _device(voltages):
    conditions = Struct(T_anneal=300.0, t_out=[1e-9, 1e-8], bias_times_s=[0.0, 1e-9][:len(voltages)],
                        bias_voltages_V=voltages, bias_series_resistance_ohm=0.0)
    return conditions


@pytest.mark.parametrize('conditions, name, engine', [
    (Struct(T_equilibrium=[1000.0]), '0D.EQ', 'EQ'),
    (Struct(qfl_T=300.0, T_anneal=300.0, t_out=[1.0]), '0D.SS', 'qfl_steady_state'),
    (Struct(DK_time=[0.0, 1e4], DK_T=300.0), '0D.TR', 'DK'),
    (Struct(DK_time=[0.0, 1e4], DK_T=[600.0, 300.0]), '0D.TD', 'DK'),
    (Struct(DK_time=[0.0, 1e4], DK_T=300.0, DK_generation=[Struct(name='pairs', time=[0, 100], rate=[1, 1])]), '0D.TD', 'DK'),
    (Struct(SQ_time=[0.0, 100.0], SQ_T=[1000.0, 300.0]), '0D.TD', 'SQ'),
    (Struct(T_anneal=1273.0, t_out=[1.0, 10.0]), '1D.TR', 'D3RP1D'),
    (_device([-2.0]), '1D.TR', 'D3RP1D_TD'),
    (_device([-2.0, -2.0]), '1D.TR', 'D3RP1D_TD'),
    (_device([0.0, -2.0]), '1D.TD', 'D3RP1D_TD'),
    (Struct(_device([-2.0]), steady_state=True), '1D.SS', 'D3RP1D_TD'),
    (Struct(T_anneal=300.0, t_out=[1.0], bias_function='sine', bias_series_resistance_ohm=0.0), '1D.TD', 'D3RP1D_TD'),
    # defect generation (d3rp.defect_generation): a factors table that changes is a changing drive
    (Struct(T_anneal=300.0, t_out=[1.0], defect_generation=dict(species=['A', 'B'], rate_cm3_s=1e12, times_s=[0, 10],
                                                                 factors=[1, 1])), '1D.TR', 'D3RP1D'),
    (Struct(T_anneal=300.0, t_out=[1.0], defect_generation=dict(species=['A', 'B'], rate_cm3_s=1e12, times_s=[0, 10],
                                                                 factors=[1, 0])), '1D.TD', 'D3RP1D'),
    (Struct(_device([-2.0]), defect_generation=[dict(species=['A'], rate_cm3_s=1e12, times_s=[0, 10], factors=[1, 0])]),
     '1D.TD', 'D3RP1D_TD'),
])
def test_choice_from_the_conditions(conditions, name, engine):
    choice = solver_choice(conditions)
    assert (choice.name, choice.engine) == (name, engine)
    assert choice.name in SOLVER_NAMES
    assert solver_problems(choice.name, conditions) == []


def test_given_names_are_checked():
    device = _device([0.0, -2.0])
    assert 'not one of' in solver_problems('1D.XX', device)[0].message
    problem = solver_problems('1D.EQ', device)[0]
    assert problem.level == 'error' and 'not built yet' in problem.message
    # 1D.SS: the steady state of the drive at t = 0 (a warning when the drive then changes)
    assert solver_problems('1D.SS', _device([-2.0])) == []
    problem = solver_problems('1D.SS', device)[0]
    assert problem.level == 'warning' and 'bias_voltages_V changes' in problem.message
    problem = solver_problems('1D.TD', Struct(_device([-2.0]), steady_state=True))[0]
    assert problem.level == 'error' and "which is '1D.SS'" in problem.message
    problem = solver_problems('0D.TD', device)[0]
    assert problem.level == 'error' and "which is '1D.TD'" in problem.message
    problem = solver_problems('1D.TR', device)[0]
    assert problem.level == 'warning' and 'bias_voltages_V changes' in problem.message
    # TD covers a constant drive
    assert solver_problems('1D.TD', _device([-2.0])) == []
    problem = solver_problems('0D.SS', Struct(T_equilibrium=[1000.0]))[0]
    assert problem.level == 'error' and "which is '0D.EQ'" in problem.message
    with pytest.raises(ValueError, match='not built yet'):
        _quiet(solve, '1D.EQ', device, None)


def test_run_by_name_equals_the_engine():
    conditions, defects, rxns = _quiet(hypothetical_ab.setup)
    conditions.bias_times_s = [0.0, 1e-9]
    conditions.bias_voltages_V = [0.0, -0.5]
    conditions.t_out = [1e-9, 1e-8]
    conditions.bias_series_resistance_ohm = 0.0
    conditions.device_area_cm2 = 1.0
    direct = _quiet(D3RP1D_TD, copy.deepcopy(conditions), defects, rxns, accept_warnings=True)
    by_name = _quiet(solve, 'auto', copy.deepcopy(conditions), defects, rxns, accept_warnings=True)
    assert np.array_equal(by_name.currents.J_total, direct.currents.J_total)
    assert np.array_equal(by_name.currents.t, direct.currents.t)
    for k in range(len(direct.prof)):
        assert np.array_equal(by_name.prof[k].C, direct.prof[k].C)
        assert np.array_equal(by_name.prof[k].psi, direct.prof[k].psi)


def _ag_tid(solver):
    problem, folder = load_problem(os.path.join(AG_TID, 'Ag_TID_sim_v7_problem.json'))
    problem = copy.deepcopy(problem)
    problem.solver = solver
    conditions, defects, rxns = problem_conditions(problem, folder)
    return problem, folder, _quiet(check_stages, problem, conditions, defects, rxns)


def test_problem_file_solver_names():
    # stage 1 ramps the bias, stage 2 holds it: 1D.TD fits both, 1D.TR warns for stage 1
    for solver in ('D3RP1D_TD', '1D.TD'):
        assert not any('solver' in message for message in _ag_tid(solver)[2].warnings)
    warnings = [message for message in _ag_tid('1D.TR')[2].warnings if 'solver' in message]
    assert len(warnings) == 1 and warnings[0].startswith('stage 1') and 'bias_voltages_V changes' in warnings[0]
    problem, folder, _ = _ag_tid('0D.TD')
    with pytest.raises(ValueError, match='problem.solver must be'):
        run_problem(problem, folder, accept_warnings=True)
