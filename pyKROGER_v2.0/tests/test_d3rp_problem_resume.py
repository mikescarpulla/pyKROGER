"""run_problem(..., resume=True) (MATLAB D3RP_problem_run.m run_options.resume,
examples/E35_problem_resume.m): the stages whose saved files are already
there are loaded instead of run, and the run goes on from the last one
loaded with the same result as a run from the start."""
import os

import numpy as np
import pytest

from pykroger.d3rp import problem as problem_module
from pykroger.d3rp.problem import run_problem
from pykroger.d3rp.problem_check import new_report
from pykroger.struct import Struct

from test_d3rp_trap_tunneling import _ab, _quiet


def _stage(name, times, voltages):
    return Struct(name=name, output_times_s=times, bias_times_s=[0.0, 1e-9, max(times)], bias_voltages_V=voltages)


# KROGER examples/E35_problem_resume.m, stage 3 end J_total (A/cm2)
MATLAB_STAGE3_J = 1.484124138046e-02

STAGES = [_stage('bias', [1e-7], [0.0, -2.0, -2.0]), _stage('hold', [1e-7, 2e-7], [-2.0, -1.0, -1.0]),
          _stage('back', [1e-7], [-1.0, 0.0, 0.0])]


@pytest.fixture()
def patched(monkeypatch):
    conditions, defects, rxns, _ = _ab(trap=False, enhance=False)
    conditions.bias_series_resistance_ohm = 0.0
    conditions.device_area_cm2 = 1.0
    monkeypatch.setattr(problem_module, 'check_files', lambda problem, folder: new_report())
    monkeypatch.setattr(problem_module, 'problem_conditions', lambda problem, folder: (Struct(conditions), defects, rxns))
    calls = []
    original = problem_module.D3RP1D_TD

    def counted(*args, **kwargs):
        calls.append(args[0].get('bias_voltages_V'))
        return original(*args, **kwargs)
    monkeypatch.setattr(problem_module, 'D3RP1D_TD', counted)
    return calls


def _same(a, b):
    assert np.array_equal(np.asarray(a.prof[-1].C), np.asarray(b.prof[-1].C))
    assert np.array_equal(np.ravel(a.currents.J_total), np.ravel(b.currents.J_total))


def test_resume(patched, tmp_path):
    problem = Struct(solver='D3RP1D_TD', stages=STAGES)
    prefix = str(tmp_path / 'ab')
    full = _quiet(run_problem, problem, '.', prefix, True)[0]
    assert len(patched) == 3
    # the same run in KROGER (examples/E35_problem_resume.m): end J_total of
    # stage 3, a small current after the bias steps (the stages carry tens of
    # A/cm2), the same to 2e-7 A/cm2, the time error of the step control
    assert float(np.ravel(full[2].currents.J_total)[-1]) == pytest.approx(MATLAB_STAGE3_J, abs=1e-6)
    # every stage saved: nothing is run again
    patched.clear()
    again = _quiet(run_problem, problem, '.', prefix, True, resume=True)[0]
    assert patched == []
    for a, b in zip(full, again):
        _same(a, b)
    # the last two files gone (a run stopped after stage 1): stages 2 and 3 run from the saved stage 1
    os.remove(f'{prefix}_stage2.json')
    os.remove(f'{prefix}_stage3.json')
    patched.clear()
    resumed = _quiet(run_problem, problem, '.', prefix, True, resume=True)[0]
    assert len(patched) == 2
    for a, b in zip(full, resumed):
        _same(a, b)
    # a file of another stage is not used
    changed = Struct(problem, stages=[STAGES[0], _stage('other', [1e-7, 2e-7], [-2.0, -1.0, -1.0]), STAGES[2]])
    patched.clear()
    _quiet(run_problem, changed, '.', prefix, True, resume=True)
    assert len(patched) == 2
    # a file run with other conditions (here another stage drive) is not used either
    _quiet(run_problem, problem, '.', prefix, True)
    other = Struct(problem, stages=[STAGES[0], _stage('hold', [1e-7, 2e-7], [-2.0, -1.5, -1.5]), STAGES[2]])
    patched.clear()
    _quiet(run_problem, other, '.', prefix, True, resume=True)
    assert len(patched) == 2


def test_resume_needs_a_prefix():
    with pytest.raises(ValueError, match='resume needs save_prefix'):
        run_problem(Struct(solver='D3RP1D_TD', stages=STAGES), '.', None, True, resume=True)
