"""Generation of defects during a stage (conditions.defect_generation;
pykroger.d3rp.defect_generation, MATLAB D3RP_defect_generation_*.m): off by
default, exact control-volume integrals that do not depend on the mesh, the
time table, the problem checks, and a short run of the AB wafer in which the
content grows by what the source made and every check passes."""

import numpy as np
import pytest

from pykroger.d3rp.defect_generation import (defect_generation_setup, defect_generation_source,
                                             has_defect_generation, largest_factor_change, profile_cell_integrals)
from pykroger.d3rp.problem_check import check_conditions
from pykroger.d3rp.solution_check import _volumes

from test_d3rp_trap_tunneling import _ab, _biased, _quiet

# MATLAB (Octave 8.4) examples/E31_defect_generation.m: X_B (both charge
# states) made in the interior nodes, the X_B^{-1} summed over the nodes
# within 50 nm, and the end J_total (A/cm2) of the reverse run below
MATLAB_RUN = (1.999800000000e+10, 3.569957997202e+17, -2.717326274245e+01)

# 1e21 cm^-3 s^-1 of X_B^0 in the first um for the first 0.2 us
SOURCE = {'species': ['X_{B}^{0}'], 'rate_cm3_s': 1e21, 'x_from_um': 0.0, 'x_to_um': 1.0,
          'times_s': [0.0, 2e-7, 2e-7, 1e-6], 'factors': [1.0, 1.0, 0.0, 0.0], 'name': 'X_B pairs'}


def _setup(entry=None):
    conditions, defects, rxns, model = _ab(trap=False, enhance=False)
    if entry is not None:
        conditions.defect_generation = entry
    return conditions, defects, rxns, model


def test_off_by_default():
    conditions, defects, rxns, model = _setup()
    assert not has_defect_generation(conditions)
    assert defect_generation_setup(model, conditions) is None
    conditions.defect_generation = []
    assert defect_generation_setup(model, conditions) is None


def test_cell_integrals_are_exact():
    """The control-volume integrals of a piecewise-linear profile add up to
    its integral and match a fine quadrature cell by cell."""
    rng = np.random.default_rng(7)
    x = np.sort(np.concatenate([[0.0, 1e-3], rng.uniform(0, 1e-3, 40)]))
    x_table = np.array([1e-5, 1e-4, 3e-4, 6e-4])
    values = np.array([0.0, 2.0, 1.0, 0.0])
    cells = profile_cell_integrals(x_table, values, x)
    assert cells.sum() == pytest.approx(np.trapezoid(values, x_table), rel=1e-13)
    edges = np.concatenate([[x[0]], 0.5 * (x[1:] + x[:-1]), [x[-1]]])
    for j in range(x.size):
        fine = np.linspace(edges[j], edges[j + 1], 20001)
        profile = np.interp(fine, x_table, values, left=0.0, right=0.0)
        assert cells[j] == pytest.approx(np.trapezoid(profile, fine), rel=1e-6, abs=1e-14)


def test_totals_do_not_depend_on_the_mesh():
    conditions, defects, rxns, model = _setup(
        [dict(SOURCE, times_s=[0.0], factors=[1.0]),
         {'species': ['M_{i}^{+1}', 'e^{-}'], 'rate_cm3_s': [3e20, 3e20],
          'profile_x_um': [0.0, 0.5, 2.0], 'profile_values': [1.0, 1.0, 0.0]}])
    setup = defect_generation_setup(model, conditions)
    names = list(model.names)
    for nodes in (np.linspace(0, 1e-3, 11), np.concatenate([[0, 1e-6, 3e-6], np.geomspace(1e-5, 1e-3, 30)])):
        total = defect_generation_source(setup, nodes, 1e-7).sum(axis=1)
        assert total[names.index('X_{B}^{0}')] == pytest.approx(1e21 * 1e-4, rel=1e-13)
        expected = 3e20 * (0.5e-4 + 0.5 * 1.5e-4)
        assert total[names.index('M_{i}^{+1}')] == pytest.approx(expected, rel=1e-13)
        assert total[names.index('e^{-}')] == pytest.approx(expected, rel=1e-13)


def test_time_table():
    conditions, defects, rxns, model = _setup(SOURCE)
    setup = defect_generation_setup(model, conditions)
    x = np.linspace(0, 1e-3, 21)
    k = list(model.names).index('X_{B}^{0}')
    assert defect_generation_source(setup, x, 1e-7)[k].sum() == pytest.approx(1e17, rel=1e-13)
    # left-continuous at the step: the step that ends at 0.2 us still makes defects
    assert defect_generation_source(setup, x, 2e-7)[k].sum() == pytest.approx(1e17, rel=1e-13)
    assert defect_generation_source(setup, x, 3e-7)[k].sum() == 0
    assert list(setup.jump_times) == [2e-7]
    assert largest_factor_change(setup, 0.0, 1e-7) == 0
    assert largest_factor_change(setup, 2e-7, 3e-7) == 0


def test_problem_checks():
    conditions, defects, rxns, model = _setup(SOURCE)
    report = _quiet(check_conditions, conditions, defects=defects, rxns=rxns, solver="D3RP1D_TD")
    assert not [text for text in report.errors + report.warnings if 'defect_generation' in text]
    conditions.defect_generation = {'species': ['M_{i}^{+1}'], 'rate_cm3_s': 1e20}
    report = _quiet(check_conditions, conditions, defects=defects, rxns=rxns, solver="D3RP1D_TD")
    assert any('defect_generation[0]' in text and 'net charge' in text for text in report.warnings)
    conditions.defect_generation = {'species': ['M_{i}^{+1}', 'e^{-}'], 'rate_cm3_s': 1e20}
    report = _quiet(check_conditions, conditions, defects=defects, rxns=rxns, solver="D3RP1D_TD")
    assert not [text for text in report.warnings if 'net charge' in text]
    conditions.defect_generation = {'species': ['no such defect'], 'rate_cm3_s': 1e20}
    report = _quiet(check_conditions, conditions, defects=defects, rxns=rxns, solver="D3RP1D_TD")
    assert any('not a species' in text for text in report.errors)
    conditions.defect_generation = {'species': ['X_{B}^{0}'], 'rate_cm3_s': -1.0}
    report = _quiet(check_conditions, conditions, defects=defects, rxns=rxns, solver="D3RP1D_TD")
    assert any('rate_cm3_s' in text for text in report.errors)
    conditions.defect_generation = {'species': ['X_{B}^{0}'], 'rate_cm3_s': 1.0, 'profile_x_um': [1.0, 0.5],
                                    'profile_values': [1.0, 1.0]}
    report = _quiet(check_conditions, conditions, defects=defects, rxns=rxns, solver="D3RP1D_TD")
    assert any('profile_x_um' in text for text in report.errors)
    conditions.defect_generation = SOURCE
    conditions.steady_state = True
    report = _quiet(check_conditions, conditions, defects=defects, rxns=rxns, solver="D3RP1D_TD")
    assert any('steady-state' in text for text in report.errors)


@pytest.fixture(scope='module')
def run():
    from pykroger.d3rp.time_dependent import D3RP1D_TD
    conditions, defects, rxns, model = _setup(SOURCE)
    return _quiet(D3RP1D_TD, _biased(conditions, -2.0), defects, rxns, accept_warnings=True)


def test_run_makes_what_the_source_says(run):
    names = list(run.names)
    k = [names.index('X_{B}^{0}'), names.index('X_{B}^{-1}')]
    x = np.asarray(run.prof[0].x_um, dtype=float) * 1e-4
    volume = _volumes(x)[1]
    start = np.asarray(run.prof[0].C)[:, k].sum(axis=1)
    end = np.asarray(run.prof[-1].C)[:, k].sum(axis=1)
    made_inside = (end - start)[1:-1] @ volume[1:-1]
    generated = np.asarray(run.currents.generated)[-1]
    # the first node's half cell (0.1 nm of the 1 um) is outside the interior
    assert generated[k[0]] == pytest.approx(1e21 * 2e-7 * (1e-4 - 0.5 * (x[1] - x[0])), rel=1e-12)
    assert generated[k[1]] == 0
    assert made_inside == pytest.approx(generated[k[0]], rel=1e-8)
    assert (end - start) @ volume == pytest.approx(1e21 * 2e-7 * 1e-4, rel=1e-8)
    status = {row.name: row.status for row in run.checks}
    for name in ('Poisson residual', 'charge balance', 'element conservation', 'charge conservation',
                 'current continuity'):
        assert status[name] == 'pass', name


def test_run_matches_matlab(run):
    names = list(run.names)
    k = [names.index('X_{B}^{0}'), names.index('X_{B}^{-1}')]
    near = np.asarray(run.prof[-1].x_um) < 0.05
    generated = np.asarray(run.currents.generated)[-1][k[0]]
    assert generated == pytest.approx(MATLAB_RUN[0], rel=1e-12)
    assert np.sum(np.asarray(run.prof[-1].C)[near, k[1]]) == pytest.approx(MATLAB_RUN[1], rel=1e-9)
    # the mean over the faces carries the round-off of the large one-way currents
    assert float(np.ravel(run.currents.J_total)[-1]) == pytest.approx(MATLAB_RUN[2], rel=1e-7)
