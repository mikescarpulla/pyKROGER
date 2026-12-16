"""Changes to the start of a problem stage (stage.add_at_start,
pykroger.d3rp.start_changes; MATLAB D3RP_start_changes.m,
examples/E34_start_changes.m): a depth profile for the added concentrations,
species set to their average over a range, and the potential solved again
for the new charge with both faces kept.  Off by default: an add_at_start
with only species, concentrations_cm3 and the range adds as before."""
import numpy as np
import pytest

from pykroger.d3rp import problem as problem_module
from pykroger.d3rp.problem import run_problem
from pykroger.d3rp.problem_check import check_stages, new_report
from pykroger.d3rp.start_changes import _held_nodes, additions_problems, change_start, shape_at
from pykroger.d3rp.time_dependent import D3RP1D_TD
from pykroger.kinetics.species import kinetic_species
from pykroger.struct import Struct

from test_d3rp_trap_tunneling import _ab, _quiet

PAIRS = Struct(species=['e^{-}', 'h^{+}'], concentrations_cm3=[1e17, 1e17], x_from_um=0.0, x_to_um=0.5,
               profile_x_um=[0.0, 0.2, 0.5], profile_values=[1.0, 1.0, 0.0])
CHANGES = Struct(PAIRS, average_species=['e^{-}', 'h^{+}'], average_x_from_um=0.0, average_x_to_um=1.0,
                 solve_poisson=True)
# KROGER examples/E34_start_changes.m: after the second stage, e^- summed over
# the nodes within 0.5 um (cm^-3), end J_total (A/cm2), psi at 0.3 um (V).
# The changed starts agree to round-off; the stiff second stage then takes
# 270 steps here and 272 in KROGER, so the ends agree to 1e-6, inside the
# time error of rtol 0.02 (rtol 0.002 moves J_total by 1.3e-6 here)
MATLAB_RUN = (1.056125998656e+06, -2.888337614097e+01, 1.076289391502e+00)


def _stage(name, times, **fields):
    return Struct(name=name, output_times_s=times, bias_times_s=[0.0, 1e-9, max(times)],
                  bias_voltages_V=[0.0, -2.0, -2.0] if name == 'bias' else [-2.0, -2.0, -2.0], **fields)


@pytest.fixture(scope='module')
def ab():
    conditions, defects, rxns, _ = _ab(trap=False, enhance=False)
    conditions.bias_series_resistance_ohm = 0.0
    conditions.device_area_cm2 = 1.0
    first = Struct(conditions, bias_times_s=[0.0, 1e-9, 1e-7], bias_voltages_V=[0.0, -2.0, -2.0], t_out=[1e-7])
    start = _quiet(D3RP1D_TD, first, defects, rxns, accept_warnings=True)
    return conditions, defects, rxns, start


def _residual(P, conditions, defects, names):
    """Gauss's law at the interior nodes (units of kBT/q), as the checker writes it."""
    sp = kinetic_species(defects, conditions, conditions.T_anneal, True)
    charges = np.array([dict(zip(sp.names, sp.q))[name] for name in names])
    kT = conditions.kB * conditions.T_anneal
    eps_kT = conditions.eps_r * conditions.eps0 * kT
    x = np.asarray(P.x_um) * 1e-4
    hh = np.diff(x)
    volume = np.zeros(x.size)
    volume[:-1] += hh / 2
    volume[1:] += hh / 2
    phi = np.asarray(P.psi) / kT
    dphi = np.diff(phi)
    residual = np.zeros(x.size)
    residual[:-1] -= eps_kT * dphi / hh
    residual[1:] += eps_kT * dphi / hh
    residual -= conditions.q * volume * (np.asarray(P.C) @ charges)
    scale = eps_kT * (np.append(1 / hh, 0) + np.insert(1 / hh, 0, 0))
    return float(np.max(np.abs(residual[1:-1] / scale[1:-1])))


def test_plain_additions_unchanged(ab):
    conditions, defects, _, start = ab
    plain = Struct(species=['M_{i}^{0}'], concentrations_cm3=[1e15], x_from_um=0.0, x_to_um=0.5)
    changed = _quiet(change_start, start, plain, conditions, defects)
    P0, P = start.prof[-1], changed.prof[-1]
    k = list(start.names).index('M_{i}^{0}')
    x = np.asarray(P0.x_um)
    expected = np.array(P0.C, dtype=float)
    expected[(x >= -1e-9) & (x <= 0.5 + 1e-9), k] += 1e15
    assert np.array_equal(P.C, expected)
    assert np.array_equal(P.psi, P0.psi)


def test_profile_average_and_poisson(ab):
    conditions, defects, _, start = ab
    changed = _quiet(change_start, start, CHANGES, conditions, defects)
    P0, P = start.prof[-1], changed.prof[-1]
    names = list(start.names)
    x = np.asarray(P0.x_um)
    shape = shape_at(CHANGES, x)
    assert shape_at(CHANGES, np.array([0.1, 0.35, 0.6])).tolist() == pytest.approx([1.0, 0.5, 0.0], abs=1e-15)
    within = x <= 1.0 + 1e-9
    for name in ('e^{-}', 'h^{+}'):
        k = names.index(name)
        old = np.asarray(P0.C)[:, k]
        average = np.trapezoid(old[within], x[within]) / (x[within][-1] - x[within][0])
        new = np.asarray(P.C)[:, k]
        added = np.where(x <= 0.5 + 1e-9, 1e17 * shape, 0.0)
        # a carrier held at a Dirichlet contact keeps its value there
        held = _held_nodes(name, conditions, x.size)
        nodes = within & ~held
        assert np.array_equal(new[held], old[held])
        assert new[nodes] == pytest.approx(average + added[nodes], rel=1e-13)
        assert np.array_equal(new[~within], old[~within])
    assert P.psi[0] == P0.psi[0] and P.psi[-1] == P0.psi[-1]
    solved = _residual(P, conditions, defects, names)
    unsolved = _residual(Struct(P, psi=P0.psi), conditions, defects, names)
    print(f'Poisson residual (kBT/q): {solved:.3e} solved, {unsolved:.3e} with the old potential')
    assert solved < 1e-9 and unsolved > 1e-3
    assert np.allclose(np.asarray(P.EC) - np.asarray(P0.EC), -(np.asarray(P.psi) - np.asarray(P0.psi)), atol=1e-14)


def test_checks():
    known = ['e^{-}', 'h^{+}']
    assert additions_problems(CHANGES, known, 10.0) == []
    assert any('changes nothing' in t for t in additions_problems(Struct(), known, 10.0))
    assert any('unknown fields' in t for t in additions_problems(Struct(CHANGES, profile='x'), known, 10.0))
    assert any('x increasing' in t for t in additions_problems(Struct(PAIRS, profile_x_um=[0.5, 0.2]), known, 10.0))
    assert any('is not a species' in t for t in
               additions_problems(Struct(average_species=['Z'], average_x_from_um=0, average_x_to_um=1), known, 10.0))
    assert any('or is empty' in t for t in
               additions_problems(Struct(average_species=['e^{-}'], average_x_from_um=1, average_x_to_um=1), known, 10.0))
    assert any('true or false' in t for t in additions_problems(Struct(PAIRS, solve_poisson=1), known, 10.0))


def test_problem_run(ab, monkeypatch):
    conditions, defects, rxns, _ = ab
    stages = [_stage('bias', [1e-7]), _stage('after', [1e-8, 1e-7], add_at_start=CHANGES)]
    problem = Struct(solver='D3RP1D_TD', stages=stages)
    report = check_stages(problem, conditions, defects, rxns)
    assert report.errors == []
    monkeypatch.setattr(problem_module, 'check_files', lambda problem, folder: new_report())
    monkeypatch.setattr(problem_module, 'problem_conditions', lambda problem, folder: (Struct(conditions), defects, rxns))
    results = _quiet(run_problem, problem, '.', accept_warnings=True)[0]
    after = results[1]
    status = {row.name: row.status for row in after.checks}
    for name in ('Poisson residual', 'element conservation', 'charge conservation', 'current continuity'):
        assert status[name] == 'pass', name
    names = list(after.names)
    x = np.asarray(after.prof[-1].x_um)
    near = x <= 0.5 + 1e-9
    values = (float(np.sum(np.asarray(after.prof[-1].C)[near, names.index('e^{-}')])),
              float(np.ravel(after.currents.J_total)[-1]), float(np.interp(0.3, x, after.prof[-1].psi)))
    print('start changes run', ' '.join(f'{v:.12e}' for v in values))
    if MATLAB_RUN is not None:
        assert values[0] == pytest.approx(MATLAB_RUN[0], rel=2e-6)
        assert values[1] == pytest.approx(MATLAB_RUN[1], rel=2e-6)
        assert values[2] == pytest.approx(MATLAB_RUN[2], rel=2e-6)
