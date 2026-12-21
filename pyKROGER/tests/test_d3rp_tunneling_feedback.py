"""Tunneling feedback (conditions.schottky_tunneling_feedback): the tunneled
electrons as generation at their exit points (pykroger.d3rp.schottky_tunneling
tunneling_source; MATLAB D3RP/D3RP_schottky_tunneling_source.m), its checker
messages and its post-run check."""

import os

import numpy as np
import pytest

from pykroger.d3rp.problem import load_problem, problem_conditions
from pykroger.d3rp.problem_check import check_files, check_stages
from pykroger.d3rp.schottky import schottky_leakage_wkb
from pykroger.d3rp.schottky_tunneling import tunneling_floor_eV, tunneling_per_energy, tunneling_source
from pykroger.d3rp.solution_check import SOLUTION_CHECK_TOLERANCES, _check_tunneling
from pykroger.struct import Struct

HERE = os.path.dirname(os.path.abspath(__file__))
AG_TID = os.path.join(HERE, '..', 'problems', 'ag_tid_sim')
CONDITIONS = Struct(schottky_tunneling_mass=0.3, schottky_ifl_eps_r=10.0, schottky_richardson_A_cm2K2=36.0)
T = 300.0
E_CHARGE = 1.602176634e-19
# MATLAB (Octave 8.4) D3RP_schottky_tunneling_source of the profile in _bumped():
# floor_eV, J_net_A_cm2, J_forward_A_cm2, sum(generation)
MATLAB_SOURCE = (-6.889469953684e-02, 3.629494871599e+02, 3.637831185518e+02, 2.265352517679e+21)


def _nodes_nm():
    x_nm = np.concatenate([np.arange(0, 20) * 0.1, 2 * 1.15 ** np.arange(0, 40)])
    return x_nm[x_nm < 400]


def _bumped(field_V_cm=4e6):
    """A triangular barrier with a bump near the contact and an electron
    quasi-Fermi level that rises toward the contact (backflow)."""
    x_nm = _nodes_nm()
    barrier = np.maximum(1.0 - field_V_cm * x_nm * 1e-7, -0.05) + 0.1 * np.exp(-((x_nm - 3) / 1.5) ** 2)
    EFn = -0.3 + 0.25 * np.exp(-x_nm / 5)
    return x_nm, barrier, EFn


def _source(x_nm, barrier, EFn, derivatives=False):
    floor = tunneling_floor_eV(x_nm, barrier, EFn, T, CONDITIONS)
    return tunneling_source(x_nm, barrier, EFn, T, CONDITIONS, floor, derivatives)


@pytest.mark.parametrize('field_V_cm', [1e6, 4e6])
def test_injected_equals_generated(field_V_cm):
    source = _source(*_bumped(field_V_cm))
    total = source.generation.sum()
    assert total * E_CHARGE == pytest.approx(source.J_net_A_cm2, rel=1e-12)
    # the particle flux through each face is what is generated beyond it
    beyond = total - np.cumsum(source.generation)[:-1]
    assert np.allclose(source.face_flux, beyond[:source.face_flux.size], rtol=0, atol=1e-12 * abs(total))
    assert source.face_flux[0] == pytest.approx(total, rel=1e-12)


def test_zero_at_equilibrium():
    x_nm, barrier, _ = _bumped()
    source = _source(x_nm, barrier, np.zeros(x_nm.size))
    assert source.J_net_A_cm2 == 0.0
    assert np.all(source.generation == 0.0) and np.all(source.face_flux == 0.0)
    assert source.J_forward_A_cm2 > 0


@pytest.mark.parametrize('field_V_cm', [1e6, 4e6])
def test_derivatives_match_finite_differences(field_V_cm):
    x_nm, barrier, EFn = _bumped(field_V_cm)
    floor = tunneling_floor_eV(x_nm, barrier, EFn, T, CONDITIONS)
    source = tunneling_source(x_nm, barrier, EFn, T, CONDITIONS, floor, True)
    scale = np.abs(source.dgeneration_db).max() + np.abs(source.dgeneration_df).max()
    step = 1e-7
    worst = 0.0
    for name, analytic_generation, analytic_flux in (('b', source.dgeneration_db, source.dface_flux_db),
                                                     ('f', source.dgeneration_df, source.dface_flux_df)):
        for j in range(source.num_nodes):
            shifted = []
            for sign in (1, -1):
                b, f = barrier.copy(), EFn.copy()
                (b if name == 'b' else f)[j] += sign * step
                shifted.append(tunneling_source(x_nm, b, f, T, CONDITIONS, floor, False))
            generation_fd = (shifted[0].generation - shifted[1].generation) / (2 * step)
            flux_fd = (shifted[0].face_flux - shifted[1].face_flux) / (2 * step)
            worst = max(worst, np.abs(generation_fd - analytic_generation[:, j]).max() / scale,
                        np.abs(flux_fd - analytic_flux[:, j]).max() / scale)
    assert worst < 1e-5


@pytest.mark.parametrize('field_V_cm', [1e6, 2e6, 4e6, 8e6])
def test_low_injection_equals_post_processed(field_V_cm):
    # no backflow: the coupled net current equals the forward part and the
    # post-processed WKB tunneling current through the same barrier (both
    # integrate on their own grids; on the v7 profiles they agree within 0.4%)
    x_nm = np.concatenate([np.arange(0, 100) * 0.1, 10 + np.arange(0, 400) * 1.0])
    barrier = np.maximum(1.0 - field_V_cm * x_nm * 1e-7, -0.05)
    source = _source(x_nm, barrier, np.full(x_nm.size, -10.0))
    assert source.J_net_A_cm2 == pytest.approx(source.J_forward_A_cm2, rel=1e-12)
    reference = schottky_leakage_wkb(x_nm * 1e-3, barrier, T, CONDITIONS)[2]
    assert source.J_net_A_cm2 == pytest.approx(reference, rel=0.03)


def test_matlab_equals_python():
    x_nm, barrier, EFn = _bumped()
    source = _source(x_nm, barrier, EFn)
    python = (source.floor_eV, source.J_net_A_cm2, source.J_forward_A_cm2, source.generation.sum())
    assert python == pytest.approx(MATLAB_SOURCE, rel=1e-10)


def _report(problem, folder):
    report = check_files(problem, folder)
    conditions, defects, rxns = problem_conditions(problem, folder)
    return check_stages(problem, conditions, defects, rxns, report)


def _v7():
    problem, folder = load_problem(os.path.join(AG_TID, 'Ag_TID_sim_v7_problem.json'))
    problem.material.carrier_vsat_cm_s = [1e7, 1e6, 1e6]
    problem.material.carrier_vsat_beta = [1, 1, 1]
    return problem, folder


def test_checker_messages():
    problem, folder = _v7()
    problem.boundary_conditions.schottky_tunneling_feedback = True
    report = _report(problem, folder)
    assert report.errors == []
    assert any('is on with no series resistance' in warning for warning in report.warnings), report.warnings
    assert any('adds only the tunneling below the barrier top' in note for note in report.notes), report.notes
    for stage in problem.stages:
        stage.bias_series_resistance_ohm = 1.0
    problem.boundary_conditions.schottky_thermionic_emission_contact = True
    problem.boundary_conditions.carrier_surface_velocity_left_cm_s = [float('nan'), float('nan'), 0]
    report = _report(problem, folder)
    assert report.errors == [] and report.warnings == [], report
    assert not any('below the barrier top' in note for note in report.notes)
    del problem.boundary_conditions.schottky_tunneling_mass
    problem.boundary_conditions.EFs_ref = ['Ev', 'bulk']
    report = _report(problem, folder)
    assert any('needs conditions.schottky_tunneling_mass' in error for error in report.errors), report.errors
    assert any('needs a Schottky barrier at the left contact' in error for error in report.errors), report.errors


def test_checker_rejects_a_switch_that_is_not_true_or_false():
    problem, folder = _v7()
    problem.boundary_conditions.schottky_tunneling_feedback = 'yes'
    report = _report(problem, folder)
    assert any('schottky_tunneling_feedback must be true or false' in error for error in report.errors)


def _result(coupled, forward, post, t=(0.0, 1e-9, 1e-6)):
    currents = Struct(t=np.asarray(t), J_tunneling=-np.asarray(coupled), J_tunneling_forward=-np.asarray(forward))
    leakage = Struct(t=np.asarray(t), J_tunnel=np.asarray(post))
    return Struct(currents=currents, schottky_leakage=leakage)


def test_post_run_check():
    tolerances = SOLUTION_CHECK_TOLERANCES
    # low injection (no backflow): judged against the post-processed current
    rows = _check_tunneling(_result([0, 100, 10], [0, 100, 10], [0, 101, 10.2]), tolerances)
    assert rows[0].status == 'pass' and rows[0].value == pytest.approx(0.02 / 1.02)
    rows = _check_tunneling(_result([0, 100, 10], [0, 100, 10], [0, 120, 10]), tolerances)
    assert rows[0].status == 'fail'
    # strong backflow: not low injection, so not compared
    rows = _check_tunneling(_result([0, 50, 5], [0, 100, 10], [0, 101, 10]), tolerances)
    assert rows[0].status == 'not checked'
    # without feedback there is no row
    assert _check_tunneling(Struct(currents=Struct(t=np.zeros(1))), tolerances) == []


# the smooth tunneling exit (conditions.schottky_tunneling_exit_spread;
# MATLAB examples/E46_tunneling_exit_spread.m)
SPREAD = Struct(**dict(CONDITIONS.items()), schottky_tunneling_exit_spread=1.0)
# MATLAB (Octave 8.4) E46 (d), the profile of _two_humps(0.25) with tau = 1:
# floor_eV, J_net_A_cm2, J_forward_A_cm2, sum(generation), mean exit depth (nm)
MATLAB_SPREAD = (-6.889469953684e-02, 1.605016747327e+01, 1.617108455293e+01, 1.001772659310e+20,
                 5.988943620399e+00)


def _two_humps(height):
    """The profile of _bumped() with a second hump of the given height at 12
    nm, which rises through the energies near 0.0926 eV."""
    x_nm, _, EFn = _bumped()
    barrier = (np.maximum(1.0 - 4e6 * x_nm * 1e-7, -0.05) + 0.1 * np.exp(-((x_nm - 3) / 1.5) ** 2)
               + height * np.exp(-((x_nm - 12) / 2.0) ** 2))
    return x_nm, barrier, EFn


def _largest_step(conditions, heights, floor):
    previous = None
    largest = 0.0
    for height in heights:
        x_nm, barrier, EFn = _two_humps(height)
        generation = tunneling_source(x_nm, barrier, EFn, T, conditions, floor, False).generation
        if previous is not None:
            largest = max(largest, np.abs(generation - previous).max() / np.abs(generation).max())
        previous = generation
    return largest


def test_exit_spread_removes_the_jump():
    floor = tunneling_floor_eV(*_two_humps(0.25), T, CONDITIONS)
    heights = 0.0926 + np.arange(101) * 1e-6
    assert _largest_step(CONDITIONS, heights, floor) > 0.1
    coarse = _largest_step(SPREAD, heights, floor)
    assert coarse < 1e-3
    # continuous: finer steps give smaller changes
    assert _largest_step(SPREAD, 0.0926 + np.arange(101) * 1e-7, floor) < 0.5 * coarse


@pytest.mark.parametrize('tau', [0.3, 1.0])
def test_exit_spread_derivatives_match_finite_differences(tau):
    conditions = Struct(**dict(CONDITIONS.items()), schottky_tunneling_exit_spread=tau)
    x_nm, barrier, EFn = _two_humps(0.25)
    floor = tunneling_floor_eV(x_nm, barrier, EFn, T, conditions)
    source = tunneling_source(x_nm, barrier, EFn, T, conditions, floor, True)
    total = source.generation.sum()
    assert total * E_CHARGE == pytest.approx(source.J_net_A_cm2, rel=1e-12)
    beyond = total - np.cumsum(source.generation)[:-1]
    assert np.allclose(source.face_flux, beyond[:source.face_flux.size], rtol=0, atol=1e-12 * abs(total))
    scale = np.abs(source.dgeneration_db).max() + np.abs(source.dgeneration_df).max()
    step = 1e-7
    worst = 0.0
    for name, analytic_generation, analytic_flux in (('b', source.dgeneration_db, source.dface_flux_db),
                                                     ('f', source.dgeneration_df, source.dface_flux_df)):
        for j in range(source.num_nodes):
            shifted = []
            for sign in (1, -1):
                b, f = barrier.copy(), EFn.copy()
                (b if name == 'b' else f)[j] += sign * step
                shifted.append(tunneling_source(x_nm, b, f, T, conditions, floor, False))
            generation_fd = (shifted[0].generation - shifted[1].generation) / (2 * step)
            flux_fd = (shifted[0].face_flux - shifted[1].face_flux) / (2 * step)
            worst = max(worst, np.abs(generation_fd - analytic_generation[:, j]).max() / scale,
                        np.abs(flux_fd - analytic_flux[:, j]).max() / scale)
    assert worst < 1e-6


def test_exit_spread_limits_and_off_by_default():
    x_nm, barrier, EFn = _two_humps(0.25)
    floor = tunneling_floor_eV(x_nm, barrier, EFn, T, CONDITIONS)
    deepest = tunneling_source(x_nm, barrier, EFn, T, CONDITIONS, floor, True)
    narrow = tunneling_source(x_nm, barrier, EFn, T, Struct(**dict(CONDITIONS.items()),
                                                            schottky_tunneling_exit_spread=1e-3), floor, False)
    assert np.abs(narrow.generation - deepest.generation).max() < 1e-3 * np.abs(deepest.generation).max()
    zero = tunneling_source(x_nm, barrier, EFn, T, Struct(**dict(CONDITIONS.items()), schottky_tunneling_exit_spread=0),
                            floor, True)
    assert np.array_equal(zero.generation, deepest.generation)
    assert np.array_equal(zero.dgeneration_db, deepest.dgeneration_db)
    # the per-energy current (post-processing) uses the same shares
    per_energy = tunneling_per_energy(x_nm * 1e-3, barrier, EFn, T, SPREAD, energy_floor_eV=floor)
    spread = tunneling_source(x_nm, barrier, EFn, T, SPREAD, floor, False)
    assert per_energy.J_net_A_cm2 == pytest.approx(spread.J_net_A_cm2, rel=1e-12)
    # no backflow: the shares change nothing (the supply is the same at every exit)
    no_back = np.full(x_nm.size, -10.0)
    assert (tunneling_source(x_nm, barrier, no_back, T, SPREAD, floor, False).J_net_A_cm2
            == pytest.approx(tunneling_source(x_nm, barrier, no_back, T, CONDITIONS, floor, False).J_net_A_cm2,
                             rel=1e-12))


def test_exit_spread_matlab_equals_python():
    x_nm, barrier, EFn = _two_humps(0.25)
    floor = tunneling_floor_eV(x_nm, barrier, EFn, T, CONDITIONS)
    source = tunneling_source(x_nm, barrier, EFn, T, SPREAD, floor, False)
    total = source.generation.sum()
    python = (source.floor_eV, source.J_net_A_cm2, source.J_forward_A_cm2, total,
              (source.generation * x_nm[:source.num_nodes]).sum() / total)
    assert python == pytest.approx(MATLAB_SPREAD, rel=1e-10)


def test_checker_exit_spread():
    problem, folder = _v7()
    problem.boundary_conditions.schottky_tunneling_exit_spread = -1
    report = _report(problem, folder)
    assert any('schottky_tunneling_exit_spread' in error for error in report.errors), report.errors
    problem.boundary_conditions.schottky_tunneling_exit_spread = [1, 2]
    report = _report(problem, folder)
    assert any('schottky_tunneling_exit_spread' in error for error in report.errors), report.errors
    problem.boundary_conditions.schottky_tunneling_exit_spread = 1
    report = _report(problem, folder)
    assert not any('schottky_tunneling_exit_spread' in error for error in report.errors), report.errors
    assert any('schottky_tunneling_exit_spread is set without' in note for note in report.notes), report.notes
    problem.boundary_conditions.schottky_tunneling_feedback = True
    report = _report(problem, folder)
    assert not any('schottky_tunneling_exit_spread' in message for message in report.errors + report.notes)
