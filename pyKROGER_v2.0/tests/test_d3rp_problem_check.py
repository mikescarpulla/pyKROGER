"""Pre-run problem checker of D3RP1D, D3RP1D_TD and run_problem
(pykroger.d3rp.problem_check; MATLAB D3RP/D3RP_problem_check.m)."""

import copy
import os

import numpy as np
import pytest

from pykroger.d3rp.problem import load_problem, problem_conditions, run_problem
from pykroger.d3rp.problem_check import (check_conditions, check_files, check_stages, decide, expected_field_V_cm,
                                         new_report)
from pykroger.struct import Struct

HERE = os.path.dirname(os.path.abspath(__file__))
AG_TID = os.path.join(HERE, '..', 'problems', 'ag_tid_sim')


def _problem(version='v7'):
    return load_problem(os.path.join(AG_TID, f'Ag_TID_sim_{version}_problem.json'))


def _report(problem, folder):
    report = check_files(problem, folder)
    if report.errors:
        return report
    conditions, defects, rxns = problem_conditions(problem, folder)
    return check_stages(problem, conditions, defects, rxns, report)


def test_existing_problems_warn_only_for_velocity_saturation():
    for version in ('v6', 'v7', 'v8'):
        problem, folder = _problem(version)
        report = _report(problem, folder)
        assert report.errors == [], (version, report)
        assert len(report.warnings) == 1 and 'no saturation velocity' in report.warnings[0], (version, report)
        problem.material.carrier_vsat_cm_s = [1e7, 1e6, 1e6]
        problem.material.carrier_vsat_beta = [1, 1, 1]
        report = _report(problem, folder)
        assert report.errors == [] and report.warnings == [], (version, report)
        problem.material.carrier_vsat_cm_s = [float('nan')] * 3   # saturation off on purpose: no warning
        report = _report(problem, folder)
        assert report.errors == [] and report.warnings == [], (version, report)


def test_velocity_saturation_inputs_are_checked():
    problem, folder = _problem('v7')
    problem.material.carrier_vsat_cm_s = [1e7, -1, float('nan')]
    problem.material.carrier_vsat_beta = [0.5, 1, 1]
    report = _report(problem, folder)
    assert any('carrier_vsat_cm_s (a saturation velocity) must be positive' in message for message in report.errors)
    assert any('e^{-} has a saturation velocity but no Caughey-Thomas exponent' in message
               for message in report.errors), report.errors


def test_v2_zero_mobility_contact_velocity_warns():
    problem, folder = _problem('v2')
    report = _report(problem, folder)
    assert report.errors == []
    assert len(report.warnings) == 2
    assert any(warning.startswith('every stage: STH_{1}^{+1} cannot move') for warning in report.warnings)


def _broken(change):
    problem, folder = _problem('v7')
    problem = copy.deepcopy(problem)
    change(problem)
    return problem, folder


@pytest.mark.parametrize('change, text', [
    (lambda p: p.material.pop('T_anneal'), 'T_anneal (K) is missing'),
    (lambda p: p.material.__setitem__('carrier_mu300', [100.0, -1.0, 0.0]), 'carrier_mu300 (a carrier mobility)'),
    (lambda p: p.material.__setitem__('carrier_q', [-1.0, 1.0]), 'carrier_q has 2 entries'),
    (lambda p: p.mesh.__setitem__('mesh_h0_nm', 50.0), 'larger than the largest spacing'),
    (lambda p: p.mesh.__setitem__('mesh_ratio', 0.9), 'mesh_ratio is below 1'),
    (lambda p: p.boundary_conditions.__setitem__('EFs_left_eV', 6.0), 'Schottky barrier of the left contact'),
    (lambda p: p.boundary_conditions.__setitem__('EFs_left_eV', -0.1), 'Schottky barrier of the left contact'),
    (lambda p: p.layers[0].__setitem__('donor_density_cm3', -1e16), 'donor_density_cm3 must be zero or positive'),
    (lambda p: p.stages[0].__setitem__('output_times_s', [1.0, 0.5]), 'output times t_out'),
    (lambda p: p.stages[0].__setitem__('bias_times_s', [1.0, 0.0]), 'bias_times_s must not decrease'),
    (lambda p: p.stages[1].__setitem__('add_at_start', Struct(species=['e^{-}', 'h^{+}'],
                                                              concentrations_cm3=[1e18, 1e18], x_from_um=0.0,
                                                              x_to_um=20.0)), 'not inside the device'),
    (lambda p: p.stages[1].__setitem__('add_at_start', Struct(species=['e^{-}', 'X_{i}^{0}'],
                                                              concentrations_cm3=[1e18, 1e18], x_from_um=0.0,
                                                              x_to_um=1.0)), 'X_{i}^{0} is not a species'),
    (lambda p: p.__setitem__('rxns_file', 'no_such_rxns.json'), 'rxns_file no_such_rxns.json does not exist'),
    (lambda p: p.kinetics.__setitem__('frozen_species_names', ['Q']), 'frozen_species_names: Q is not a species'),
])
def test_errors_stop_the_run_with_every_message(change, text):
    problem, folder = _broken(change)
    with pytest.raises(ValueError) as error:
        run_problem(problem, folder, accept_warnings=True)
    message = str(error.value)
    assert 'problem check - Errors' in message and text in message, message


def test_several_errors_in_one_message():
    def change(problem):
        problem.mesh.mesh_ratio = 0.5
        problem.boundary_conditions.EFs_left_eV = 9.0
    problem, folder = _broken(change)
    with pytest.raises(ValueError) as error:
        run_problem(problem, folder)
    message = str(error.value)
    assert 'mesh_ratio is below 1' in message and 'Schottky barrier' in message


def test_reaction_mode_contradictions():
    problem, folder = _problem('v7')
    conditions, defects, rxns = problem_conditions(problem, folder)
    conditions.t_out = np.array([1.0])
    rxns = copy.deepcopy(rxns)
    modes = list(rxns.kb_mode)
    modes[0] = 'Eb_attempt'
    modes[1] = 'delta_G'
    rxns.kb_mode = modes
    report = check_conditions(conditions, defects, rxns, 'D3RP1D')
    text = ' '.join(report.errors)
    assert 'kb_mode Eb_attempt but no positive attempt frequency' in text
    assert 'kb_mode delta_G but no delta_G' in text
    rxns.kb_mode = ['DetailedBalance'] * len(modes)
    rxns.kb_k0 = np.full(len(modes), 1e13)
    report = check_conditions(conditions, defects, rxns, 'D3RP1D')
    assert report.errors == [] and len([note for note in report.notes if 'kb_k0' in note]) == 1


def _warning_report():
    report = new_report()
    report.warnings.append('a possible conflict')
    return report


def test_warnings_ask_and_accept_warnings_skips(capsys):
    assert decide(_warning_report(), 'test', ask=lambda prompt: 'y')
    with pytest.raises(RuntimeError, match='stopped after the problem check warnings'):
        decide(_warning_report(), 'test', ask=lambda prompt: 'n')
    asked = []
    assert decide(_warning_report(), 'test', accept_warnings=True, ask=lambda prompt: asked.append(prompt))
    assert asked == []
    assert 'a possible conflict' in capsys.readouterr().out


def test_warnings_stop_a_run_that_cannot_ask(monkeypatch):
    class NoTerminal:
        def isatty(self):
            return False
    monkeypatch.setattr('sys.stdin', NoTerminal())
    with pytest.raises(RuntimeError, match='accept_warnings'):
        decide(_warning_report(), 'test')
    assert decide(new_report(), 'test')


def test_contact_cell_breakdown_and_band_gap_range_warnings():
    problem, folder = _problem('v7')
    conditions, defects, rxns = problem_conditions(problem, folder)
    conditions.t_out = np.array([1.0])
    conditions.bias_times_s = np.array([0.0])
    conditions.bias_voltages_V = np.array([-100.0])
    conditions.bias_series_resistance_ohm = 0.0
    conditions.mesh_h0_nm = 1.0
    conditions.breakdown_field_V_cm = 1e5
    conditions.band_gap_fit_T_range_K = [400, 1500]
    report = check_conditions(conditions, defects, rxns, 'D3RP1D_TD')
    text = ' '.join(report.warnings)
    assert report.errors == []
    assert 'coarser than 0.2 nm' in text
    assert 'above the breakdown field' in text
    assert 'outside the range of the band-gap fit' in text
    # |V|/thickness = 100 V / 9 um; the depletion estimate at the Schottky face is larger
    field = expected_field_V_cm(conditions, 'left')
    assert field > 100 / 9e-4


def test_output_times_beyond_a_bias_ramp_warns():
    def change(problem):
        problem.stages[0].output_times_s = [0.5, 1.0, 2.0]
    problem, folder = _broken(change)
    report = _report(problem, folder)
    assert any('bias table ends in a ramp' in message for message in report.warnings)


def test_stage_field_from_another_section_names_its_section():
    problem, folder = _problem('v7')
    problem = copy.deepcopy(problem)
    problem.stages[1]['mesh_ratio'] = 1.1
    problem.stages[1]['not_a_field'] = 1
    report = _report(problem, folder)
    assert any('mesh_ratio is not a time-dependent condition; it belongs in the mesh section' in message
               for message in report.errors), report.errors
