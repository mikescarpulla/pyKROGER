"""Frozen processes (pykroger.kinetics.frozen_processes; MATLAB
kinetic_reaction_kind.m, kinetic_frozen_processes.m): the kind of each
reaction, freezing by kind equal to freezing the same reactions in the rxns
database, frozen defect transport equal to frozen_species_names, defects
that stay exactly as they start when everything about them is frozen, and
the problem checker."""

import contextlib
import copy
import io

import numpy as np
import pytest

from pykroger.d3rp import hypothetical_ab
from pykroger.d3rp.problem_check import check_conditions
from pykroger.d3rp.time_dependent import D3RP1D_TD
from pykroger.kinetics.frozen_processes import frozen_process_problems, frozen_process_settings
from pykroger.kinetics.network import kinetic_network
from pykroger.struct import Struct


def _quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


@pytest.fixture(scope='module')
def ab():
    conditions, defects, rxns = _quiet(hypothetical_ab.setup)
    conditions.bias_times_s = [0.0, 1e-9]
    conditions.bias_voltages_V = [0.0, -0.5]
    conditions.t_out = [1e-9, 1e-8]
    conditions.bias_series_resistance_ohm = 0.0
    conditions.device_area_cm2 = 1.0
    return conditions, defects, rxns


def _run(conditions, defects, rxns):
    return _quiet(D3RP1D_TD, copy.deepcopy(conditions), defects, rxns, accept_warnings=True)


def _same_run(first, second):
    assert np.array_equal(first.currents.t, second.currents.t)
    assert np.array_equal(first.currents.J_total, second.currents.J_total)
    for k in range(len(first.prof)):
        assert np.array_equal(first.prof[k].C, second.prof[k].C)
        assert np.array_equal(first.prof[k].psi, second.prof[k].psi)


def test_reaction_kinds(ab):
    conditions, defects, rxns = ab
    model = kinetic_network(defects, conditions, conditions.T_anneal, rxns)
    kinds = dict(zip(model.rx.label, model.rx.kind))
    assert kinds['band-to-band: e + h -> 0'] == 'band'
    assert [kinds[label] for label in model.rx.label if label.startswith('SRH')] == ['charge_exchange'] * 4


def test_cdte_defect_reactions():
    from pykroger.materials import cdte
    conditions, defects, rxns, _ = cdte.kinetic_setup(False)
    model = kinetic_network(defects, conditions, 900, rxns)
    counts = {kind: model.rx.kind.count(kind) for kind in set(model.rx.kind)}
    assert counts.get('defect_reaction', 0) > 0 and counts.get('charge_exchange', 0) > 0
    frozen = conditions.copy()
    frozen.frozen_processes = Struct(defect_reactions=True)
    model_frozen = kinetic_network(defects, frozen, 900, rxns)
    assert 'defect_reaction' not in model_frozen.rx.kind
    assert model_frozen.R == model.R - counts['defect_reaction']
    assert model_frozen.rxn_counts.frozen_by_process == counts['defect_reaction']
    # what stays is the same network: same reactions and rate constants
    kept = [r for r, kind in enumerate(model.rx.kind) if kind != 'defect_reaction']
    assert np.array_equal(model_frozen.rx.src, model.rx.src[kept])
    assert np.array_equal(model_frozen.rx.lkf, model.rx.lkf[kept])
    assert np.array_equal(model_frozen.rx.lkb, model.rx.lkb[kept])


def test_frozen_charge_exchange_equals_frozen_rxns(ab):
    conditions, defects, rxns = ab
    by_kind = conditions.copy()
    by_kind.frozen_processes = Struct(charge_exchange=True)
    in_database = copy.deepcopy(rxns)
    model = kinetic_network(defects, conditions, conditions.T_anneal, rxns)
    for r, kind in zip(model.rx.src, model.rx.kind):
        if kind == 'charge_exchange':
            in_database.frozen_rxns[r] = True
    _same_run(_run(by_kind, defects, rxns), _run(conditions, defects, in_database))
    by_name = conditions.copy()
    by_name.frozen_processes = Struct(reactions=[label for label in model.rx.label if label.startswith('SRH')])
    _same_run(_run(by_name, defects, rxns), _run(conditions, defects, in_database))


def test_frozen_defect_transport_equals_frozen_species(ab):
    conditions, defects, rxns = ab
    model = kinetic_network(defects, conditions, conditions.T_anneal, rxns)
    defect_names = [name for name, carrier in zip(model.names, model.carrier) if carrier < 0]
    by_switch = conditions.copy()
    by_switch.frozen_processes = Struct(defect_transport=True)
    by_names = conditions.copy()
    by_names.frozen_species_names = defect_names
    by_list = conditions.copy()
    by_list.frozen_processes = Struct(species=defect_names)
    reference = _run(by_names, defects, rxns)
    _same_run(_run(by_switch, defects, rxns), reference)
    _same_run(_run(by_list, defects, rxns), reference)


def test_everything_about_defects_frozen_keeps_them(ab):
    """With no defect transport, capture, emission or defect reaction the
    defects keep their starting profiles while the carriers move."""
    conditions, defects, rxns = ab
    frozen = conditions.copy()
    frozen.frozen_processes = Struct(defect_transport=True, charge_exchange=True, defect_reactions=True)
    result = _run(frozen, defects, rxns)
    model = kinetic_network(defects, conditions, conditions.T_anneal, rxns)
    is_defect = np.asarray(model.carrier) < 0
    start = result.prof[0].C[:, is_defect]
    for profile in result.prof[1:]:
        assert np.max(np.abs(profile.C[:, is_defect] - start) / np.maximum(start, 1.0)) < 1e-12
    # the carriers still move: the bias changes the electrons
    assert not np.allclose(result.prof[-1].C[:, 0], result.prof[0].C[:, 0])


def test_settings_and_checks(ab):
    conditions, defects, rxns = ab
    assert frozen_process_problems(conditions) == []
    settings = frozen_process_settings(conditions)
    assert not (settings.defect_transport or settings.charge_exchange or settings.defect_reactions)
    assert settings.reaction_kinds == []
    cases = [(Struct(charge_exchange='yes'), 'must be true or false'),
             (Struct(frozen_transport=True), 'not a known field'),
             ('auto', 'not built yet'),
             ('all', 'structure of switches'),
             (Struct(reactions=[3]), 'list of names')]
    for value, words in cases:
        bad = conditions.copy()
        bad.frozen_processes = value
        assert words in frozen_process_problems(bad)[0]
        report = check_conditions(bad, defects, rxns, 'D3RP1D_TD')
        assert any(words in message for message in report.errors)
    bad = conditions.copy()
    bad.frozen_processes = Struct(reactions=['no such reaction'], species=['no such species'])
    errors = check_conditions(bad, defects, rxns, 'D3RP1D_TD').errors
    assert any('no such reaction is not a reaction' in message for message in errors)
    assert any('no such species is not a species' in message for message in errors)
    fine = conditions.copy()
    fine.frozen_processes = Struct(defect_transport=True)
    report = check_conditions(fine, defects, rxns, 'D3RP1D_TD')
    assert any('drift-diffusion-reaction-Poisson' in message for message in report.notes)
