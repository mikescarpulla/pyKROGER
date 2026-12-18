"""A defect database and a reaction database for each layer
(pykroger.d3rp.layer_databases): layers that all use the problem's databases
run as without layer databases; a layer whose database leaves a defect out
holds it at zero; a layer whose database moves a level has the bulk state of
a wafer made of that database alone; the union refuses databases that
disagree; and a problem names the databases per layer.  MATLAB:
D3RP/D3RP_layer_database_*.m, examples/E41_layer_databases.m."""

import contextlib
import copy
import io

import numpy as np
import pytest

from pykroger import D3RP1D_TD
from pykroger.d3rp import hypothetical_ab
from pykroger.d3rp.layer_databases import layer_database_set, resolve_layer_databases
from pykroger.d3rp.problem import load_results, problem_from_conditions, run_problem_results
from pykroger.defects_db import defects_db_select
from pykroger.io import load_rxns, save_defects, save_rxns
from pykroger.struct import Struct


def _quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


@pytest.fixture(scope='module')
def setup(tmp_path_factory):
    parameters = hypothetical_ab.default_parameters()
    parameters.donor_mobility_cm2_Vs = 0.0
    conditions, defects, _rxns = _quiet(hypothetical_ab.setup, parameters)
    del conditions['thickness_um']
    conditions.EFs_ref = ['bulk', 'bulk']
    conditions.carrier_vsat_cm_s = [np.nan, np.nan]
    conditions.carrier_vsat_beta = [np.nan, np.nan]
    conditions.bias_series_resistance_ohm = 0.0
    conditions.device_area_cm2 = 1.0
    conditions.steady_state = True
    conditions.mesh_hmax_um = 0.02
    conditions.bias_times_s = [0.0]
    conditions.bias_voltages_V = [0.0]
    conditions.t_out = [1e-9, 1e-6]
    conditions.layers = [dict(name='front', thickness_um=1.0), dict(name='back', thickness_um=1.0)]
    folder = tmp_path_factory.mktemp('layer_databases')
    _quiet(save_rxns, str(folder / 'rxns.json'), _rxns)
    rxns = load_rxns(str(folder / 'rxns.json'))
    return conditions, defects, rxns, folder


def _last(result):
    return result.prof[-1]


def test_layers_that_use_the_problem_databases_run_as_without_them(setup):
    conditions, defects, rxns, _folder = setup
    from pykroger.kinetics.rxns import rxns_load
    plain = _quiet(D3RP1D_TD, conditions, defects, _quiet(rxns_load, copy.deepcopy(rxns), defects, conditions))
    named = copy.deepcopy(conditions)
    named.layers[1]['defect_database'] = 'copy'
    named.layers[1]['reaction_database'] = 'copy'
    database_set = layer_database_set({'': defects, 'copy': copy.deepcopy(defects)},
                                      {'': rxns, 'copy': copy.deepcopy(rxns)})
    result = _quiet(D3RP1D_TD, named, database_set, database_set)
    a, b = _last(plain), _last(result)
    assert np.allclose(b.psi, a.psi, rtol=0, atol=1e-12)
    assert np.allclose(b.C, a.C, rtol=1e-9, atol=1e-30)


def test_a_species_a_layer_database_leaves_out_is_absent_there(setup):
    conditions, defects, rxns, _folder = setup
    named = copy.deepcopy(conditions)
    named.layers[1]['defect_database'] = 'no donor'
    without_donor = defects_db_select(defects, ['X_{B}'])
    database_set = layer_database_set({'': defects, 'no donor': without_donor}, {'': rxns})
    union, union_rxns, info = _quiet(resolve_layer_databases, named, database_set, database_set)
    # the reference layer (the back one) comes first, then the defects only the front one has
    assert list(union.cs_names) == ['X_{B}^{0}', 'X_{B}^{-1}', 'M_{i}^{+1}', 'M_{i}^{0}']
    assert info.defect_names == ['', 'no donor']
    result = _quiet(D3RP1D_TD, named, database_set, database_set)
    profile = _last(result)
    x = np.asarray(profile.x_um)
    names = list(result.names) if 'names' in result else None
    donor = [names.index('M_{i}^{+1}'), names.index('M_{i}^{0}')]
    back = x > 1.0
    assert np.all(profile.C[back][:, donor] == 0)
    assert np.all(profile.C[x < 0.9, donor[0]] > 1e15)


def test_a_layer_database_with_another_level_has_its_own_bulk_state(setup):
    conditions, defects, rxns, _folder = setup
    deeper = copy.deepcopy(defects)
    deeper.cs_Eform = np.asarray(deeper.cs_Eform, dtype=float).copy()
    deeper.cs_Eform[list(deeper.cs_names).index('X_{B}^{-1}')] += 0.2     # acceptor 0.2 eV deeper
    named = copy.deepcopy(conditions)
    named.layers[1]['defect_database'] = 'deeper'
    database_set = layer_database_set({'': defects, 'deeper': deeper}, {'': rxns})
    result = _quiet(D3RP1D_TD, named, database_set, database_set)
    # the back face: the bulk of a wafer of the deeper database alone
    from pykroger.kinetics.rxns import rxns_load
    alone = _quiet(D3RP1D_TD, conditions, deeper, _quiet(rxns_load, copy.deepcopy(rxns), deeper, conditions))
    assert np.allclose(_last(result).C[-1], _last(alone).C[-1], rtol=1e-6)
    # the front face: the bulk of a wafer of the problem's database
    plain = _quiet(D3RP1D_TD, conditions, defects, _quiet(rxns_load, copy.deepcopy(rxns), defects, conditions))
    ionized = list(result.names).index('X_{B}^{-1}')
    assert _last(result).C[0, ionized] > 1.05 * _last(result).C[-1, ionized]   # fewer ionized where deeper
    assert np.isclose(_last(result).C[0, ionized], _last(plain).C[0, ionized], rtol=1e-3)


def test_the_union_refuses_databases_that_disagree(setup):
    conditions, defects, rxns, _folder = setup
    named = copy.deepcopy(conditions)
    named.layers[1]['defect_database'] = 'other'
    named.layers[1]['reaction_database'] = 'other'
    fewer_states = defects_db_select(defects, ['X_{B}', 'M_{i}'])
    fewer_states = copy.deepcopy(fewer_states)
    fewer_states.cs_names = list(fewer_states.cs_names)
    fewer_states.cs_names[3] = 'M_{i}^{+2}'
    with pytest.raises(ValueError, match='same charge states'):
        _quiet(resolve_layer_databases, named, layer_database_set({'': defects, 'other': fewer_states},
                                                                  {'': rxns, 'other': rxns}), None)
    other_elements = copy.deepcopy(defects)
    other_elements.element_names = ['A', 'B', 'X', 'N']
    with pytest.raises(ValueError, match='same elements'):
        _quiet(resolve_layer_databases, named, layer_database_set({'': defects, 'other': other_elements},
                                                                  {'': rxns, 'other': rxns}), None)
    other_rxns = copy.deepcopy(rxns)
    other_rxns.sigma = np.asarray(other_rxns.sigma, dtype=float) * 10
    with pytest.raises(ValueError, match='differs'):
        _quiet(resolve_layer_databases, named, layer_database_set({'': defects, 'other': defects},
                                                                  {'': rxns, 'other': other_rxns}), None)
    with pytest.raises(ValueError, match='not in the set'):
        _quiet(resolve_layer_databases, named, layer_database_set({'': defects}, {'': rxns}), None)


def test_a_problem_names_the_databases_of_its_layers(setup, tmp_path):
    conditions, defects, rxns, folder = setup
    named = copy.deepcopy(conditions)
    for field in ('t_out', 'bias_times_s', 'bias_voltages_V', 'steady_state', 'bias_series_resistance_ohm'):
        named.pop(field, None)
    named.layers[0]['defect_database'] = 'no_donor.json'
    _quiet(save_defects, str(tmp_path / 'defects.json'), defects)
    _quiet(save_defects, str(tmp_path / 'no_donor.json'), defects_db_select(defects, ['X_{B}']))
    _quiet(save_rxns, str(tmp_path / 'rxns.json'), rxns)
    stage = Struct(name='steady', output_times_s=[1e-9, 1e-6], bias_times_s=[0.0], bias_voltages_V=[0.0],
                   steady_state=True, bias_series_resistance_ohm=0.0)
    problem = problem_from_conditions(named, [stage], 'defects.json', 'rxns.json')
    record = _quiet(run_problem_results, problem, str(tmp_path), str(tmp_path / 'results.json'), True)
    assert record.defect_database.format == 'KROGER layer databases 1'
    assert record.defect_database.defect_names == ['', 'no_donor.json']
    profile = record.runs[0].result.prof[-1]
    donor = list(record.runs[0].result.names).index('M_{i}^{+1}')
    assert np.all(profile.C[np.asarray(profile.x_um) < 1.0, donor] == 0)
    loaded = load_results(str(tmp_path / 'results.json'))
    again = _quiet(run_problem_results, loaded.problem, str(tmp_path), None, True, None, loaded.defect_database)
    assert np.array_equal(again.runs[0].result.prof[-1].psi, profile.psi)


def test_a_mobile_species_with_each_layers_diffusion(setup):
    conditions, _defects, rxns, _folder = setup
    parameters = hypothetical_ab.default_parameters()
    parameters.donor_mobility_cm2_Vs = 10.0
    mobile_conditions, defects, _r = _quiet(hypothetical_ab.setup, parameters)
    for field in ('mesh_hmax_um', 't_out', 'layers', 'EFs_ref', 'carrier_vsat_cm_s', 'carrier_vsat_beta',
                  'bias_series_resistance_ohm', 'device_area_cm2', 'steady_state', 'bias_times_s', 'bias_voltages_V'):
        mobile_conditions[field] = copy.deepcopy(conditions[field])
    del mobile_conditions['thickness_um']
    from pykroger.kinetics.rxns import rxns_load
    same = _quiet(D3RP1D_TD, mobile_conditions, defects, _quiet(rxns_load, copy.deepcopy(rxns), defects,
                                                                mobile_conditions))
    faster = copy.deepcopy(defects)
    faster.cs_Do = np.asarray(faster.cs_Do, dtype=float) * 100
    named = copy.deepcopy(mobile_conditions)
    named.layers[0]['defect_database'] = 'faster'
    database_set = layer_database_set({'': defects, 'faster': faster}, {'': rxns})
    result = _quiet(D3RP1D_TD, named, database_set, database_set)
    # the steady state (equilibrium at zero bias) does not depend on the diffusion coefficients
    assert np.allclose(_last(result).psi, _last(same).psi, rtol=0, atol=1e-9)
    # a mobile species that the back layer leaves out stays in the front layer
    named.layers[0].pop('defect_database')
    named.layers[1]['defect_database'] = 'no donor'
    database_set = layer_database_set({'': defects, 'no donor': defects_db_select(defects, ['X_{B}'])}, {'': rxns})
    result = _quiet(D3RP1D_TD, named, database_set, database_set)
    profile = _last(result)
    donor = list(result.names).index('M_{i}^{+1}')
    x = np.asarray(profile.x_um)
    assert np.all(profile.C[x > 1.0, donor] == 0) and np.all(profile.C[x < 0.9, donor] > 1e14)


def test_two_databases_on_one_material(setup, tmp_path):
    """Databases are named by the layers, never by a material: a material
    file or a material in memory that names one is refused; two layers of
    one material can use two databases, and the same layer can be run with
    either; in a problem the set is built from the files the layers name."""
    from pykroger.d3rp.material_files import (MATERIAL_FIELDS, load_material, material_conditions,
                                              material_from_conditions, save_material)
    conditions, defects, rxns, _folder = setup
    material = material_from_conditions(conditions, 'AB', 'hypothetical AB')
    named_database = copy.deepcopy(material)
    named_database.defect_database = 'no_donor.json'
    with pytest.raises(ValueError, match='name the databases on the layer'):
        save_material(tmp_path / 'AB with database.json', named_database)
    save_material(tmp_path / 'AB.json', material)
    from pykroger.io import read_kroger_json, write_kroger_json
    raw = read_kroger_json(str(tmp_path / 'AB.json'))
    raw.reaction_database = 'rxns.json'
    write_kroger_json(str(tmp_path / 'old AB.json'), raw)
    with pytest.raises(ValueError, match='a material names no database'):
        load_material(tmp_path / 'old AB.json')
    plain = Struct(conditions)
    for field in MATERIAL_FIELDS:
        plain.pop(field, None)
    named = copy.deepcopy(plain)
    named.layers[0]['material'] = 'AB'
    named.layers[1]['material'] = 'AB'
    named.layers[1]['defect_database'] = 'no_donor.json'
    run_conditions = material_conditions(named, {'AB': material})
    from pykroger.d3rp.layer_databases import layer_database_names
    assert layer_database_names(run_conditions)[0] == ['', 'no_donor.json']
    with pytest.raises(ValueError, match='pass the set'):
        resolve_layer_databases(run_conditions, defects, rxns)
    database_set = layer_database_set({'': defects, 'no_donor.json': defects_db_select(defects, ['X_{B}'])},
                                      {'': rxns})
    result = _quiet(D3RP1D_TD, run_conditions, database_set, database_set)
    donor = list(result.names).index('M_{i}^{+1}')
    x = np.asarray(_last(result).x_um)
    assert np.all(_last(result).C[x > 1.0, donor] == 0)
    # a problem: the set comes from the files the layers name
    for field in ('t_out', 'bias_times_s', 'bias_voltages_V', 'steady_state', 'bias_series_resistance_ohm'):
        named.pop(field, None)
    _quiet(save_defects, str(tmp_path / 'defects.json'), defects)
    _quiet(save_defects, str(tmp_path / 'no_donor.json'), defects_db_select(defects, ['X_{B}']))
    _quiet(save_rxns, str(tmp_path / 'rxns.json'), rxns)
    stage = Struct(name='steady', output_times_s=[1e-9, 1e-6], bias_times_s=[0.0], bias_voltages_V=[0.0],
                   steady_state=True, bias_series_resistance_ohm=0.0)
    problem = problem_from_conditions(named, [stage], 'defects.json', 'rxns.json')
    record = _quiet(run_problem_results, problem, str(tmp_path), None, True, materials={'AB': material})
    assert record.defect_database.defect_names == ['', 'no_donor.json']
    assert np.array_equal(record.runs[0].result.prof[-1].psi, _last(result).psi)
