"""Material definition files and layers that name materials
(pykroger.d3rp.material_files): files round-trip and are not overwritten,
a wafer of one material runs exactly as the same wafer without materials,
a heterojunction of two materials gives the band offsets of their affinities
and gaps at the run temperature, graded layers, the problem runs with the
materials in memory, and the refusals.  MATLAB: D3RP/D3RP_material_*.m,
examples/E40_material_files.m."""

import contextlib
import copy
import io
import json

import numpy as np
import pytest

from pykroger import D3RP1D_TD
from pykroger.d3rp import hypothetical_ab
from pykroger.d3rp.layer_bands import band_profile
from pykroger.d3rp.material_files import (MATERIAL_FIELDS, load_material, material_bands, material_conditions,
                                          material_from_conditions, save_material)
from pykroger.d3rp.problem import load_results, problem_from_conditions, run_problem, run_problem_results
from pykroger.d3rp.run import build_model
from pykroger.d3rp.geometry import d3rp_mesh
from pykroger.io import load_json, load_rxns, save_defects, save_rxns
from pykroger.struct import Struct

NA = 1e17
ND = 1e16
CHI = 4.0


def _quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


@pytest.fixture(scope='module')
def setup():
    parameters = hypothetical_ab.default_parameters()
    parameters.acceptor_total_cm3 = 1e5
    parameters.donor_total_cm3 = 1e5
    parameters.donor_mobility_cm2_Vs = 0.0
    parameters.right_donor_concentration_cm3 = 1e5
    conditions, defects, rxns = _quiet(hypothetical_ab.setup, parameters)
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
    conditions.electron_affinity_eV = CHI
    material = material_from_conditions(conditions, 'AB', 'hypothetical AB (placeholder values)')
    plain = Struct(conditions)
    for field in MATERIAL_FIELDS:
        plain.pop(field, None)
    return parameters, conditions, plain, material, defects, rxns


def _layers(n_material, p_material='AB'):
    return [dict(name='p', thickness_um=1.0, acceptor_density_cm3=NA, material=p_material),
            dict(name='n', thickness_um=2.0, donor_density_cm3=ND, material=n_material)]


def test_material_file_round_trip_and_no_overwrite(setup, tmp_path):
    _parameters, _conditions, _plain, material, _defects, _rxns = setup
    path = tmp_path / 'AB.json'
    save_material(path, material)
    back = load_material(str(path))
    for field in MATERIAL_FIELDS:
        if field in material:
            a, b = material[field], back[field]
            if isinstance(a, str) or (isinstance(a, list) and a and isinstance(a[0], str)):
                assert a == b
            else:
                assert np.array_equal(np.asarray(a, dtype=float), np.asarray(b, dtype=float), equal_nan=True)
    with open(path, encoding='utf-8') as handle:
        text = json.load(handle)
    assert text['format'] == 'KROGER material 1'
    assert text['site_exclusion_site_types'] == 3          # 1-based in the file
    with pytest.raises(FileExistsError):
        save_material(path, material)
    save_material(path, material, overwrite=True)


def test_one_material_runs_exactly_as_without_materials(setup):
    _parameters, conditions, plain, material, defects, rxns = setup
    without = copy.deepcopy(conditions)
    without.layers = [dict(name='p', thickness_um=1.0, acceptor_density_cm3=NA),
                      dict(name='n', thickness_um=2.0, donor_density_cm3=ND)]
    reference = _quiet(D3RP1D_TD, without, defects, rxns)
    named = copy.deepcopy(plain)
    named.layers = _layers('AB')
    run = material_conditions(named, {'AB': material})
    assert run.layer_materials_T_K == 300.0 and 'layer_materials_T_K' not in named
    result = _quiet(D3RP1D_TD, run, defects, rxns)
    for k in range(len(reference.t)):
        assert np.array_equal(result.prof[k].C, reference.prof[k].C)
        assert np.array_equal(result.prof[k].psi, reference.prof[k].psi)


def test_heterojunction_of_two_materials_matches_layer_bands(setup):
    parameters, conditions, plain, material, defects, rxns = setup
    dchi, dEg, eps2, Nc2 = 0.1, 0.2, 12.0, 2 * parameters.Nc_cm3
    wide = copy.deepcopy(material)
    wide.name = 'AB-wide'
    wide.electron_affinity_eV = CHI + dchi
    wide.EgRef = parameters.band_gap_eV + dEg
    wide.eps_r = eps2
    wide.NcRef = Nc2
    banded = copy.deepcopy(conditions)
    banded.layers = [dict(name='p', thickness_um=1.0, acceptor_density_cm3=NA),
                     dict(name='n', thickness_um=2.0, donor_density_cm3=ND, electron_affinity_eV=CHI + dchi,
                          band_gap_eV=parameters.band_gap_eV + dEg, eps_r=eps2, Nc_cm3=Nc2)]
    reference = _quiet(D3RP1D_TD, banded, defects, rxns)
    named = copy.deepcopy(plain)
    named.layers = _layers('AB-wide')
    result = _quiet(D3RP1D_TD, material_conditions(named, [material, wide]), defects, rxns)
    P, R = result.prof[-1], reference.prof[-1]
    # the reference material is the n layer's: energies are measured from
    # its bands, so the profiles agree up to one constant shift
    for name in ('EC', 'EV', 'EFn', 'EFp'):
        shift = getattr(P, name) - getattr(R, name)
        assert np.ptp(shift) < 1e-9
    assert np.allclose(P.C[:, :2], R.C[:, :2], rtol=1e-8, atol=1e-30)
    assert np.allclose(np.diff(P.psi), np.diff(R.psi), rtol=0, atol=1e-9)


def test_offsets_follow_each_material_at_the_run_temperature(setup):
    _parameters, _conditions, plain, material, defects, rxns = setup
    hot = copy.deepcopy(material)
    hot.T_dep_bands_flag = 'On'
    hot.Eg0, hot.varshini_a, hot.varshini_b, hot.EcT_fraction = 2.1, 5e-4, 300.0, 0.4
    other = copy.deepcopy(hot)
    other.name = 'AB-other'
    other.Eg0, other.varshini_a, other.varshini_b, other.EcT_fraction = 2.4, 8e-4, 400.0, 0.6
    other.electron_affinity_eV = CHI - 0.2
    other.NvRef = 3 * hot.NvRef
    named = copy.deepcopy(plain)
    named.T_anneal = 500.0
    named.layers = _layers('AB-other')
    hot.name = 'AB'
    run = material_conditions(named, [hot, other])
    setup_run = _quiet(build_model, run, defects, rxns)
    mesh = d3rp_mesh(run, False)
    profile = band_profile(setup_run.model, run, mesh)
    kB = run.kB
    a, b = material_bands(hot, 500.0, kB), material_bands(other, 500.0, kB)
    p_node = 0
    # the p layer (material AB) against the reference (AB-other) at 500 K
    assert np.isclose(profile.dEc[p_node], -(a['electron_affinity_eV'] - b['electron_affinity_eV']), atol=1e-13)
    assert np.isclose(profile.dEv[p_node] - profile.dEc[p_node], -(a['band_gap_eV'] - b['band_gap_eV']), atol=1e-13)
    assert np.isclose(profile.lnNv_ratio[p_node], np.log(a['Nv_cm3'] / b['Nv_cm3']), atol=1e-13)
    assert profile.dEc[-1] == 0 and profile.dEv[-1] == 0
    # the end values of KROGER examples/E40_material_files.m (d)
    result = _quiet(D3RP1D_TD, run, defects, rxns, accept_warnings=True)
    assert abs(result.prof[-1].EC[0] - 3.7176791328925582) < 1e-8
    assert abs(result.prof[-1].psi[0] - (-1.611893418606845)) < 1e-8
    # another temperature needs the conditions built again
    stale = material_conditions(named, [hot, other])
    stale.T_anneal = 600.0
    with pytest.raises(ValueError, match='built for 500 K'):
        _quiet(D3RP1D_TD, stale, defects, rxns)
    again = material_conditions(stale, [hot, other])
    assert again.layer_materials_T_K == 600.0


def test_graded_layer_names_two_materials(setup):
    parameters, _conditions, plain, material, _defects, _rxns = setup
    wide = copy.deepcopy(material)
    wide.name = 'AB-wide'
    wide.EgRef = parameters.band_gap_eV + 0.4
    named = copy.deepcopy(plain)
    named.layers = [dict(name='graded', thickness_um=1.0, acceptor_density_cm3=NA, material=['AB-wide', 'AB'],
                         grading='linear'),
                    dict(name='n', thickness_um=2.0, donor_density_cm3=ND, material='AB')]
    run = material_conditions(named, [material, wide])
    assert np.allclose(run.layers[0].band_gap_eV, [parameters.band_gap_eV + 0.4, parameters.band_gap_eV])
    assert 'band_gap_eV' not in run.layers[1]


def test_refusals(setup):
    _parameters, conditions, plain, material, _defects, _rxns = setup
    named = copy.deepcopy(plain)
    named.layers = _layers('AB')
    with pytest.raises(ValueError, match='not among the materials'):
        material_conditions(named, [])
    both = copy.deepcopy(named)
    both.layers[1]['band_gap_eV'] = 3.0
    with pytest.raises(ValueError, match='bands come from the material'):
        material_conditions(both, [material])
    twice = copy.deepcopy(conditions)
    twice.layers = _layers('AB')
    with pytest.raises(ValueError, match='one place'):
        material_conditions(twice, [material])
    partial = copy.deepcopy(named)
    del partial.layers[0]['material']
    with pytest.raises(ValueError, match='every layer does'):
        material_conditions(partial, [material])
    with pytest.raises(ValueError, match='material_conditions'):
        _quiet(D3RP1D_TD, named, *setup[4:])


def test_problem_runs_with_materials_in_memory(setup, tmp_path):
    parameters, _conditions, plain, material, defects, rxns_finalized = setup
    named = copy.deepcopy(plain)
    named.layers = _layers('AB-wide')
    for field in ('t_out', 'bias_times_s', 'bias_voltages_V', 'steady_state', 'bias_series_resistance_ohm'):
        named.pop(field, None)
    wide = copy.deepcopy(material)
    wide.name = 'AB-wide'
    wide.EgRef = parameters.band_gap_eV + 0.2
    save_material(tmp_path / 'AB.json', material)
    save_material(tmp_path / 'AB-wide.json', wide)
    _quiet(save_defects, str(tmp_path / 'defects.json'), defects)
    _quiet(save_rxns, str(tmp_path / 'rxns.json'), rxns_finalized)
    rxns_raw = load_rxns(str(tmp_path / 'rxns.json'))
    stage = Struct(name='steady', output_times_s=[1e-9, 1e-6], bias_times_s=[0.0], bias_voltages_V=[0.0],
                   steady_state=True, bias_series_resistance_ohm=0.0)
    problem = problem_from_conditions(named, [stage], 'defects.json', 'rxns.json',
                                      material_files={'AB': 'AB.json', 'AB-wide': 'AB-wide.json'})
    assert problem.material_files['AB'] == 'AB.json'
    # the files of the problem
    results, _all, _d, _r = _quiet(run_problem, problem, str(tmp_path), str(tmp_path / 'run'), True)
    saved = load_json(str(tmp_path / 'run_stage1.json'))
    assert set(saved.materials) == {'AB', 'AB-wide'}
    # the same materials in memory, then one value changed in memory
    in_memory = {'AB': load_material(str(tmp_path / 'AB.json')), 'AB-wide': load_material(str(tmp_path / 'AB-wide.json'))}
    again, _all, _d, _r = _quiet(run_problem, problem, str(tmp_path), None, True, False, in_memory, defects, rxns_raw)
    assert np.array_equal(again[0].prof[-1].psi, results[0].prof[-1].psi)
    in_memory['AB-wide'].EgRef = parameters.band_gap_eV + 0.3
    changed, _all, _d, _r = _quiet(run_problem, problem, str(tmp_path), None, True, False, in_memory, defects,
                                   rxns_raw)
    gap = changed[0].prof[-1].EC - changed[0].prof[-1].EV
    assert np.isclose(gap[-1], parameters.band_gap_eV + 0.3) and np.isclose(gap[0], parameters.band_gap_eV)


def test_results_record_holds_everything_to_repeat_the_run(setup, tmp_path):
    parameters, _conditions, plain, material, defects, rxns_finalized = setup
    named = copy.deepcopy(plain)
    named.layers = _layers('AB-wide')
    for field in ('t_out', 'bias_times_s', 'bias_voltages_V', 'steady_state', 'bias_series_resistance_ohm'):
        named.pop(field, None)
    wide = copy.deepcopy(material)
    wide.name = 'AB-wide'
    wide.EgRef = parameters.band_gap_eV + 0.2
    _quiet(save_rxns, str(tmp_path / 'rxns.json'), rxns_finalized)
    rxns_raw = load_rxns(str(tmp_path / 'rxns.json'))
    stage = Struct(name='steady', output_times_s=[1e-9, 1e-6], bias_times_s=[0.0], bias_voltages_V=[0.0],
                   steady_state=True, bias_series_resistance_ohm=0.0)
    problem = problem_from_conditions(named, [stage], 'defects.json', 'rxns.json')
    path = tmp_path / 'results.json'
    record = _quiet(run_problem_results, problem, str(tmp_path), str(path), True, {'AB': material, 'AB-wide': wide},
                    defects, rxns_raw)
    assert record.format == 'KROGER D3RP results 1'
    assert set(record.materials) == {'AB', 'AB-wide'} and len(record.runs) == 1
    assert record.runs[0].conditions.layer_materials_T_K == 300.0
    with pytest.raises(FileExistsError):
        _quiet(run_problem_results, problem, str(tmp_path), str(path), True, [material, wide], defects, rxns_raw)
    # a value changed in memory after the run does not change the record
    wide.EgRef = 5.0
    assert record.materials['AB-wide'].EgRef == parameters.band_gap_eV + 0.2
    loaded = load_results(str(path))
    again = _quiet(run_problem_results, loaded.problem, str(tmp_path), None, True, loaded.materials,
                   loaded.defect_database, loaded.reaction_database)
    assert np.array_equal(again.runs[0].result.prof[-1].psi, record.runs[0].result.prof[-1].psi)
    assert np.array_equal(loaded.runs[0].result.prof[-1].C, record.runs[0].result.prof[-1].C)
