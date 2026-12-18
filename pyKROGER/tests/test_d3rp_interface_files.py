"""Interface definition files (pykroger.d3rp.interface_files): files
round-trip, are not overwritten and have no band offset field; fixed dipoles
between two layers step the bands exactly as the same change of electron
affinity would; an interface placed the other way round reverses its
dipoles; thermionic transport and interface states go to the boundary; the
materials on either side are checked; the problem runs from files and from
memory and the results record holds the interfaces.  MATLAB:
D3RP/D3RP_interface_*.m, examples/E42_interface_files.m."""

import contextlib
import copy
import io

import numpy as np
import pytest

from pykroger import D3RP1D_TD
from pykroger.d3rp import hypothetical_ab
from pykroger.d3rp.interface_files import (interface_conditions, load_interface, save_interface)
from pykroger.d3rp.material_files import MATERIAL_FIELDS, material_conditions, material_from_conditions
from pykroger.d3rp.problem import load_results, problem_from_conditions, run_problem, run_problem_results
from pykroger.d3rp.run import build_model
from pykroger.io import load_json, load_rxns, save_rxns
from pykroger.struct import Struct

NA = 1e17
ND = 1e16
CHI = 4.0
DCHI = 0.1
COUNT = 1e13          # dipoles per cm^2
LENGTH = 0.2          # nm
EPS_DIPOLE = 5.0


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
    wide = copy.deepcopy(material)
    wide.name = 'AB-wide'
    wide.electron_affinity_eV = CHI + DCHI
    wide.EgRef = parameters.band_gap_eV + 0.2
    plain = Struct(conditions)
    for field in MATERIAL_FIELDS:
        plain.pop(field, None)
    plain.layers = [dict(name='p', thickness_um=1.0, acceptor_density_cm3=NA, material='AB'),
                    dict(name='n', thickness_um=2.0, donor_density_cm3=ND, material='AB-wide')]
    return parameters, conditions, plain, material, wide, defects, rxns


def _interface(name='AB/AB-wide (001)', materials=('AB', 'AB-wide'), **fields):
    interface = Struct(name=name, description='made-up interface for the tests', orientation='(001)',
                       termination='A-terminated', materials=list(materials))
    interface.update(fields)
    return interface


def _dipole():
    return [Struct(name='bond dipoles', count_cm2=COUNT, separation_nm=LENGTH, eps_r=EPS_DIPOLE)]


def _step_eV(conditions):
    return COUNT * conditions.q * LENGTH * 1e-7 / (conditions.eps0 * EPS_DIPOLE)


def _placed(plain):
    named = copy.deepcopy(plain)
    named.layer_interfaces = [Struct(interface='AB/AB-wide (001)', location=['p', 'n'])]
    return named


def test_interface_file_round_trip_no_overwrite_and_no_band_offset(setup, tmp_path):
    states = [Struct(name='junction states', kind='acceptor', sheet_density_cm2=1e10, center_below_Ec_eV=0.6,
                     capture_carriers=['e^{-}', 'h^{+}'], capture_cross_section_cm2=[1e-15, 1e-15])]
    interface = _interface(dipoles=_dipole(), states=states, transport=Struct(model='thermionic'))
    path = tmp_path / 'AB_ABwide_001.json'
    save_interface(path, interface)
    back = load_interface(str(path))
    assert back.name == interface.name and back.materials == ['AB', 'AB-wide']
    assert back.orientation == '(001)' and back.termination == 'A-terminated'
    assert float(back.dipoles[0].count_cm2) == COUNT and float(back.dipoles[0].separation_nm) == LENGTH
    assert back.states[0].kind == 'acceptor' and back.transport.model == 'thermionic'
    with pytest.raises(FileExistsError):
        save_interface(path, interface)
    save_interface(path, interface, overwrite=True)
    with pytest.raises(ValueError, match='no band offset field'):
        save_interface(tmp_path / 'bad.json', _interface(band_offset_eV=0.3))
    with pytest.raises(ValueError, match='separate'):
        save_interface(tmp_path / 'bad.json', _interface(dipoles=[Struct(moment_D=1.0, count_cm2=1, separation_nm=1)]))


def test_dipoles_step_the_bands_as_a_change_of_affinity(setup):
    _parameters, conditions, plain, material, wide, defects, rxns = setup
    step = _step_eV(conditions)
    assert 0.01 < step < 1.0
    run = interface_conditions(_placed(plain), [material, wide], {'AB/AB-wide (001)': _interface(dipoles=_dipole(),
                                                                  transport=Struct(model='drift_diffusion'))})
    assert run.layer_interfaces_resolved and 'heterojunction_thermionic_boundaries' not in run
    result = _quiet(D3RP1D_TD, run, defects, rxns)
    # the same wafer with the back material's affinity larger by the step
    shifted = copy.deepcopy(wide)
    shifted.electron_affinity_eV = CHI + DCHI + step
    reference = _quiet(D3RP1D_TD, material_conditions(plain, [material, shifted]), defects, rxns)
    P, R = result.prof[-1], reference.prof[-1]
    for name in ('EC', 'EV', 'EFn', 'EFp'):
        assert np.ptp(getattr(P, name) - getattr(R, name)) < 1e-9
    assert np.allclose(P.C[:, :2], R.C[:, :2], rtol=1e-8, atol=1e-30)
    # the end values of KROGER examples/E42_interface_files.m (b)
    assert abs(P.EC[0] - 3.9439750675213228) < 1e-8
    assert abs(P.psi[0] - (-1.5715945579195807)) < 1e-8
    # the offset of the conduction band at the interface: affinities plus dipoles
    assert np.isclose(run.layers[0].electron_affinity_eV - float(run.electron_affinity_eV), -(DCHI + step),
                      rtol=0, atol=1e-12)
    # placed the other way round (its back side in front), the dipoles reverse
    reversed_interface = _interface(materials=('AB-wide', 'AB'), dipoles=_dipole(),
                                    transport=Struct(model='drift_diffusion'))
    flipped = interface_conditions(_placed(plain), [material, wide], [reversed_interface])
    shifted.electron_affinity_eV = CHI + DCHI - step
    other = material_conditions(plain, [material, shifted])
    assert np.isclose(flipped.layers[0].electron_affinity_eV - float(flipped.electron_affinity_eV),
                      other.layers[0].electron_affinity_eV - float(other.electron_affinity_eV), rtol=0, atol=1e-12)


def test_thermionic_transport_and_states_go_to_the_boundary(setup):
    _parameters, conditions, plain, material, wide, defects, rxns = setup
    states = [Struct(name='junction states', kind='acceptor', sheet_density_cm2=1e10, center_below_Ec_eV=0.6,
                     capture_carriers=['e^{-}', 'h^{+}'], capture_cross_section_cm2=[1e-15, 1e-15])]
    # time-dependent runs (to 1 us) with the states
    timed = _placed(plain)
    timed.steady_state = False
    run = interface_conditions(timed, [material, wide], [_interface(states=states)])
    assert run.heterojunction_thermionic_boundaries == [1]
    assert len(run.interface_defects) == 1 and run.interface_defects[0].location == 1
    assert run.interface_defects[0].from_interface == 'AB/AB-wide (001)'
    result = _quiet(D3RP1D_TD, run, defects, rxns)
    # the end values of KROGER examples/E42_interface_files.m (c)
    density = np.asarray(result.interface_states.density_cm2)[:, -1]
    assert np.max(np.abs(density - [9999999999.999994, 2.205979399150e-09])) / 1e10 < 1e-8
    assert abs(result.prof[-1].psi[0] - (-1.643975067521323)) < 1e-8
    # the same physics given directly in the conditions
    direct = material_conditions(plain, [material, wide])
    direct.steady_state = False
    direct.heterojunction_thermionic_flag = 'On'
    entry = copy.deepcopy(states[0])
    entry.location = 1
    direct.interface_defects = [entry]
    reference = _quiet(D3RP1D_TD, direct, defects, rxns)
    assert np.array_equal(result.prof[-1].psi, reference.prof[-1].psi)
    assert np.array_equal(result.prof[-1].C, reference.prof[-1].C)
    # built again (another temperature piece), nothing is added twice
    again = interface_conditions(run, [material, wide], [_interface(states=states)])
    assert len(again.interface_defects) == 1 and again.heterojunction_thermionic_boundaries == [1]
    assert material_conditions(run, [material, wide]).get('interface_defects') is None


def test_contact_interfaces(setup):
    _parameters, conditions, plain, material, wide, defects, rxns = setup
    named = copy.deepcopy(plain)
    named.layer_interfaces = [Struct(interface='Ni/AB', location='left')]
    contact = _interface(name='Ni/AB', materials=('Ni', 'AB'), dipoles=_dipole())
    run = interface_conditions(named, [material, wide], [contact])
    entry = run.interfaces[0]
    assert entry.location == 'left' and entry.from_interface == 'Ni/AB'
    dipole = entry.sheet_species[0]
    assert dipole.charge == 0 and dipole.initial_cm2 == COUNT and dipole.dipole_separation_nm == LENGTH
    assert entry.sites[0].density_cm2 == COUNT and dipole.dipole_eps_r == EPS_DIPOLE
    # thermionic transport needs a Schottky contact
    with pytest.raises(ValueError, match='needs a Schottky contact'):
        interface_conditions(named, [material, wide], [_interface(name='Ni/AB', materials=('Ni', 'AB'),
                                                                  transport=Struct(model='thermionic'))])


def _schottky(plain, left_EF_above_Ev_eV=1.0):
    named = copy.deepcopy(plain)
    named.EFs_ref = ['Ev', 'bulk']
    named.EFs_left_eV = left_EF_above_Ev_eV
    named.layer_interfaces = [Struct(interface='Ni/AB', location='left')]
    return named


def _without_markers(conditions):
    out = copy.deepcopy(dict(conditions))
    for field in ('contact_transport_fields_added', 'contact_transport_switch_before', 'layer_interfaces_resolved'):
        out.pop(field, None)
    return out


def _equal(a, b):
    assert set(a) == set(b), set(a) ^ set(b)
    for field in a:
        if isinstance(a[field], (str, bool)) or a[field] is None:
            assert a[field] == b[field], field
        elif field not in ('layers', 'interfaces', 'interface_defects', 'layer_interfaces'):
            try:
                np.testing.assert_array_equal(np.asarray(a[field], dtype=float), np.asarray(b[field], dtype=float),
                                              err_msg=field)
            except (TypeError, ValueError):
                assert repr(a[field]) == repr(b[field]), field


@pytest.mark.parametrize('model', ['thermionic', 'surface_velocity', 'equilibrium'])
def test_contact_transport_from_the_interface_file(setup, model):
    """The transport of a contact in the interface file gives the same
    conditions as the same transport written in the conditions."""
    from pykroger.d3rp.geometry import surface_bc
    _parameters, conditions, plain, material, wide, defects, rxns = setup
    named = _schottky(plain)
    if model == 'thermionic':
        transport = Struct(model='thermionic', richardson_A_cm2K2=40.0, image_force_eps_r=10.0)
    elif model == 'surface_velocity':
        transport = Struct(model='surface_velocity', surface_velocity_cm_s=[1e5, 0.0])
    else:
        transport = Struct(model='equilibrium')
    contact = _interface(name='Ni/AB', materials=('Ni', 'AB'), transport=transport)
    run = interface_conditions(named, [material, wide], [contact])
    by_hand = copy.deepcopy(named)
    if model == 'thermionic':
        by_hand.schottky_thermionic_emission_contact = [True, False]
        by_hand.schottky_richardson_A_cm2K2 = 40.0
        by_hand.schottky_ifl_eps_r = 10.0
    elif model == 'surface_velocity':
        by_hand.carrier_surface_velocity_left_cm_s = [1e5, 0.0]
    expected = interface_conditions(by_hand, [material, wide], [_interface(name='Ni/AB', materials=('Ni', 'AB'))])
    _equal(_without_markers(run), _without_markers(expected))
    model_run = _quiet(build_model, run, defects, rxns)
    model_hand = _quiet(build_model, expected, defects, rxns)
    bc_run = surface_bc(model_run.model, run, defects, 'left', 0.24)
    bc_hand = surface_bc(model_hand.model, expected, defects, 'left', 0.24)
    for field in ('type', 'c', 'v'):
        np.testing.assert_array_equal(bc_run[field], bc_hand[field])
    from pykroger.d3rp.problem_check import check_conditions
    report = _quiet(check_conditions, run)
    assert not report.errors, report.errors
    assert not any('contact_transport' in message for message in report.warnings + report.notes)
    types = {'thermionic': 2, 'surface_velocity': 2, 'equilibrium': 1}[model]
    assert np.all(bc_run.type[np.asarray(model_run.model.icar)] == types)
    # a second build from the built conditions gives the same conditions
    again = interface_conditions(run, [material, wide], [contact])
    _equal(_without_markers(again), _without_markers(run))
    assert again.get('contact_transport_fields_added') == run.get('contact_transport_fields_added')


def test_contact_transport_refusals_and_restore(setup):
    _parameters, conditions, plain, material, wide, defects, rxns = setup
    named = _schottky(plain)

    def built(conditions_in, **transport):
        contact = _interface(name='Ni/AB', materials=('Ni', 'AB'), transport=Struct(**transport))
        return interface_conditions(conditions_in, [material, wide], [contact])

    # one place for each value
    twice = copy.deepcopy(named)
    twice.schottky_thermionic_emission_contact = True
    with pytest.raises(ValueError, match='give it in one place'):
        built(twice, model='thermionic')
    twice = copy.deepcopy(named)
    twice.carrier_surface_velocity_left_cm_s = [1e5, 1e5]
    with pytest.raises(ValueError, match='give it in one place'):
        built(twice, model='equilibrium')
    differ = copy.deepcopy(named)
    differ.schottky_ifl_eps_r = 8.0
    with pytest.raises(ValueError, match='differs from conditions.schottky_ifl_eps_r'):
        built(differ, model='thermionic', image_force_eps_r=10.0)
    same = built(differ, model='thermionic', image_force_eps_r=8.0)
    assert same.schottky_ifl_eps_r == 8.0 and 'schottky_ifl_eps_r' not in same.contact_transport_fields_added
    with pytest.raises(ValueError, match='needs surface_velocity_cm_s'):
        built(named, model='surface_velocity')
    with pytest.raises(ValueError, match="belongs to the 'thermionic' transport"):
        built(named, model='equilibrium', image_force_eps_r=10.0)
    with pytest.raises(ValueError, match='not a field of the transport'):
        built(named, model='thermionic', barrier_eV=1.0)
    with pytest.raises(ValueError, match='transport.model must be'):
        built(named, model='tunneling')
    with pytest.raises(ValueError, match='with no other field'):
        interface_conditions(_placed(plain), [material, wide],
                             [_interface(transport=Struct(model='thermionic', image_force_eps_r=10.0))])
    # the switch off in the conditions is turned on at the left contact only,
    # and its earlier value comes back when the contact transport is removed
    off = copy.deepcopy(named)
    off.schottky_thermionic_emission_contact = False
    run = built(off, model='thermionic', image_force_eps_r=10.0)
    assert list(run.schottky_thermionic_emission_contact) == [True, False]
    assert run.contact_transport_switch_before is False
    from pykroger.d3rp.material_files import strip_contact_transport
    strip_contact_transport(run)
    assert run.schottky_thermionic_emission_contact is False and 'schottky_ifl_eps_r' not in run
    assert 'contact_transport_switch_before' not in run and 'contact_transport_fields_added' not in run


def test_refusals(setup):
    _parameters, conditions, plain, material, wide, defects, rxns = setup
    with pytest.raises(ValueError, match='placed between layers of AB and AB-wide'):
        interface_conditions(_placed(plain), [material, wide], [_interface(materials=('AB', 'XY'))])
    with pytest.raises(ValueError, match='not among the interfaces given'):
        interface_conditions(_placed(plain), [material, wide], [])
    with pytest.raises(ValueError, match='blocked_species is for an interface between two layers'):
        named = copy.deepcopy(plain)
        named.layer_interfaces = [Struct(interface='Ni/AB', location='left')]
        interface_conditions(named, [material, wide], [_interface(name='Ni/AB', materials=('Ni', 'AB'),
                                                                  blocked_species=['M_{i}^{+1}'])])
    with pytest.raises(ValueError, match='not neighbours'):
        named = copy.deepcopy(plain)
        named.layer_interfaces = [Struct(interface='AB/AB-wide (001)', location=['n', 'p'])]
        interface_conditions(named, [material, wide], [_interface()])
    unnamed = copy.deepcopy(conditions)
    unnamed.layers = [dict(name='p', thickness_um=1.0, acceptor_density_cm3=NA),
                      dict(name='n', thickness_um=2.0, donor_density_cm3=ND)]
    unnamed.layer_interfaces = [Struct(interface='AB/AB-wide (001)', location=['p', 'n'])]
    with pytest.raises(ValueError, match='name no materials'):
        interface_conditions(unnamed, [], [_interface()])
    with pytest.raises(ValueError, match='interface_conditions'):
        _quiet(build_model, unnamed, defects, rxns)


def test_problem_runs_from_files_and_memory_and_the_record_holds_the_interfaces(setup, tmp_path):
    from pykroger.d3rp.material_files import save_material
    _parameters, _conditions, plain, material, wide, defects, rxns_finalized = setup
    named = _placed(plain)
    for field in ('t_out', 'bias_times_s', 'bias_voltages_V', 'steady_state', 'bias_series_resistance_ohm'):
        named.pop(field, None)
    interface = _interface(dipoles=_dipole())
    save_material(tmp_path / 'AB.json', material)
    save_material(tmp_path / 'AB-wide.json', wide)
    save_interface(tmp_path / 'junction.json', interface)
    _quiet(save_rxns, str(tmp_path / 'rxns.json'), rxns_finalized)
    rxns_raw = load_rxns(str(tmp_path / 'rxns.json'))
    from pykroger.io import save_defects
    _quiet(save_defects, str(tmp_path / 'defects.json'), defects)
    stage = Struct(name='steady', output_times_s=[1e-9, 1e-6], bias_times_s=[0.0], bias_voltages_V=[0.0],
                   steady_state=True, bias_series_resistance_ohm=0.0)
    problem = problem_from_conditions(named, [stage], 'defects.json', 'rxns.json',
                                      material_files={'AB': 'AB.json', 'AB-wide': 'AB-wide.json'},
                                      interface_files={'AB/AB-wide (001)': 'junction.json'})
    assert problem.layer_interfaces[0].interface == 'AB/AB-wide (001)' and 'layer_interfaces' not in problem.other
    results, _all, _d, _r = _quiet(run_problem, problem, str(tmp_path), str(tmp_path / 'run'), True)
    saved = load_json(str(tmp_path / 'run_stage1.json'))
    assert set(saved.interfaces) == {'AB/AB-wide (001)'}
    # the same interface in memory, then its dipole count changed in memory
    in_memory = {'AB/AB-wide (001)': load_interface(str(tmp_path / 'junction.json'))}
    again, _all, _d, _r = _quiet(run_problem, problem, str(tmp_path), None, True, False, None, None, None, in_memory)
    assert np.array_equal(again[0].prof[-1].psi, results[0].prof[-1].psi)
    in_memory['AB/AB-wide (001)'].dipoles[0].count_cm2 = 2 * COUNT
    changed, _all, _d, _r = _quiet(run_problem, problem, str(tmp_path), None, True, False, None, None, None, in_memory)
    assert not np.allclose(changed[0].prof[-1].psi, results[0].prof[-1].psi)
    # the results record, and a run repeated from it
    path = tmp_path / 'results.json'
    record = _quiet(run_problem_results, problem, str(tmp_path), str(path), True, None, defects, rxns_raw,
                    interfaces=[interface])
    assert set(record.interfaces) == {'AB/AB-wide (001)'}
    loaded = load_results(str(path))
    repeat = _quiet(run_problem_results, loaded.problem, str(tmp_path), None, True, loaded.materials,
                    loaded.defect_database, loaded.reaction_database, interfaces=loaded.interfaces)
    assert np.array_equal(repeat.runs[0].result.prof[-1].psi, record.runs[0].result.prof[-1].psi)
    # a placed interface without its file is an error of the checker
    missing = copy.deepcopy(problem)
    missing.interface_files = Struct({'AB/AB-wide (001)': 'nothing.json'})
    with pytest.raises(Exception, match='nothing.json'):
        _quiet(run_problem, missing, str(tmp_path), None, True)


def test_interface_states_follow_the_bands_of_their_node(setup):
    """States at a boundary between two materials with the same values (a
    band profile of zero offsets) run as on a wafer of one material, and an
    offset moves their occupancy with the bands of their node."""
    _parameters, conditions, plain, material, wide, defects, rxns = setup
    states = [Struct(name='junction states', kind='acceptor', sheet_density_cm2=1e11, center_below_Ec_eV=0.6,
                     capture_carriers=['e^{-}', 'h^{+}'], capture_cross_section_cm2=[1e-15, 1e-15])]
    twin = copy.deepcopy(material)
    twin.name = 'AB-twin'
    named = copy.deepcopy(plain)
    named.steady_state = False
    named.layers = [dict(name='p', thickness_um=1.0, acceptor_density_cm3=NA, material='AB'),
                    dict(name='n', thickness_um=2.0, donor_density_cm3=ND, material='AB-twin')]
    named.layer_interfaces = [Struct(interface='AB/AB-twin', location=['p', 'n'])]
    interface = _interface(name='AB/AB-twin', materials=('AB', 'AB-twin'), states=states,
                           transport=Struct(model='drift_diffusion'))
    run = interface_conditions(named, [material, twin], [interface])
    assert run.layers[0].get('band_gap_eV') is not None      # a band profile, of zero offsets
    result = _quiet(D3RP1D_TD, run, defects, rxns)
    single = copy.deepcopy(conditions)
    single.steady_state = False
    single.layers = [dict(name='p', thickness_um=1.0, acceptor_density_cm3=NA),
                     dict(name='n', thickness_um=2.0, donor_density_cm3=ND)]
    entry = copy.deepcopy(states[0])
    entry.location = 1
    single.interface_defects = [entry]
    reference = _quiet(D3RP1D_TD, single, defects, rxns)
    assert np.allclose(result.prof[-1].psi, reference.prof[-1].psi, rtol=0, atol=1e-9)
    assert np.allclose(result.interface_states.density_cm2, reference.interface_states.density_cm2, rtol=1e-7, atol=1.0)


def test_thermionic_contact_from_the_interface_file_runs(setup):
    """A run with the left contact's thermionic transport from the interface
    file, pinned for MATLAB examples/E42_interface_files.m (h)."""
    _parameters, conditions, plain, material, wide, defects, rxns = setup
    named = _schottky(plain, 0.5)
    named.bias_voltages_V = [-0.2]
    contact = _interface(name='Ni/AB', materials=('Ni', 'AB'),
                         transport=Struct(model='thermionic', richardson_A_cm2K2=36.0, image_force_eps_r=10.0))
    run = interface_conditions(named, [material, wide], [contact])
    result = _quiet(D3RP1D_TD, run, defects, rxns)
    profile = result.prof[-1]
    assert profile.psi[0] == pytest.approx(-1.2630279142750194, abs=1e-10)
    assert profile.C[1, 0] == pytest.approx(8.186498234863393e-08, rel=1e-8)
    assert profile.C[1, 1] == pytest.approx(61575292343.80462, rel=1e-8)
