"""Sheet species, reactions and crossing rules at a boundary between two
layers (conditions.interfaces with location k, pykroger.d3rp.interface_reactions;
MATLAB D3RP/D3RP_interface_reactions_*.m, examples/E45_layer_boundary_interfaces.m):
the Jacobian matches finite differences, a sheet species in equilibrium with
the holes of the front layer, of the back layer or of both ends with the same
density (the band offset enters both sides consistently), a species blocked at
the boundary crosses only by the interface's reaction (fast: as by drift and
diffusion; slow: each layer keeps its amount), the currents stay continuous
across the boundary, the checker's messages, and interface files place the
same physics at a boundary (placed the other way round, front and back swap)."""

import contextlib
import copy
import io

import numpy as np
import pytest

from pykroger.d3rp import hypothetical_ab
from pykroger.d3rp.assemble import assemble
from pykroger.d3rp.geometry import mesh_from_nodes, surface_bc
from pykroger.d3rp.interface_files import interface_conditions
from pykroger.d3rp.interface_states import build_interface
from pykroger.d3rp.layer_bands import attach_band_profile
from pykroger.d3rp.material_files import MATERIAL_FIELDS, material_conditions, material_from_conditions
from pykroger.d3rp.problem_check import check_conditions
from pykroger.d3rp.site_exclusion import site_exclusion_setup
from pykroger.d3rp.time_dependent import D3RP1D_TD
from pykroger.kinetics import kinetic_network
from pykroger.struct import Struct

CHI = 4.0
OFFSET = 0.1            # electron affinity of the back layer minus that of the front layer (eV)
SITES_CM2 = 1e11
E_REF = 0.24
M = 'M_{i}^{+1}'
# KROGER (MATLAB or Octave) examples/E45_layer_boundary_interfaces.m: the
# density of T^{+1} and psi at the boundary node at the end of the run with
# both captures and the blocked crossing
MATLAB_T_PLUS = 28647400.82203839
MATLAB_PSI_BOUNDARY = 0.07260584515663404


def _quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def _conditions():
    conditions, defects, rxns = _quiet(hypothetical_ab.setup)
    conditions.EFs_ref = ['Ec', 'bulk']
    conditions.EFs_left_eV = 1.0
    conditions.surface_exchange_flag = 'Robin'
    conditions.surface_velocity_cm_s = 0.0
    conditions.electron_affinity_eV = CHI
    half = float(conditions.thickness_um) / 2
    del conditions['thickness_um']
    conditions.layers = [dict(name='front', thickness_um=half),
                         dict(name='back', thickness_um=half, electron_affinity_eV=CHI + OFFSET)]
    conditions.bias_times_s = [0.0]
    conditions.bias_voltages_V = [0.0]
    conditions.bias_series_resistance_ohm = 0.0
    conditions.device_area_cm2 = 1.0
    conditions.t_out = [1e-6, 1e-3, 1.0, 1e3]
    return conditions, defects, rxns


def _entry(captures=('front', 'back'), crossing_k0=1e2, blocked=True, location=1):
    """Sites T on the boundary, neutral or holding a hole (T^{+1}), which
    capture holes from the front layer, the back layer or both; M_i^{+1}
    blocked at the boundary, crossing it by a reaction."""
    reactions = [Struct(name=f'{side} capture', reactant_names=['T^{0}@sheet', f'h^{{+}}@{side}'],
                        product_names=['T^{+1}@sheet'], rate_type='SRH', k0=1e-15) for side in captures]
    if crossing_k0 is not None:
        reactions.append(Struct(name='M crossing', reactant_names=[f'{M}@front'], product_names=[f'{M}@back'],
                                rate_type='velocity', k0=crossing_k0))
    entry = Struct(name='junction', location=location, sites=[Struct(name='T_site', density_cm2=SITES_CM2)],
                   sheet_species=[Struct(name='T^{0}', charge=0, site='T_site', initial_cm2=SITES_CM2),
                                  Struct(name='T^{+1}', charge=1, site='T_site', standard_energy_eV=0.0)],
                   reactions=reactions)
    if blocked:
        entry.blocked_species = [M]
    return entry


def _run(entries, t_out=None):
    conditions, defects, rxns = _conditions()
    if entries is not None:
        conditions.interfaces = entries
    if t_out is not None:
        conditions.t_out = t_out
    return _quiet(D3RP1D_TD, conditions, defects, rxns, accept_warnings=True)


def _sheet(result):
    return np.asarray(result.interface_states.sheet_species_density_cm2)[:, -1]


def _boundary(result):
    return int(np.argmin(np.abs(np.asarray(result.prof[-1].x_um) - 5.0)))


def _layer_amounts(result, k):
    """Amount of species k (cm^-2) in the front layer (nodes up to the
    boundary) and the back layer, from the control volumes."""
    P = result.prof[k]
    faces = np.asarray(P.x_face_um) * 1e-4
    x = np.asarray(P.x_um) * 1e-4
    edges = np.concatenate([[x[0]], faces, [x[-1]]])
    volume = np.diff(edges)
    b = _boundary(result)
    i = list(result.names).index(M)
    C = np.asarray(P.C)[:, i]
    return float(volume[:b + 1] @ C[:b + 1]), float(volume[b + 1:] @ C[b + 1:])


def test_jacobian_matches_finite_differences():
    conditions, defects, rxns = _conditions()
    conditions.interfaces = [_entry()]
    model = kinetic_network(defects, conditions, conditions.T_anneal, rxns)
    model.site_exclusion = site_exclusion_setup(model, conditions, defects)
    J = 11
    mesh = mesh_from_nodes(Struct(), np.linspace(0, 1e-3, J))
    mesh.symmetric = False
    attach_band_profile(model, conditions, mesh)
    bcL = surface_bc(model, conditions, defects, 'left', E_REF)
    bcR = surface_bc(model, conditions, defects, 'right', E_REF)
    interface = build_interface(conditions, model, mesh, bcL, bcR, defects.element_names)
    faces = interface.faces
    assert faces.entries[0].node == 5 and faces.entries[0].node_back == 6
    assert list(faces.blocked_species) == [list(model.names).index(M)] and list(faces.blocked_faces) == [5]
    nv = model.Ns + 1
    rng = np.random.default_rng(5)
    phi = float(bcL.phi) + np.linspace(0, 3.0, J) + rng.normal(0, 0.5, J)
    c = np.exp(rng.uniform(np.log(1e10), np.log(1e17), (model.Ns, J)))
    n = np.array([6e10, 4e10])
    Y = np.vstack([phi, np.log(c + conditions.solver.c_shift)])
    y = np.concatenate([Y.ravel(order='F'), np.log(n + conditions.solver.c_shift), [0.3]])
    ts = Struct(a0=1.5, dt=1e-6, H=-1e15 * np.ones((model.Ns, J)), HD=0.0, noscale=True, interface=interface,
                H_interface=-1.5 * n)
    jacobian = assemble(y, model, conditions, mesh, bcL, bcR, ts, True)[1].toarray()
    columns = list(range(nv * J, nv * J + interface.n_unknowns)) + list(range(nv * 4, nv * 8))
    worst = 0.0
    scale = np.maximum(np.abs(jacobian).max(axis=1), 1e-300)
    for k in columns:
        step = 1e-6 * max(1, abs(y[k]))
        y_plus = y.copy()
        y_minus = y.copy()
        y_plus[k] += step
        y_minus[k] -= step
        reference = (assemble(y_plus, model, conditions, mesh, bcL, bcR, ts, False)[0] -
                     assemble(y_minus, model, conditions, mesh, bcL, bcR, ts, False)[0]) / (2 * step)
        worst = max(worst, np.max(np.abs(jacobian[:, k] - reference) / scale))
    assert worst < 1e-5
    # the blocked species has no drift-diffusion flux across the boundary face
    aux = assemble(y, model, conditions, mesh, bcL, bcR, ts, False)[2]
    i = list(model.names).index(M)
    unblocked = copy.deepcopy(conditions)
    unblocked.interfaces = [_entry(crossing_k0=None, blocked=False)]
    interface_free = build_interface(unblocked, model, mesh, bcL, bcR, defects.element_names)
    ts_free = Struct(ts)
    ts_free.interface = interface_free
    free = assemble(y, model, conditions, mesh, bcL, bcR, ts_free, False)[2]
    assert free.Flux[i, 5] != 0
    states_rate = aux.Flux[i, 5]
    assert np.isfinite(states_rate) and states_rate != free.Flux[i, 5]


@pytest.fixture(scope='module')
def runs():
    return Struct(front=_run([_entry(captures=('front',))]), back=_run([_entry(captures=('back',))]),
                  both=_run([_entry()]), unblocked=_run([_entry(crossing_k0=None, blocked=False)]),
                  slow=_run([_entry(crossing_k0=1e-12)]))


def test_either_side_gives_the_same_equilibrium(runs):
    """The holes of the front and back layers differ by the band offset at the
    boundary, and the reactions take each side's bands: at equilibrium the
    sheet densities are the same whichever side they exchange with."""
    front = _sheet(runs.front)
    assert front[1] > 1e6 and abs(front.sum() - SITES_CM2) < 1e-6 * SITES_CM2
    for other in (runs.back, runs.both):
        assert np.allclose(_sheet(other), front, rtol=1e-6, atol=0)


def test_blocked_species_crosses_only_by_the_reaction(runs):
    i = list(runs.both.names).index(M)
    b = _boundary(runs.both)
    # a fast crossing reaction: as drift and diffusion across the boundary
    fast = np.asarray(runs.both.prof[-1].C)[:, i]
    free = np.asarray(runs.unblocked.prof[-1].C)[:, i]
    assert np.allclose(fast, free, rtol=1e-6, atol=0)
    # the band offset steps M_i^{+1} across the boundary (by exp(-q dpsi/kBT))
    assert fast[b] / fast[b + 1] > 10
    # a slow one: each layer keeps its amount (to the time steps' error),
    # while drift and diffusion move 1.7 % of the front layer's M_i^{+1}
    front0, back0 = _layer_amounts(runs.slow, 0)
    front, back = _layer_amounts(runs.slow, -1)
    assert abs(front - front0) < 1e-5 * front0 and abs(back - back0) < 1e-5 * back0
    free_front, _ = _layer_amounts(runs.unblocked, -1)
    assert abs(free_front - front0) > 1e-2 * front0


def test_currents_stay_continuous(runs):
    for result in (runs.both, runs.slow, runs.back):
        status = {check.name: check.status for check in result.checks}
        assert status['current continuity'] == 'pass'
        assert status['charge conservation'] == 'pass'


def test_matlab_equals_python(runs):
    result = runs.both
    b = _boundary(result)
    assert _sheet(result)[1] == pytest.approx(MATLAB_T_PLUS, rel=1e-8)
    assert result.prof[-1].psi[b] == pytest.approx(MATLAB_PSI_BOUNDARY, abs=1e-8)


@pytest.mark.parametrize('change, text', [
    (lambda e: e.update(location=3), 'layer boundary k'),
    (lambda e: e.update(reservoir='metal'), 'has no reservoir'),
    (lambda e: e.reactions[-1].update(reactant_names=[f'{M}@face']), 'is for a face'),
    (lambda e: e.update(blocked_species=['Q']), 'blocked_species Q is not a species'),
    (lambda e: e.sheet_species[0].update(dipole_separation_nm=0.3), 'given in the interface file'),
    (lambda e: e.update(location='left'), '@front is for an interface between two layers'),
])
def test_checker_messages(change, text):
    conditions, defects, rxns = _conditions()
    entry = _entry()
    change(entry)
    conditions.interfaces = [entry]
    report = check_conditions(conditions, defects, rxns, 'D3RP1D_TD')
    assert any(text in m for m in report.errors), report.errors


def test_checker_accepts_the_boundary():
    conditions, defects, rxns = _conditions()
    conditions.interfaces = [_entry()]
    report = check_conditions(conditions, defects, rxns, 'D3RP1D_TD')
    assert not [m for m in report.errors if 'interface' in m], report.errors


def test_build_refuses_a_species_of_the_wrong_side():
    with pytest.raises(ValueError, match='is for a face'):
        _run([_entry(location=1) | Struct(reactions=[Struct(name='x', reactant_names=[f'{M}@face'],
                                                             product_names=[f'{M}@back'], k0=1.0)])],
             t_out=[1e-9])


def _materials():
    conditions, defects, rxns = _conditions()
    material = material_from_conditions(conditions, 'AB', 'hypothetical AB (placeholder values)')
    other = copy.deepcopy(material)
    other.name = 'AB-high'
    other.electron_affinity_eV = CHI + OFFSET
    plain = Struct(conditions)
    for field in MATERIAL_FIELDS:
        plain.pop(field, None)
    plain.layers = [dict(name='front', thickness_um=5.0, material='AB'),
                    dict(name='back', thickness_um=5.0, material='AB-high')]
    return plain, material, other, defects, rxns


def _file_interface(materials, swap):
    entry = _entry()
    reactions = []
    for reaction in entry.reactions:
        reaction = copy.deepcopy(reaction)
        if swap:
            for field in ('reactant_names', 'product_names'):
                reaction[field] = [name.replace('@front', '@FRONT').replace('@back', '@front').replace('@FRONT', '@back')
                                   for name in reaction[field]]
        reactions.append(reaction)
    return Struct(name='AB/AB-high', materials=list(materials), sites=entry.sites, sheet_species=entry.sheet_species,
                  reactions=reactions, blocked_species=entry.blocked_species,
                  transport=Struct(model='drift_diffusion'))


@pytest.mark.parametrize('swap', [False, True])
def test_interface_file_between_layers(swap):
    """An interface file with sites, sheet species, reactions and a blocked
    species, placed between the layers, gives the run of the same entry in the
    conditions; the same interface written the other way round (materials
    reversed, front and back swapped in its reactions) gives the same run."""
    plain, material, other, defects, rxns = _materials()
    named = copy.deepcopy(plain)
    named.layer_interfaces = [Struct(interface='AB/AB-high', location=['front', 'back'])]
    named.t_out = [1e-6, 1.0]
    pair = ('AB-high', 'AB') if swap else ('AB', 'AB-high')
    run = interface_conditions(named, [material, other], [_file_interface(pair, swap)])
    entry = run.interfaces[0]
    assert entry.location == 1 and entry.from_interface == 'AB/AB-high'
    assert entry.reactions[0].reactant_names == ['T^{0}@sheet', 'h^{+}@front']
    result = _quiet(D3RP1D_TD, run, defects, rxns, accept_warnings=True)
    direct = material_conditions(plain, [material, other])
    direct.t_out = [1e-6, 1.0]
    direct.interfaces = [_entry()]
    reference = _quiet(D3RP1D_TD, direct, defects, rxns, accept_warnings=True)
    assert np.array_equal(result.prof[-1].psi, reference.prof[-1].psi)
    assert np.array_equal(_sheet(result), _sheet(reference))


def test_interface_file_refuses_blocked_species_at_a_contact():
    plain, material, other, defects, rxns = _materials()
    named = copy.deepcopy(plain)
    named.layer_interfaces = [Struct(interface='Ni/AB', location='left')]
    with pytest.raises(ValueError, match='blocked_species is for an interface between two layers'):
        interface_conditions(named, [material, other], [Struct(name='Ni/AB', materials=['Ni', 'AB'],
                                                               blocked_species=[M])])
