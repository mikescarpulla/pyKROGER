"""Layered wafers (d3rp.layers), problem definition files (d3rp.problem) and
KROGER JSON databases (pykroger.io): the layer content of the control
volumes, a single layer reproduces the unlayered wafer bit for bit, the
depletion of a layered Schottky diode follows the abrupt-junction formula,
JSON databases round-trip exactly, and a problem file read and written again
is unchanged."""

import contextlib
import copy
import io
import os

import numpy as np

from pykroger import D3RP1D
from pykroger.d3rp import hypothetical_ab
from pykroger.d3rp.geometry import d3rp_mesh, surface_bc
from pykroger.d3rp.initial import initial_profile
from pykroger.d3rp.layers import layer_nodes, layers
from pykroger.d3rp.problem import load_problem, problem_conditions, save_problem
from pykroger.d3rp.run import build_model
from pykroger.io import data_path, load_defects, load_rxns, save_defects, save_rxns
from pykroger.struct import Struct

AG_TID_SIM = os.path.join(os.path.dirname(__file__), '..', 'problems', 'ag_tid_sim', 'Ag_TID_sim_problem.json')


def _quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def _same(a, b):
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, str):
        return a == b
    return np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)


def test_layer_nodes_weights_and_fixed_charge():
    conditions = Struct(fixed_element_names=[], fixed_element_concs=[],
                        layers=[dict(name='a', thickness_um=1.0, donor_density_cm3=1e16),
                                dict(name='b', thickness_um=2.0, donor_density_cm3=5e18, acceptor_density_cm3=1e17)])
    info = layers(conditions)
    assert np.allclose(info.interfaces_cm, [0, 1e-4, 3e-4])
    x = np.array([0, 0.5e-4, 1e-4, 2e-4, 3e-4])
    nodes = layer_nodes(info, x)
    assert np.allclose(nodes.weights.sum(axis=0), 1)
    # the node on the interface: half its control volume in each layer
    assert np.allclose(nodes.weights[:, 2], [1 / 3, 2 / 3])
    assert np.isclose(nodes.fixed_charge[2], (1e16 * 0.25 + 4.9e18 * 0.5) / 0.75)
    assert np.allclose(nodes.fixed_charge[[0, 1, 3, 4]], [1e16, 1e16, 4.9e18, 4.9e18])


def test_layered_mesh_has_a_node_on_every_interface():
    problem, folder = load_problem(AG_TID_SIM)
    conditions, _defects, _rxns = _quiet(problem_conditions, problem, folder)
    mesh = d3rp_mesh(conditions, False)
    assert np.min(np.abs(mesh.x - 7e-4)) == 0
    assert mesh.x[0] == 0 and mesh.x[-1] == 9e-4
    assert np.isclose(mesh.h[0], 1e-7) and np.max(mesh.h) <= 0.02e-4 * (1 + 1e-12)


def test_single_layer_reproduces_the_unlayered_wafer():
    conditions, defects, rxns = _quiet(hypothetical_ab.setup)
    conditions.t_out = np.logspace(-12, -8, 5)
    plain = _quiet(D3RP1D, conditions, defects, rxns)
    layered = copy.deepcopy(conditions)
    layered.layers = [dict(name='wafer', thickness_um=float(conditions.thickness_um), donor_density_cm3=0.0,
                           acceptor_density_cm3=0.0, fixed_element_concs=list(conditions.fixed_element_concs))]
    del layered['thickness_um']
    one = _quiet(D3RP1D, layered, defects, rxns)
    assert one.nsteps == plain.nsteps
    for k in range(len(plain.t)):
        assert np.array_equal(one.prof[k].C, plain.prof[k].C)
        assert np.array_equal(one.prof[k].psi, plain.prof[k].psi)


def test_layered_schottky_depletion_follows_the_abrupt_junction_formula():
    problem, folder = load_problem(AG_TID_SIM)
    conditions, defects, rxns = _quiet(problem_conditions, problem, folder)
    setup = _quiet(build_model, conditions, defects, rxns)
    model = setup.model
    mesh = d3rp_mesh(conditions, False)
    bcL = surface_bc(model, conditions, defects, 'left', setup.E_ref, setup.layer_bulk.EF[0])
    bcR = surface_bc(model, conditions, defects, 'right', setup.E_ref, setup.layer_bulk.EF[-1])
    Y0, _info = initial_profile(model, conditions, mesh, setup.cbulk, setup.E_ref, bcL, bcR, setup.layer_bulk)
    kT = conditions.kB * conditions.T_anneal
    n = np.exp(Y0[1 + model.ie])
    psi = Y0[0] * kT
    drift = 1e16
    # built-in potential of the Schottky contact: barrier minus Ec - EF of the drift layer
    Vbi = conditions.EFs_left_eV - (model.bands.Ec - setup.layer_bulk.EF[0])
    eps = conditions.eps_r * conditions.eps0
    W = np.sqrt(2 * eps * (Vbi - kT) / (conditions.q * drift))
    edge = np.interp(0.5 * drift, n[:200], mesh.x[:200])
    assert abs(edge - W) / W < 0.02
    # band bending across the drift layer: the potential at the contact relative to the drift bulk
    middle = np.argmin(np.abs(mesh.x - 3.5e-4))
    assert abs((psi[middle] - psi[0]) - Vbi) < 1e-3
    # n/n+ junction: the potential step between the two neutral regions
    deep = np.argmin(np.abs(mesh.x - 8e-4))
    step = psi[deep] - psi[middle]
    assert abs(step - (setup.layer_bulk.EF[1] - setup.layer_bulk.EF[0])) < 1e-6


def test_kroger_json_databases_round_trip(tmp_path):
    defects = load_defects(data_path('D3RP', 'Ga2O3_D3RP_defects_12082026.json'))
    rxns = load_rxns(data_path('D3RP', 'Ga2O3_D3RP_rxns_12082026.json'))
    save_defects(tmp_path / 'defects.json', defects, 'test')
    save_rxns(tmp_path / 'rxns.json', rxns, 'test')
    defects_back = load_defects(str(tmp_path / 'defects.json'))
    rxns_back = load_rxns(str(tmp_path / 'rxns.json'))
    assert all(_same(defects[k], defects_back[k]) for k in defects)
    assert all(_same(rxns[k], rxns_back[k]) for k in rxns)


def test_problem_file_read_and_written_again_is_unchanged(tmp_path):
    problem, _folder = load_problem(AG_TID_SIM)
    save_problem(tmp_path / 'again.json', problem)
    with open(AG_TID_SIM, encoding='utf-8') as handle:
        original = handle.read()
    with open(tmp_path / 'again.json', encoding='utf-8') as handle:
        again = handle.read()
    assert again == original
