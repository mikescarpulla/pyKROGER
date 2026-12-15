"""Electronic states on the left contact and on layer interfaces
(conditions.interface_defects, pykroger.d3rp.interface_states; MATLAB
D3RP/D3RP_interface_states.m): equilibrium, the one-level steady state, the
Bardeen shift of an interfacial layer, the Jacobian, the checker and short
runs of the AB wafer."""

import contextlib
import copy
import io

import numpy as np
import pytest

from pykroger.d3rp import hypothetical_ab
from pykroger.d3rp.assemble import assemble
from pykroger.d3rp.geometry import mesh_from_nodes, surface_bc
from pykroger.d3rp.interface_states import (build_interface, equilibrium_densities, interface_terms,
                                            set_metal_potential)
from pykroger.d3rp.problem_check import check_conditions
from pykroger.d3rp.site_exclusion import site_exclusion_setup
from pykroger.d3rp.time_dependent import D3RP1D_TD
from pykroger.kinetics import kinetic_network
from pykroger.struct import Struct

E_REF = 0.24
C0 = 1e3
# MATLAB (Octave 8.4) KROGER.D3RP1D_TD of the two runs below: barrier (eV) at
# the output times, charge of the states at the end (C/cm2) and the end
# current (A/cm2)
MATLAB_LAYER_RUN = ([1.0, 9.976695707057e-01, 7.116296856730e-01, 2.750282496722e-01], [-2.645903532935e-08],
                    -8.914896544873e+02)
MATLAB_TWO_LAYER_RUN = ([1.0, 1.0, 1.0, 1.0], [-9.289964613647e-23, 1.602176633891e-08], 6.657106557438e-06)


def _quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def _contact_states(layer=True, metal=1e3):
    entry = Struct(name='contact states', location='left', kind='amphoteric', density_per_eV_cm2=1e12, U_eV=0.2,
                   width_eV=1.0, bins=6, capture_carriers=['e^{-}', 'h^{+}'], capture_cross_section_cm2=[1e-15, 1e-15],
                   metal_exchange_rate_s=metal)
    if layer:
        entry.interfacial_layer_nm = 1.0
        entry.interfacial_layer_eps_r = 5.0
    return entry


def _boundary_states():
    return Struct(name='boundary states', location=1, kind='acceptor', sheet_density_cm2=1e11, center_below_Ec_eV=0.8,
                  width_eV=0.4, bins=3, capture_carriers=['e^{-}', 'h^{+}'], capture_cross_section_cm2=[1e-14, 1e-16])


def _ab(entries, two_layers=False):
    """The AB wafer with its Schottky barrier given from Ec (1 eV, as the
    1 eV above Ev of the AB problem) and the given interface states."""
    conditions, defects, rxns = _quiet(hypothetical_ab.setup)
    conditions.EFs_ref = ['Ec', 'bulk']
    conditions.EFs_left_eV = 1.0
    if two_layers:
        conditions.layers = [Struct(name='front', thickness_um=4.0, donor_density_cm3=0, acceptor_density_cm3=0),
                             Struct(name='back', thickness_um=6.0, donor_density_cm3=0, acceptor_density_cm3=0)]
    conditions.interface_defects = entries
    model = kinetic_network(defects, conditions, conditions.T_anneal, rxns)
    model.site_exclusion = site_exclusion_setup(model, conditions, defects)
    return conditions, defects, rxns, model


def _setup(entries, J=9, two_layers=False):
    conditions, defects, rxns, model = _ab(entries, two_layers)
    nodes = np.linspace(0, 1e-3, J)
    mesh = mesh_from_nodes(Struct(), nodes)
    mesh.symmetric = False
    bcL = surface_bc(model, conditions, defects, 'left', E_REF)
    bcR = surface_bc(model, conditions, defects, 'right', E_REF)
    interface = build_interface(conditions, model, mesh, bcL)
    return conditions, defects, model, mesh, bcL, bcR, interface


def _rates(interface, model, conditions, mesh, phi, c, n):
    """Rows of the states (time term removed) and the carriers' losses."""
    nv = model.Ns + 1
    J = mesh.J
    y = np.concatenate([np.zeros(nv * J), np.log(n + C0), [0.0]])
    zeros = np.zeros((model.Ns, J))
    ts = Struct(a0=1.5, dt=1.0, H_interface=-1.5 * n)
    return interface_terms(interface, y, nv, J, phi, c, c, zeros, zeros, np.ones((model.Ns, J)), model, conditions,
                           ts, False)


def test_off_without_entries():
    for entries in (None, []):
        conditions, defects, model, mesh, bcL, bcR, interface = _setup(entries)
        assert interface is None
        report = check_conditions(conditions, defects, None, 'D3RP1D_TD')
        assert not [m for m in report.errors if 'interface' in m]


def test_equilibrium_is_neutral_and_at_rest():
    """With the Fermi level at the neutral level (the barrier, by default) the
    amphoteric states are neutral, and at equilibrium with the carriers and the
    metal every rate vanishes."""
    conditions, defects, model, mesh, bcL, bcR, interface = _setup([_contact_states()])
    kT = conditions.kB * conditions.T_anneal
    phi = np.full(mesh.J, float(bcL.phi))
    n = equilibrium_densities(interface, phi, interface.metal_EF_eV, kT)[0]
    total = interface.u_density.reshape(-1, 3)[:, 0].sum()
    charge = np.sum(interface.u_charge * n)
    assert abs(charge) < 1e-9 * total
    assert np.isclose(np.sum(n), total, rtol=1e-12)
    # carriers at the contact's surface densities (equilibrium with the metal)
    c = np.full((model.Ns, mesh.J), 1e10)
    c[:, 0] = bcL.c
    out = _rates(interface, model, conditions, mesh, phi, c, n)
    assert np.max(np.abs(out.F * out.scale)) < 1e-9
    assert np.all(np.abs(out.carrier_loss) < 1e-9 * np.max(interface.m_coefficient) * c[:2, :1].max() * total)


def test_one_level_steady_state_is_shockley_read_hall():
    """One acceptor level exchanging with electrons and holes: the
    Shockley-Read-Hall occupancy f = (c_n n + c_p p1)/(c_n (n + n1) + c_p (p + p1))
    makes its net rate zero, and the electrons and holes then recombine at the
    same rate."""
    depth = 0.7
    entry = Struct(name='one level', location='left', kind='acceptor', sheet_density_cm2=1e11, center_below_Ec_eV=depth,
                   capture_carriers=['e^{-}', 'h^{+}'], capture_cross_section_cm2=[1e-15, 3e-16])
    conditions, defects, model, mesh, bcL, bcR, interface = _setup([entry])
    assert interface.n_unknowns == 2 and interface.t_depth.size == 1
    kT = conditions.kB * conditions.T_anneal
    names = list(model.names)
    ie = names.index('e^{-}')
    ih = names.index('h^{+}')
    vth = np.asarray(model.vth, dtype=float).ravel()
    cn = 1e-15 * vth[ie]
    cp = 3e-16 * vth[ih]
    Eg = float(model.bands.Ec - model.bands.Ev)
    n1 = np.exp(model.lnN[ie]) * np.exp(-depth / kT)
    p1 = np.exp(model.lnN[ih]) * np.exp(-(Eg - depth) / kT)
    n_e, p_h = 3e14, 2e12
    c = np.full((model.Ns, mesh.J), 1e10)
    c[ie, 0] = n_e
    c[ih, 0] = p_h
    f = (cn * n_e + cp * p1) / (cn * (n_e + n1) + cp * (p_h + p1))
    n = np.array([1 - f, f]) * 1e11
    out = _rates(interface, model, conditions, mesh, np.zeros(mesh.J), c, n)
    assert np.max(np.abs(out.F * out.scale)) < 1e-10
    srh = 1e11 * cn * cp * (n_e * p_h - n1 * p1) / (cn * (n_e + n1) + cp * (p_h + p1))
    assert out.carrier_loss[ie, 0] == pytest.approx(srh, rel=1e-8)
    assert out.carrier_loss[ih, 0] == pytest.approx(srh, rel=1e-8)


def _y(model, conditions, mesh, bcL, interface, phi, c, n, vR=0.0):
    nv = model.Ns + 1
    Y = np.vstack([phi, np.log(c + conditions.solver.c_shift)])
    return np.concatenate([Y.ravel(order='F'), np.log(n + conditions.solver.c_shift), [vR]])


def _ts(model, mesh, interface, n, dt=1e-6):
    return Struct(a0=1.5, dt=dt, H=-1e15 * np.ones((model.Ns, mesh.J)), HD=0.0, noscale=True, interface=interface,
                  H_interface=-1.5 * n)


def test_bardeen_shift_of_the_interfacial_layer():
    """Charge trapped in the states moves the potential at the contact by the
    charge over the capacitance of the layer and of the first cell; negative
    charge raises the electron barrier (Bardeen)."""
    conditions, defects, model, mesh, bcL, bcR, interface = _setup([_contact_states()])
    kT = conditions.kB * conditions.T_anneal
    e = conditions.q
    phi = float(bcL.phi) + np.linspace(0, 3.0, mesh.J)
    c = np.full((model.Ns, mesh.J), 1e10)
    c[:, 0] = bcL.c
    n = equilibrium_densities(interface, phi, interface.metal_EF_eV, kT)[0]
    set_metal_potential(interface, model, conditions, mesh, phi, c, n)
    ts = _ts(model, mesh, interface, n)
    y = _y(model, conditions, mesh, bcL, interface, phi, c, n)
    assert assemble(y, model, conditions, mesh, bcL, bcR, ts, False)[0][0] == pytest.approx(0.0, abs=1e-12)
    # move 1e10 cm^-2 of the states from 0 to -1 (negative charge)
    moved = 1e10
    zero_state = np.flatnonzero(interface.u_charge == 0)[2]
    n2 = n.copy()
    n2[zero_state] -= moved
    n2[zero_state + 1] += moved
    y2 = _y(model, conditions, mesh, bcL, interface, phi, c, n2)
    # the first node's Poisson row is linear in phi_0: solve it for phi_0
    F0 = assemble(y2, model, conditions, mesh, bcL, bcR, ts, False)[0][0]
    y3 = y2.copy()
    y3[0] += 1.0
    slope = assemble(y3, model, conditions, mesh, bcL, bcR, ts, False)[0][0] - F0
    shift_phi = -F0 / slope
    eps_kT = conditions.eps_r * conditions.eps0 * kT
    expected = -e * moved / (interface.layer.K + eps_kT / mesh.h[0])
    assert shift_phi == pytest.approx(expected, rel=1e-9)
    barrier_shift = -kT * shift_phi
    bardeen = e * moved * 1e-7 / (5.0 * conditions.eps0)
    assert barrier_shift > 0
    # the first cell is wide here, so the shift is near the Bardeen value
    assert barrier_shift == pytest.approx(bardeen, rel=3e-3)


@pytest.mark.parametrize('layer, metal', [(True, 1e3), (False, 0.0)])
def test_jacobian_matches_finite_differences(layer, metal):
    conditions, defects, model, mesh, bcL, bcR, interface = _setup([_contact_states(layer, metal),
                                                                    _boundary_states()], J=11, two_layers=True)
    kT = conditions.kB * conditions.T_anneal
    nv = model.Ns + 1
    rng = np.random.default_rng(5)
    phi = float(bcL.phi) + np.linspace(0, 20.0, mesh.J) + rng.normal(0, 0.5, mesh.J)
    c = np.exp(rng.uniform(np.log(1e10), np.log(1e17), (model.Ns, mesh.J)))
    n0 = equilibrium_densities(interface, phi, interface.metal_EF_eV, kT)[0]
    set_metal_potential(interface, model, conditions, mesh, phi, c, n0)
    n = np.maximum(n0 * np.exp(rng.normal(0, 1, n0.size)), 1e7)
    y = _y(model, conditions, mesh, bcL, interface, phi, c, n, vR=0.3)
    ts = _ts(model, mesh, interface, n0)
    jacobian = assemble(y, model, conditions, mesh, bcL, bcR, ts, True)[1].toarray()
    boundary = interface.entries[1].node
    columns = (list(range(nv * mesh.J, nv * mesh.J + interface.n_unknowns)) + list(range(0, nv)) +
               list(range(nv * boundary, nv * (boundary + 1))))
    worst = 0.0
    for k in columns:
        step = 1e-6 * max(1, abs(y[k]))
        y_plus = y.copy()
        y_minus = y.copy()
        y_plus[k] += step
        y_minus[k] -= step
        reference = (assemble(y_plus, model, conditions, mesh, bcL, bcR, ts, False)[0] -
                     assemble(y_minus, model, conditions, mesh, bcL, bcR, ts, False)[0]) / (2 * step)
        scale = np.maximum(np.abs(jacobian).max(axis=1), 1e-300)
        worst = max(worst, np.max(np.abs(jacobian[:, k] - reference) / scale))
    assert worst < 1e-5


@pytest.mark.parametrize('change, text', [
    (lambda e: e.update(location='right'), "must be 'left' (the left contact) or a layer boundary"),
    (lambda e: e.update(kind='trap'), 'kind must be one of'),
    (lambda e: e.update(sheet_density_cm2=1e11), 'needs exactly one of sheet_density_cm2'),
    (lambda e: e.update(width_eV=3.0), 'outside the gap'),
    (lambda e: e.update(bins=2.5), 'bins must be a positive whole number'),
    (lambda e: e.update(capture_carriers=['e^{-}', 'X']), 'capture carrier X is not a carrier'),
    (lambda e: e.update(capture_cross_section_cm2=[1e-15]), 'need one entry per capture carrier'),
    (lambda e: e.update(capture_coefficient_cm3_s=[1e-9, np.nan]), 'one non-negative capture_cross_section_cm2'),
    (lambda e: e.update(metal_exchange_rate_s=-1.0), 'metal_exchange_rate_s must be zero or positive'),
    (lambda e: e.update(interfacial_layer_nm=0.0), 'needs a positive interfacial_layer_nm'),
])
def test_checker_messages(change, text):
    conditions, defects, rxns = _checked([_contact_states()])
    report = check_conditions(conditions, defects, rxns, 'D3RP1D_TD')
    assert not report.errors
    bad = copy.deepcopy(conditions)
    change(bad.interface_defects[0])
    report = check_conditions(bad, defects, rxns, 'D3RP1D_TD')
    assert any(text in m for m in report.errors), report.errors


def test_checker_contact_and_run_rules():
    conditions, defects, rxns = _checked([_contact_states()])
    report = check_conditions(conditions, defects, rxns, 'D3RP1D')
    assert any('needs D3RP1D_TD' in m for m in report.errors)
    no_barrier = copy.deepcopy(conditions)
    no_barrier.EFs_ref = ['bulk', 'bulk']
    report = check_conditions(no_barrier, defects, rxns, 'D3RP1D_TD')
    assert any('needs neutral_level_below_Ec_eV' in m for m in report.errors)
    no_barrier.interface_defects[0].neutral_level_below_Ec_eV = 1.0
    report = check_conditions(no_barrier, defects, rxns, 'D3RP1D_TD')
    assert any('needs a Schottky barrier at the left contact' in m for m in report.errors)
    boundary = copy.deepcopy(conditions)
    boundary.interface_defects = [_boundary_states()]
    report = check_conditions(boundary, defects, rxns, 'D3RP1D_TD')
    assert any('layer boundary k' in m for m in report.errors)
    boundary.layers = [Struct(name='front', thickness_um=4.0, donor_density_cm3=0, acceptor_density_cm3=0),
                       Struct(name='back', thickness_um=6.0, donor_density_cm3=0, acceptor_density_cm3=0)]
    boundary.interface_defects[0].metal_exchange_rate_s = 1.0
    report = check_conditions(boundary, defects, rxns, 'D3RP1D_TD')
    assert any('metal_exchange_rate_s is for states at the left contact only' in m for m in report.errors)
    unknown = copy.deepcopy(conditions)
    unknown.interface_defects[0].capture_velocity = 1.0
    report = check_conditions(unknown, defects, rxns, 'D3RP1D_TD')
    assert any('capture_velocity is not a field' in m for m in report.warnings)


def _biased(conditions, voltage):
    conditions.bias_times_s = [0, 1e-9, 1e-6]
    conditions.bias_voltages_V = [0, voltage, voltage]
    conditions.t_out = [1e-9, 1e-7, 1e-6]
    conditions.bias_series_resistance_ohm = 0.0
    conditions.device_area_cm2 = 1.0
    return conditions


def _checked(entries):
    conditions, defects, rxns, model = _ab(entries)
    return _biased(conditions, -2.0), defects, rxns


def _run(entries, voltage):
    conditions, defects, rxns, model = _ab(entries)
    return _quiet(D3RP1D_TD, _biased(conditions, voltage), defects, rxns, accept_warnings=True)


@pytest.fixture(scope='module')
def biased():
    return _run([_contact_states()], -2.0)


def test_empty_entries_give_the_same_run():
    absent = _run(None, -2.0)
    empty = _run([], -2.0)
    assert 'interface_states' not in absent or absent.get('interface_states') is None
    assert np.array_equal(np.ravel(absent.currents.t), np.ravel(empty.currents.t))
    assert np.array_equal(np.ravel(absent.currents.J_total), np.ravel(empty.currents.J_total))


def test_biased_run_passes_the_checks_and_moves_the_barrier(biased):
    states = biased.interface_states
    status = {row.name: row.status for row in biased.checks}
    for name in ('Poisson residual', 'charge balance', 'charge conservation', 'contact conditions',
                 'current continuity', 'external circuit'):
        assert status[name] == 'pass', name
    assert states.barrier_eV[0] == pytest.approx(1.0, abs=1e-9)
    assert abs(states.barrier_eV[-1] - 1.0) > 0.1
    # the bins keep their totals
    density = np.asarray(states.density_cm2)
    unknown_entry = np.asarray(states.unknown_entry)
    assert np.allclose(density.sum(axis=0), density[:, 0].sum(), rtol=1e-9)
    assert unknown_entry.size == density.shape[0]


def test_matlab_equals_python(biased):
    barrier, charge, current = MATLAB_LAYER_RUN
    states = biased.interface_states
    assert np.allclose(states.barrier_eV, barrier, rtol=1e-9, atol=0)
    assert np.allclose(np.asarray(states.charge_C_cm2)[:, -1], charge, rtol=1e-8)
    assert float(np.ravel(biased.currents.J_total)[-1]) == pytest.approx(current, rel=1e-8)
    boundary = _boundary_states()
    boundary.kind = 'donor'
    del boundary['capture_cross_section_cm2']
    boundary.capture_coefficient_cm3_s = [1e-8, 1e-10]
    conditions, defects, rxns, model = _ab([_contact_states(layer=False), boundary], two_layers=True)
    result = _quiet(D3RP1D_TD, _biased(conditions, 2.0), defects, rxns, accept_warnings=True)
    barrier, charge, current = MATLAB_TWO_LAYER_RUN
    states = result.interface_states
    assert np.allclose(states.barrier_eV, barrier, rtol=1e-12)
    # the contact states stay neutral: their charge (~1e-22 C/cm2, under one
    # electron per 1000 cm2) is round-off, so it is compared at 1e-20 C/cm2
    assert np.allclose(np.asarray(states.charge_C_cm2)[:, -1], charge, rtol=1e-8, atol=1e-20)
    # the end current is small: compared at the scale of the largest current of the run
    largest = float(np.max(np.abs(np.ravel(result.currents.J_total))))
    assert abs(float(np.ravel(result.currents.J_total)[-1]) - current) < 1e-7 * largest
    status = {row.name: row.status for row in result.checks}
    assert status['Poisson residual'] == 'pass' and status['charge conservation'] == 'pass'


def test_interface_plots(biased):
    matplotlib = pytest.importorskip('matplotlib')
    matplotlib.use('Agg')
    from pykroger.d3rp.plots import plot_interface_states
    figures = plot_interface_states(biased)
    assert len(figures) == 2
    lines = figures[1].axes[0].get_lines()[0]
    assert np.allclose(lines.get_ydata(), biased.interface_states.barrier_eV)
