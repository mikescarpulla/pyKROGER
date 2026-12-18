"""Interface states and dipoles at the back face (the right face; MATLAB
D3RP/D3RP_interface_states.m, D3RP_interface_reactions_*.m,
examples/E44_back_face_interfaces.m): a dipole there steps the right contact
potential and the surface densities, the Jacobian matches finite differences
(also the metal exchange of the right states, which follows the device
voltage), and a device with its states and dipoles at the right face is the
mirror image of the same device with them at the left contact."""

import contextlib
import copy
import io

import numpy as np
import pytest

from pykroger.d3rp import hypothetical_ab
from pykroger.d3rp.assemble import assemble
from pykroger.d3rp.geometry import mesh_from_nodes, surface_bc
from pykroger.d3rp.interface_files import interface_conditions
from pykroger.d3rp.interface_states import build_interface, equilibrium_densities
from pykroger.d3rp.material_files import MATERIAL_FIELDS, material_from_conditions
from pykroger.d3rp.problem_check import check_conditions
from pykroger.d3rp.site_exclusion import site_exclusion_setup
from pykroger.d3rp.time_dependent import D3RP1D_TD
from pykroger.kinetics import kinetic_network
from pykroger.struct import Struct

E_REF = 0.24
DIPOLES_CM2 = 5e12
LENGTH_NM = 0.3
EPS_DIPOLE = 5.0
# KROGER (MATLAB or Octave) examples/E44_back_face_interfaces.m: psi at the
# right face and the density of the fourth state unknown at the end of the
# mirrored run
MATLAB_PSI_RIGHT = 0.4352325354476103
MATLAB_STATE_3 = 181004002175.29758


def _quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def _states(location):
    return Struct(name='face states', location=location, kind='amphoteric', density_per_eV_cm2=1e12, U_eV=0.2,
                  neutral_level_below_Ec_eV=1.0, width_eV=1.0, bins=4, capture_carriers=['e^{-}', 'h^{+}'],
                  capture_cross_section_cm2=[1e-15, 1e-15], metal_exchange_rate_s=1e3)


def _dipoles(location, separation_nm):
    return Struct(name=f'{location} dipoles', location=location,
                  sites=[Struct(name=f'{location} dipole sites', density_cm2=DIPOLES_CM2)],
                  sheet_species=[Struct(name=f'{location} dipole', charge=0, site=f'{location} dipole sites',
                                        initial_cm2=DIPOLES_CM2,
                                        dipole_separation_nm=separation_nm, dipole_eps_r=EPS_DIPOLE)])


def _setup(J=11):
    conditions, defects, rxns = _quiet(hypothetical_ab.setup)
    conditions.EFs_ref = ['Ec', 'Ec']
    conditions.EFs_left_eV = 1.0
    conditions.EFs_right_eV = 0.8
    conditions.interface_defects = [_states('left'), _states('right')]
    conditions.interfaces = [_dipoles('left', 0.5), _dipoles('right', LENGTH_NM)]
    model = kinetic_network(defects, conditions, conditions.T_anneal, rxns)
    model.site_exclusion = site_exclusion_setup(model, conditions, defects)
    mesh = mesh_from_nodes(Struct(), np.linspace(0, 1e-3, J))
    mesh.symmetric = False
    bcL = surface_bc(model, conditions, defects, 'left', E_REF)
    bcR = surface_bc(model, conditions, defects, 'right', E_REF)
    interface = build_interface(conditions, model, mesh, bcL, bcR, defects.element_names)
    return conditions, defects, rxns, model, mesh, bcL, bcR, interface


def _y(conditions, phi, c, n, vR=0.0):
    Y = np.vstack([phi, np.log(c + conditions.solver.c_shift)])
    return np.concatenate([Y.ravel(order='F'), np.log(n + conditions.solver.c_shift), [vR]])


def _ts(model, mesh, interface, n, dt=1e-6):
    return Struct(a0=1.5, dt=dt, H=-1e15 * np.ones((model.Ns, mesh.J)), HD=0.0, noscale=True, interface=interface,
                  H_interface=-1.5 * n)


def _state(conditions, model, mesh, bcL, bcR, interface):
    kT = conditions.kB * conditions.T_anneal
    phi = float(bcL.phi) + np.linspace(0, 3.0, mesh.J)
    c = np.full((model.Ns, mesh.J), 1e10)
    n = equilibrium_densities(interface, phi, E_REF, kT)[0]
    faces = interface.faces
    n[faces.first_unknown:faces.first_unknown + faces.n_sheet] = DIPOLES_CM2
    return phi, c, n


def test_dipole_steps_the_back_contact():
    """psi at the right face is the contact value minus q N d/(eps0 eps_r)
    (positive ends toward the outside lower the semiconductor side), and the
    Dirichlet densities there follow it."""
    conditions, defects, rxns, model, mesh, bcL, bcR, interface = _setup()
    kT = conditions.kB * conditions.T_anneal
    phi, c, n = _state(conditions, model, mesh, bcL, bcR, interface)
    J = mesh.J
    nv = model.Ns + 1
    step = DIPOLES_CM2 * conditions.q * LENGTH_NM * 1e-7 / (conditions.eps0 * EPS_DIPOLE)
    vR = 0.7
    phi[-1] = bcR.phi - vR - step / kT
    dirichlet = np.asarray(bcR.type) == 1
    expected = bcR.c * np.exp(np.asarray(model.q, dtype=float) * step / kT)
    c[dirichlet, -1] = expected[dirichlet]
    y = _y(conditions, phi, c, n, vR)
    F = assemble(y, model, conditions, mesh, bcL, bcR, _ts(model, mesh, interface, n), False)[0]
    assert F[nv * (J - 1)] == pytest.approx(0.0, abs=1e-12)
    assert np.all(np.abs(F[nv * (J - 1) + 1 + np.flatnonzero(dirichlet)]) < 1e-12)
    assert step == pytest.approx(0.05429, rel=1e-3)


def test_jacobian_matches_finite_differences():
    conditions, defects, rxns, model, mesh, bcL, bcR, interface = _setup()
    nv = model.Ns + 1
    J = mesh.J
    rng = np.random.default_rng(11)
    phi, c, n0 = _state(conditions, model, mesh, bcL, bcR, interface)
    phi = phi + rng.normal(0, 0.5, mesh.J)
    c = np.exp(rng.uniform(np.log(1e10), np.log(1e17), (model.Ns, mesh.J)))
    n = np.maximum(n0 * np.exp(rng.normal(0, 1, n0.size)), 1e7)
    y = _y(conditions, phi, c, n, vR=0.3)
    ts = _ts(model, mesh, interface, n0)
    jacobian = assemble(y, model, conditions, mesh, bcL, bcR, ts, True)[1].toarray()
    columns = (list(range(nv * J, nv * J + interface.n_unknowns)) + list(range(0, nv))
               + list(range(nv * (J - 2), nv * J)) + [y.size - 1])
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


def test_checker_accepts_the_back_face():
    conditions, defects, rxns, model, mesh, bcL, bcR, interface = _setup()
    conditions.bias_times_s = [0, 1e-9]
    conditions.bias_voltages_V = [0, -1.0]
    conditions.t_out = [1e-9]
    conditions.bias_series_resistance_ohm = 0.0
    conditions.device_area_cm2 = 1.0
    report = check_conditions(conditions, defects, rxns, 'D3RP1D_TD')
    assert not [m for m in report.errors if 'interface' in m], report.errors
    # an amphoteric entry at a Schottky back face defaults to its barrier
    del conditions.interface_defects[1]['neutral_level_below_Ec_eV']
    report = check_conditions(conditions, defects, rxns, 'D3RP1D_TD')
    assert not [m for m in report.errors if 'interface' in m], report.errors


def _device(mirror, voltage):
    """A p (1 um, 1e17) / n (2 um, 1e16) diode of AB with a Schottky contact on
    the p side, states and dipoles on that contact; the mirror is the n / p
    diode with the Schottky contact, states and dipoles at the right face and
    the opposite voltage."""
    parameters = hypothetical_ab.default_parameters()
    parameters.acceptor_total_cm3 = 1e5
    parameters.donor_total_cm3 = 1e5
    parameters.donor_mobility_cm2_Vs = 0.0
    parameters.right_donor_concentration_cm3 = 1e5
    conditions, defects, rxns = _quiet(hypothetical_ab.setup, parameters)
    del conditions['thickness_um']
    conditions.carrier_vsat_cm_s = [np.nan, np.nan]
    conditions.carrier_vsat_beta = [np.nan, np.nan]
    conditions.bias_series_resistance_ohm = 0.0
    conditions.device_area_cm2 = 1.0
    conditions.mesh_hmax_um = 0.05
    conditions.bias_times_s = [0, 1e-9, 1e-6]
    conditions.t_out = [1e-9, 1e-7, 1e-6]
    p_layer = dict(name='p', thickness_um=1.0, acceptor_density_cm3=1e17, donor_density_cm3=0)
    n_layer = dict(name='n', thickness_um=2.0, donor_density_cm3=1e16, acceptor_density_cm3=0)
    if not mirror:
        conditions.layers = [p_layer, n_layer]
        conditions.EFs_ref = ['Ec', 'bulk']
        conditions.EFs_left_eV = 1.0
        conditions.interface_defects = [_states('left')]
        conditions.interfaces = [_dipoles('left', LENGTH_NM)]
        conditions.bias_voltages_V = [0, voltage, voltage]
    else:
        conditions.layers = [n_layer, p_layer]
        conditions.EFs_ref = ['bulk', 'Ec']
        conditions.EFs_right_eV = 1.0
        conditions.interface_defects = [_states('right')]
        conditions.interfaces = [_dipoles('right', -LENGTH_NM)]
        conditions.bias_voltages_V = [0, -voltage, -voltage]
    return _quiet(D3RP1D_TD, conditions, defects, rxns, accept_warnings=True)


@pytest.fixture(scope='module')
def mirrored():
    return _device(False, -0.5), _device(True, -0.5)


def test_back_face_is_the_mirror_of_the_front(mirrored):
    front, back = mirrored
    x_front = front.prof[-1].x_um
    x_back = back.prof[-1].x_um
    assert np.allclose(x_front, x_back[-1] - x_back[::-1], rtol=0, atol=1e-12)
    for k in range(len(front.prof)):
        psi_front = front.prof[k].psi
        psi_back = back.prof[k].psi[::-1]
        assert np.allclose(psi_front - psi_front[-1], psi_back - psi_back[-1], rtol=0, atol=1e-8)
    assert np.allclose(front.interface_states.density_cm2, back.interface_states.density_cm2, rtol=1e-8, atol=1.0)
    assert np.allclose(front.interface_states.dipole_step_V, -back.interface_states.dipole_step_right_V, rtol=1e-12)
    assert back.currents.J_total[-1] == pytest.approx(-front.currents.J_total[-1], rel=1e-3)
    for result in mirrored:
        failed = [row.name for row in result.checks if row.status == 'fail']
        assert not failed, failed


def test_matlab_equals_python(mirrored):
    """Pinned for MATLAB examples/E44_back_face_interfaces.m."""
    back = mirrored[1]
    assert back.prof[-1].psi[-1] == pytest.approx(MATLAB_PSI_RIGHT, abs=1e-9)
    assert back.interface_states.density_cm2[3, -1] == pytest.approx(MATLAB_STATE_3, rel=1e-6)


def _materials_setup():
    parameters = hypothetical_ab.default_parameters()
    conditions, defects, rxns = _quiet(hypothetical_ab.setup, parameters)
    material = material_from_conditions(conditions, 'AB', 'hypothetical AB (placeholder values)')
    plain = Struct(conditions)
    for field in MATERIAL_FIELDS:
        plain.pop(field, None)
    del plain['thickness_um']
    plain.layers = [dict(name='p', thickness_um=1.0, acceptor_density_cm3=1e17, material='AB'),
                    dict(name='n', thickness_um=2.0, donor_density_cm3=1e16, material='AB')]
    return plain, material


@pytest.mark.parametrize('materials, sign', [(('AB', 'Ni'), 1.0), (('Ni', 'AB'), -1.0)])
def test_interface_file_at_the_back_face(materials, sign):
    plain, material = _materials_setup()
    plain.layer_interfaces = [Struct(interface='AB/Ni', location='right')]
    states = copy.deepcopy(_states('right'))
    del states['location']
    interface = Struct(name='AB/Ni', materials=list(materials), states=[states],
                       dipoles=[Struct(name='bond dipoles', count_cm2=DIPOLES_CM2, separation_nm=LENGTH_NM)])
    run = interface_conditions(plain, [material], [interface])
    assert run.interface_defects[0].location == 'right'
    entry = run.interfaces[0]
    assert entry.location == 'right'
    dipole = entry.sheet_species[0]
    assert dipole.dipole_separation_nm == sign * LENGTH_NM and dipole.initial_cm2 == DIPOLES_CM2
    assert dipole.dipole_eps_r == pytest.approx(float(np.atleast_1d(run.eps_r)[0]))
