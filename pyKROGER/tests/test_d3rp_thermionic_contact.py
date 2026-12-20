"""Thermionic-emission contact of the band carriers at a Schottky contact
(pykroger.d3rp.thermionic_contact; MATLAB D3RP/D3RP_thermionic_contact_*.m)."""

import contextlib
import copy
import io

import numpy as np
import pytest

from pykroger.carriers import carrier_list
from pykroger.d3rp import hypothetical_ab
from pykroger.d3rp.assemble import assemble
from pykroger.d3rp.geometry import mesh_from_nodes, surface_bc
from pykroger.d3rp.problem_check import check_conditions
from pykroger.d3rp.site_exclusion import site_exclusion_setup
from pykroger.d3rp.thermionic_contact import (FREE_ELECTRON_RICHARDSON_A_CM2K2, image_force_coefficient_eV,
                                              image_force_factor, thermionic_contact_velocity)
from pykroger.kinetics import kinetic_network
from pykroger.kinetics.diffusion import kinetic_band_params
from pykroger.struct import Struct


def _quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def _ab(thermionic=True):
    """The AB problem with a Schottky contact on the left (EFs_ref Ev, 1 eV)."""
    conditions, defects, rxns = _quiet(hypothetical_ab.setup)
    if thermionic:
        conditions.schottky_thermionic_emission_contact = True
        conditions.schottky_ifl_eps_r = 10.0
    model = kinetic_network(defects, conditions, conditions.T_anneal, rxns)
    model.site_exclusion = site_exclusion_setup(model, conditions, defects)
    return conditions, defects, rxns, model


def test_richardson_constant_and_velocity():
    assert FREE_ELECTRON_RICHARDSON_A_CM2K2 == pytest.approx(120.17, rel=1e-4)
    conditions, defects, rxns, model = _ab()
    T = conditions.T_anneal
    bands = kinetic_band_params(T, conditions)
    carriers = carrier_list(bands.Ec, bands.Ev, bands.Nc, bands.Nv, conditions)
    velocity = thermionic_contact_velocity(conditions, carriers)
    # v * N * q = A* T^2 with A* = 120.17 m*
    expected = FREE_ELECTRON_RICHARDSON_A_CM2K2 * np.array([0.3, 0.6]) * T ** 2 / (1.602176634e-19 * carriers.N)
    assert np.allclose(velocity, expected, rtol=1e-12)
    # a given Richardson constant replaces A* of the band electrons only
    conditions.schottky_richardson_A_cm2K2 = 40.0
    velocity = thermionic_contact_velocity(conditions, carriers)
    assert velocity[0] == pytest.approx(40.0 * T ** 2 / (1.602176634e-19 * carriers.N[0]))
    assert velocity[1] == pytest.approx(expected[1])


def test_contact_is_robin_with_the_richardson_velocity():
    conditions, defects, rxns, model = _ab()
    bc = surface_bc(model, conditions, defects, 'left', 0.24)
    carriers = np.asarray(model.icar)
    assert np.all(bc.type[carriers] == 2)
    assert np.all(bc.image_force_charge[carriers] == model.q[carriers])
    assert bc.image_force_coefficient_eV == pytest.approx(image_force_coefficient_eV(conditions))
    plain = surface_bc(model, _ab(False)[0], defects, 'left', 0.24)
    assert np.all(plain.type[carriers] == 1)
    assert np.array_equal(plain.c, bc.c)
    # the ohmic right contact is unchanged
    right = surface_bc(model, conditions, defects, 'right', 0.24)
    assert np.all(right.type[carriers] == 1)
    assert np.all(right.image_force_charge == 0)


def _problem(conditions, defects, model, J=7):
    mesh = mesh_from_nodes(Struct(), np.linspace(0, 1e-5, J))
    mesh.symmetric = False
    bcL = surface_bc(model, conditions, defects, 'left', 0.24)
    bcR = surface_bc(model, conditions, defects, 'right', 0.24)
    ts = Struct(a0=1.5, dt=1e-9, H=-1e15 * np.ones((model.Ns, J)), HD=0.0, noscale=True)
    return mesh, bcL, bcR, ts


@pytest.mark.parametrize('phi_scale', [30.0, -30.0])
def test_jacobian_matches_finite_differences(phi_scale):
    conditions, defects, rxns, model = _ab()
    J = 7
    mesh, bcL, bcR, ts = _problem(conditions, defects, model, J)
    rng = np.random.default_rng(3)
    c = np.exp(rng.uniform(np.log(1e10), np.log(1e18), (model.Ns, J)))
    phi = np.linspace(0, phi_scale, J) + rng.normal(0, 1, J)
    Y = np.vstack([phi, np.log(c + conditions.solver.c_shift)])
    y = np.append(Y.ravel(order='F'), 0.3)
    jacobian = assemble(y, model, conditions, mesh, bcL, bcR, ts, True)[1].toarray()
    reference = np.zeros_like(jacobian)
    for k in range(y.size):
        step = 1e-6 * max(1, abs(y[k]))
        y_plus = y.copy()
        y_minus = y.copy()
        y_plus[k] += step
        y_minus[k] -= step
        reference[:, k] = (assemble(y_plus, model, conditions, mesh, bcL, bcR, ts, False)[0] -
                           assemble(y_minus, model, conditions, mesh, bcL, bcR, ts, False)[0]) / (2 * step)
    scale = np.maximum(np.abs(reference).max(axis=1, keepdims=True), 1e-300)
    assert np.max(np.abs(jacobian - reference) / scale) < 1e-4


def test_lowering_raises_the_emission_only_in_its_field_direction():
    conditions, defects, rxns, model = _ab()
    J = 7
    mesh, bcL, bcR, ts = _problem(conditions, defects, model, J)
    kT = conditions.kB * conditions.T_anneal
    hole = int(np.flatnonzero((model.carrier >= 0) & (model.q > 0))[0])
    electron = int(np.flatnonzero((model.carrier >= 0) & (model.q < 0))[0])
    c = np.full((model.Ns, J), 1e12)
    for sign in (1.0, -1.0):
        # psi rising into the wafer by 1e6 V/cm (sign 1): a barrier maximum for
        # the electrons at the metal, none for the holes
        phi = sign * 1e6 * mesh.x / kT
        Y = np.vstack([phi, np.log(c + conditions.solver.c_shift)])
        y = np.append(Y.ravel(order='F'), 0.0)
        F, _, aux = assemble(y, model, conditions, mesh, bcL, bcR, ts, False)
        rows = 1 + np.arange(model.Ns)
        flux_in = aux.Fin_L
        robin = F[rows] - flux_in
        lowering = image_force_coefficient_eV(conditions) * np.sqrt(1e6) / kT
        expected_electron = bcL.v[electron] * (1e12 - bcL.c[electron]) * (np.exp(lowering) if sign > 0 else 1)
        expected_hole = bcL.v[hole] * (1e12 - bcL.c[hole]) * (np.exp(lowering) if sign < 0 else 1)
        assert robin[electron] == pytest.approx(expected_electron, rel=1e-4)
        assert robin[hole] == pytest.approx(expected_hole, rel=1e-4)


def test_no_current_at_equilibrium():
    """At the surface-equilibrium densities the contact carries no current,
    whatever the field and its lowering."""
    conditions, defects, rxns, model = _ab()
    J = 7
    mesh, bcL, bcR, ts = _problem(conditions, defects, model, J)
    kT = conditions.kB * conditions.T_anneal
    carriers = np.asarray(model.icar)
    c = np.full((model.Ns, J), 1e12)
    c[carriers, 0] = bcL.c[carriers]
    for field in (1e7, -1e7, 0.0):
        phi = field * mesh.x / kT
        Y = np.vstack([phi, np.log(c + conditions.solver.c_shift)])
        y = np.append(Y.ravel(order='F'), 0.0)
        F, _, aux = assemble(y, model, conditions, mesh, bcL, bcR, ts, False)
        robin = F[1 + carriers] - aux.Fin_L[carriers]
        assert np.all(np.abs(robin) <= 1e-12 * bcL.v[carriers] * bcL.c[carriers] * 1e8)


def test_checker_messages():
    conditions = _ab()[0]
    report = check_conditions(conditions)
    assert not report.errors
    bad = copy.deepcopy(conditions)
    bad.carrier_surface_velocity_left_cm_s = np.array([1e7, np.nan])
    report = check_conditions(bad)
    assert any('gives the band carrier e^{-} a velocity at the Schottky contact (left)' in m for m in report.errors)
    bad = copy.deepcopy(conditions)
    del bad['schottky_ifl_eps_r']
    report = check_conditions(bad)
    assert any('needs conditions.schottky_ifl_eps_r' in m for m in report.errors)
    bad = copy.deepcopy(conditions)
    bad.carrier_mstar_th = np.array([0.3, np.nan])
    report = check_conditions(bad)
    assert any('thermal mass carrier_mstar_th of the band carrier h^{+}' in m for m in report.errors)
    off = copy.deepcopy(conditions)
    off.schottky_richardson_A_cm2K2 = 80.0
    report = check_conditions(off)
    assert any('differs by' in m for m in report.warnings)
    off = copy.deepcopy(conditions)
    off.schottky_thermionic_emission_contact = False
    off.carrier_surface_velocity_left_cm_s = np.array([1e7, 10.0])
    report = check_conditions(off)
    assert not report.errors
    assert any('given by hand' in m for m in report.notes)
    ohmic = copy.deepcopy(conditions)
    ohmic.EFs_ref = ['bulk', 'bulk']
    report = check_conditions(ohmic)
    assert any('has no effect' in m for m in report.warnings)


def test_switch_per_contact():
    """A [left, right] pair sets the switch at each contact on its own."""
    conditions, defects, rxns, model = _ab()
    carriers = np.asarray(model.icar)
    both = surface_bc(model, conditions, defects, 'left', 0.24)
    left_only = copy.deepcopy(conditions)
    left_only.schottky_thermionic_emission_contact = [True, False]
    bc = surface_bc(model, left_only, defects, 'left', 0.24)
    for field in ('type', 'c', 'v', 'image_force_charge'):
        assert np.array_equal(bc[field], both[field])
    assert not check_conditions(left_only).errors
    right_only = copy.deepcopy(conditions)
    right_only.schottky_thermionic_emission_contact = [False, True]
    bc = surface_bc(model, right_only, defects, 'left', 0.24)
    assert np.all(bc.type[carriers] == 1)
    report = check_conditions(right_only)
    assert any('on at the right contact, which is not a Schottky contact' in m for m in report.warnings)
    bad = copy.deepcopy(conditions)
    bad.schottky_thermionic_emission_contact = [True, False, True]
    assert any('[left, right] pair' in m for m in check_conditions(bad).errors)


def test_lowering_stays_finite_when_the_field_pushes_into_the_metal():
    """A field above ~1e8 V/cm that pushes the electron into the metal (a pile
    of mobile donors at a blocking contact) made F+ = (F + sqrt(F^2 + F0^2))/2
    cancel to 0, so d ln(factor)/dF was 0/0: the v18 run of the ion-strike
    study stalled on the NaN Jacobian.  F+ is now F0^2/(2 (root - F)) for
    F < 0.  MATLAB: examples/E38_image_potential.m (e)."""
    bc = Struct(image_force_charge=np.array([-1.0, 0.0]), image_force_coefficient_eV=0.0012)
    kT = 0.025852
    h_cm = 1e-7
    scale = bc.image_force_coefficient_eV / kT
    for x in (-1e5, -1e3, -10.0):
        factor, d_inner, d_surface = image_force_factor(bc, 0.0, x, h_cm, kT)
        assert np.all(np.isfinite(factor)) and np.all(np.isfinite(d_inner)) and np.all(np.isfinite(d_surface))
        field = kT * x / h_cm                                         # V/cm, < 0
        # far from the floor: ln(factor) = scale/(2 sqrt|F|), d/dF = scale/(4 |F|^1.5)
        assert abs(np.log(factor[0]) / (scale / (2 * np.sqrt(-field))) - 1) < 1e-6
        assert abs(d_inner[0] / (scale / (4 * (-field) ** 1.5) * kT / h_cm) - 1) < 1e-6
        assert d_surface[0] == -d_inner[0]
        assert factor[1] == 1.0 and d_inner[1] == 0.0
    # where the former formula kept its digits (a field that lowers the
    # barrier, or one of a few V/cm) the values are the same
    for x in (-1e-4, -1e-6, 0.0, 1e-6, 3.0):
        factor, d_inner, _ = image_force_factor(bc, 0.0, x, h_cm, kT)
        field = kT * x / h_cm
        root = np.sqrt(field ** 2 + 1.0)
        former = 0.5 * (field + root)
        assert abs(factor[0] - np.exp(scale * np.sqrt(former))) < 1e-12
        expected = scale * 0.25 * (1 + field / root) / np.sqrt(former) * kT / h_cm
        assert abs(d_inner[0] / expected - 1) < 1e-11
    # MATLAB D3RP_image_force_factor.m gives the same
    factor, d_inner, _ = image_force_factor(bc, 0.0, -1e3, h_cm, kT)
    assert abs(factor[0] - 1.0000014434785776) < 1e-15
    assert abs(d_inner[0] / 7.217387678510747e-10 - 1) < 1e-13
