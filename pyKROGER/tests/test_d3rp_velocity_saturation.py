"""Velocity saturation of the carriers (pykroger.d3rp.velocity_saturation;
MATLAB D3RP/D3RP_velocity_saturation.m)."""

import contextlib
import copy
import io

import numpy as np
import pytest

from pykroger.d3rp import hypothetical_ab
from pykroger.d3rp.assemble import assemble
from pykroger.d3rp.geometry import mesh_from_nodes, surface_bc
from pykroger.d3rp.site_exclusion import site_exclusion_setup
from pykroger.d3rp.velocity_saturation import caughey_thomas_factor, face_mobility_factor, velocity_saturation_inputs
from pykroger.kinetics import kinetic_network
from pykroger.struct import Struct


def _quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def _ab_model(vsat=(1e7, 5e6), beta=(2.0, 1.0)):
    conditions, defects, rxns = _quiet(hypothetical_ab.setup)
    if vsat is not None:
        conditions.carrier_vsat_cm_s = np.array(vsat, dtype=float)
        conditions.carrier_vsat_beta = np.array(beta, dtype=float)
    model = kinetic_network(defects, conditions, conditions.T_anneal, rxns)
    model.site_exclusion = site_exclusion_setup(model, conditions, defects)
    return conditions, defects, rxns, model


def _state(model, conditions, J, seed=2):
    rng = np.random.default_rng(seed)
    c = np.exp(rng.uniform(np.log(1e10), np.log(1e18), (model.Ns, J)))
    Y = np.vstack([rng.normal(0, 30, J), np.log(c + conditions.solver.c_shift)])
    return np.append(Y.ravel(order='F'), 0.3)


def _problem(conditions, defects, model, J=7):
    mesh = mesh_from_nodes(Struct(), np.linspace(0, 1e-5, J))
    mesh.symmetric = False
    bcL = surface_bc(model, conditions, defects, 'left', 0.24)
    bcR = surface_bc(model, conditions, defects, 'right', 0.24)
    ts = Struct(a0=1.5, dt=1e-9, H=-1e15 * np.ones((model.Ns, J)), HD=0.0, noscale=True)
    return mesh, bcL, bcR, ts


def test_caughey_thomas_limits():
    mobility, vsat = 150.0, 1e7
    for beta in (1.0, 2.0):
        low = caughey_thomas_factor(mobility, 1.0, vsat, beta)
        assert low == pytest.approx(1.0, abs=1e-4)
        field = 1e12
        velocity = mobility * field * caughey_thomas_factor(mobility, field, vsat, beta)
        assert velocity == pytest.approx(vsat, rel=1e-5)
        # at mu0*E = v_sat the factor is 2^(-1/beta)
        assert caughey_thomas_factor(mobility, vsat / mobility, vsat, beta) == pytest.approx(2 ** (-1 / beta))


def test_jacobian_matches_finite_differences():
    conditions, defects, rxns, model = _ab_model()
    J = 7
    mesh, bcL, bcR, ts = _problem(conditions, defects, model, J)
    y = _state(model, conditions, J)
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


def test_saturation_lowers_the_carrier_flux_only():
    conditions, defects, rxns, model = _ab_model()
    plain_conditions = _quiet(hypothetical_ab.setup)[0]
    J = 7
    mesh, bcL, bcR, ts = _problem(conditions, defects, model, J)
    y = _state(model, conditions, J)
    flux = assemble(y, model, conditions, mesh, bcL, bcR, ts, False)[2].Flux
    flux_plain = assemble(y, model, plain_conditions, mesh, bcL, bcR, ts, False)[2].Flux
    icar = np.asarray(model.icar)
    others = np.setdiff1d(np.arange(model.Ns), icar)
    assert np.array_equal(flux[others], flux_plain[others])
    assert np.all(np.abs(flux[icar]) <= np.abs(flux_plain[icar]) * (1 + 1e-12))
    assert np.any(np.abs(flux[icar]) < 0.5 * np.abs(flux_plain[icar]))


def test_no_inputs_or_no_finite_vsat_change_nothing():
    conditions, defects, rxns, model = _ab_model(vsat=None)
    assert velocity_saturation_inputs(conditions, model) is None
    conditions.carrier_vsat_cm_s = np.array([np.nan, np.inf])
    assert velocity_saturation_inputs(conditions, model) is None


def test_bad_inputs_are_refused():
    conditions, defects, rxns, model = _ab_model()
    bad = copy.deepcopy(conditions)
    bad.carrier_vsat_beta = np.array([0.5, 1.0])
    with pytest.raises(ValueError, match='>= 1'):
        velocity_saturation_inputs(bad, model)
    bad = copy.deepcopy(conditions)
    bad.carrier_vsat_cm_s = np.array([1e7])
    with pytest.raises(ValueError, match='one entry per carrier'):
        velocity_saturation_inputs(bad, model)


def test_high_field_drift_velocity_tends_to_vsat():
    conditions, defects, rxns, model = _ab_model(vsat=(1e7, 1e7), beta=(2.0, 2.0))
    saturation = velocity_saturation_inputs(conditions, model)
    kT = conditions.kB * conditions.T_anneal
    h = np.array([1e-6])
    dphi = np.array([1e9 * h[0] / kT])   # a field of 1e9 V/cm
    factor = face_mobility_factor(saturation, dphi, h, kT)[0]
    velocity = saturation.mobility * 1e9 * factor[:, 0]
    assert np.allclose(velocity, saturation.vsat, rtol=1e-4)


def test_biased_run_with_saturation_converges_and_checks_pass():
    from pykroger.d3rp.run import D3RP1D
    from pykroger.d3rp.time_dependent import D3RP1D_TD
    conditions, defects, rxns = _quiet(hypothetical_ab.setup)
    start = _quiet(D3RP1D, conditions, defects, rxns, accept_warnings=True)
    currents = {}
    for name, vsat in (('constant', None), ('saturated', (1e5, 1e5))):
        run = copy.deepcopy(conditions)
        if vsat is not None:
            run.carrier_vsat_cm_s = np.array(vsat)
            run.carrier_vsat_beta = np.array([2.0, 2.0])
        run.bias_times_s = [0, 1e-9, 1e-6]
        run.bias_voltages_V = [0, 2.0, 2.0]
        run.bias_series_resistance_ohm = 0.0
        run.device_area_cm2 = 1.0
        run.t_out = [1e-9, 1e-7, 1e-6]
        result = _quiet(D3RP1D_TD, run, defects, rxns, start, accept_warnings=True)
        statuses = {row.name: row.status for row in result.checks}
        assert 'fail' not in statuses.values(), (name, statuses)
        currents[name] = abs(float(np.ravel(result.currents.J_total)[-1]))
    assert currents['saturated'] < currents['constant']
