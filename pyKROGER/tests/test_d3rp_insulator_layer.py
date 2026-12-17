"""Insulator layers (conditions.layers insulator_flag): the MOS capacitor."""
import contextlib
import copy
import io

import numpy as np
import pytest
from scipy.optimize import brentq

from pykroger import D3RP1D_TD
from pykroger.d3rp import hypothetical_ab
from pykroger.d3rp.layers import insulator_nodes

NA = 1e17
TOX_NM = 10.0
EPS_OX = 3.9
OFFSET = 3.15


def quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


@pytest.fixture(scope='module')
def mos():
    parameters = hypothetical_ab.default_parameters()
    parameters.band_gap_eV = 0.66
    parameters.acceptor_total_cm3 = 1e5
    parameters.donor_total_cm3 = 1e5
    parameters.donor_mobility_cm2_Vs = 0.0
    parameters.right_donor_concentration_cm3 = 1e5
    conditions, defects, rxns = quiet(hypothetical_ab.setup, parameters)
    del conditions['thickness_um']
    conditions.electron_affinity_eV = 4.05
    conditions.layers = [dict(name='oxide', thickness_um=TOX_NM * 1e-3, electron_affinity_eV=4.05 - OFFSET,
                              band_gap_eV=9.0, eps_r=EPS_OX, insulator_flag='On'),
                         dict(name='p', thickness_um=0.6, acceptor_density_cm3=NA)]
    conditions.EFs_ref = ['Ec', 'bulk']
    conditions.EFs_left_eV = OFFSET
    conditions.carrier_vsat_cm_s = [np.nan, np.nan]
    conditions.carrier_vsat_beta = [np.nan, np.nan]
    conditions.bias_series_resistance_ohm = 0.0
    conditions.device_area_cm2 = 1.0
    conditions.steady_state = True
    conditions.mesh_h0_nm = 0.05
    conditions.mesh_hmax_um = 0.01
    conditions.bias_times_s = [0.0]
    conditions.t_out = [1e-9, 1e-6]
    return parameters, conditions, defects, rxns


def _run(conditions, defects, rxns, voltage, oxide_charge=0.0):
    run = copy.deepcopy(conditions)
    run.bias_voltages_V = [voltage]
    run.layers[0]['donor_density_cm3'] = oxide_charge
    result = quiet(D3RP1D_TD, run, defects, rxns, accept_warnings=True)
    profile = result.prof[-1]
    x_cm = profile.x_um * 1e-4
    surface = int(np.argmin(np.abs(x_cm - TOX_NM * 1e-7)))
    C = profile.C if profile.C.shape[0] == x_cm.size else profile.C.T
    return result, profile.psi[surface] - profile.psi[-1], C, surface


def test_nodes_and_faces(mos):
    _, conditions, _, _ = mos
    x = np.array([0.0, 0.5e-6, 1e-6, 1.5e-6, 2e-6])
    layout = insulator_nodes(conditions, x)
    assert layout.nodes.tolist() == [True, True, True, False, False]
    assert layout.faces.tolist() == [True, True, True, False]
    plain = copy.deepcopy(conditions)
    plain.layers[0]['insulator_flag'] = 'Off'
    assert insulator_nodes(plain, x) is None


def test_insulator_holds_no_defects(mos):
    _, conditions, defects, rxns = mos
    bad = copy.deepcopy(conditions)
    bad.bias_voltages_V = [0.0]
    bad.layers[0]['fixed_element_concs'] = [1e10, 1e10]
    with pytest.raises(ValueError, match='insulator'):
        quiet(D3RP1D_TD, bad, defects, rxns, accept_warnings=True)


def test_surface_potential_against_the_exact_relation(mos):
    parameters, conditions, defects, rxns = mos
    kT = conditions.kB * 300
    q = conditions.q
    eps_s = conditions.eps_r * conditions.eps0
    C_ox = EPS_OX * conditions.eps0 / (TOX_NM * 1e-7)
    for voltage, tolerance in ((0.0, 2e-4), (-2.0, 2e-3), (2.0, 3e-3)):
        result, psi_s, C, surface = _run(conditions, defects, rxns, voltage)
        assert all(check.status in ('pass', 'info') for check in result.checks)
        # the oxide holds no species
        assert np.all(C[:surface] == 0.0)
        n0, p0 = C[-1, 0], C[-1, 1]
        V_fb = -kT * np.log(parameters.Nc_cm3 / n0)

        def gate_voltage(psi):
            F = np.sqrt((np.exp(-psi / kT) + psi / kT - 1) + (n0 / p0) * (np.exp(psi / kT) - psi / kT - 1))
            return V_fb + psi + np.sign(psi) * np.sqrt(2 * eps_s * kT * q * p0) * F / C_ox

        exact = brentq(lambda psi: gate_voltage(psi) - voltage, -3, 3)
        assert abs(psi_s - exact) < tolerance


def test_oxide_charge_shifts_the_flat_band_voltage(mos):
    _, conditions, defects, rxns = mos
    oxide_charge = 1e18
    shift = -conditions.q * oxide_charge * (TOX_NM * 1e-7) ** 2 / (2 * EPS_OX * conditions.eps0)
    for voltage in (0.0, 1.0):
        charged = _run(conditions, defects, rxns, voltage, oxide_charge)[1]
        plain = _run(conditions, defects, rxns, voltage - shift)[1]
        assert abs(charged - plain) < 1e-10
