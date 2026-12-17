"""Band-to-band tunneling (d3rp.band_to_band_tunneling): the local Hurkx model."""
import contextlib
import copy
import io

import numpy as np
import pytest
from scipy.integrate import quad

from pykroger import D3RP1D_TD
from pykroger.d3rp import hypothetical_ab
from pykroger.d3rp.band_to_band_tunneling import band_to_band_tunneling_rate

N = 1e18
PREFACTOR = 1e12
FIELD = 1e7
POWER = 2.0
Q = 1.602176634e-19


def quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def _junction():
    parameters = hypothetical_ab.default_parameters()
    parameters.band_gap_eV = 1.0
    parameters.acceptor_total_cm3 = 1e5
    parameters.donor_total_cm3 = 1e5
    parameters.donor_mobility_cm2_Vs = 0.0
    parameters.right_donor_concentration_cm3 = 1e5
    conditions, defects, rxns = quiet(hypothetical_ab.setup, parameters)
    del conditions['thickness_um']
    conditions.layers = [dict(name='p', thickness_um=0.5, acceptor_density_cm3=N),
                         dict(name='n', thickness_um=0.5, donor_density_cm3=N)]
    conditions.EFs_ref = ['bulk', 'bulk']
    conditions.carrier_vsat_cm_s = [np.nan, np.nan]
    conditions.carrier_vsat_beta = [np.nan, np.nan]
    conditions.bias_series_resistance_ohm = 0.0
    conditions.device_area_cm2 = 1.0
    conditions.steady_state = True
    conditions.mesh_hmax_um = 0.005
    conditions.bias_times_s = [0.0]
    conditions.t_out = [1e-9, 1e-6]
    return parameters, conditions, defects, rxns


def _run(conditions, defects, rxns, voltage, on):
    run = copy.deepcopy(conditions)
    run.bias_voltages_V = [voltage]
    if on:
        run.band_to_band_tunneling_prefactor = PREFACTOR
        run.band_to_band_tunneling_field_V_cm = FIELD
        run.band_to_band_tunneling_power = POWER
    return quiet(D3RP1D_TD, run, defects, rxns, accept_warnings=True)


@pytest.fixture(scope='module')
def junction():
    return _junction()


def test_off_by_default_and_zero_prefactor(junction):
    _, conditions, defects, rxns = junction
    plain = _run(conditions, defects, rxns, -3.0, False)
    zero = copy.deepcopy(conditions)
    zero.band_to_band_tunneling_prefactor = 0.0
    zero_result = _run(zero, defects, rxns, -3.0, False)
    assert np.max(np.abs(plain.prof[-1].psi - zero_result.prof[-1].psi)) == 0.0
    assert plain.currents.J_total[-1] == zero_result.currents.J_total[-1]


def test_equilibrium_unchanged(junction):
    _, conditions, defects, rxns = junction
    plain = _run(conditions, defects, rxns, 0.0, False)
    on = _run(conditions, defects, rxns, 0.0, True)
    assert np.max(np.abs(plain.prof[-1].psi - on.prof[-1].psi)) < 1e-12
    assert abs(on.currents.J_total[-1]) < 1e-9


def test_reverse_current_is_the_tunneling_generation(junction):
    parameters, conditions, defects, rxns = junction
    kT = conditions.kB * 300
    eps = conditions.eps_r * conditions.eps0
    built_in = parameters.band_gap_eV - kT * np.log(parameters.Nc_cm3 / N) - kT * np.log(parameters.Nv_cm3 / N)
    for voltage in (-3.0, -5.0):
        on = _run(conditions, defects, rxns, voltage, True)
        P = on.prof[-1]
        J = on.currents.J_total[-1]
        # the solver's own rate, summed over the control volumes
        x_cm = P.x_um * 1e-4
        volume = np.diff(np.concatenate([[x_cm[0]], 0.5 * (x_cm[1:] + x_cm[:-1]), [x_cm[-1]]]))
        setup = dict(electron=0, hole=1, prefactor=PREFACTOR, field_V_cm=FIELD, power=POWER)
        from pykroger.struct import Struct
        ni2 = parameters.Nc_cm3 * parameters.Nv_cm3 * np.exp(-parameters.band_gap_eV / kT)
        U = band_to_band_tunneling_rate(Struct(setup), P.psi / kT, x_cm, P.C.T, np.full(x_cm.size, ni2), kT)[0]
        assert np.isclose(J, Q * np.sum(U * volume), rtol=2e-3)
        # depletion approximation: q eps (1/NA + 1/ND) int_0^Fmax A F^sigma exp(-F0/F) dF
        Fmax = np.sqrt(2 * Q * (N / 2) * (built_in - voltage - 2 * kT) / eps)
        closed = eps * (2 / N) * quad(lambda F: PREFACTOR * F ** POWER * np.exp(-FIELD / F), 1.0, Fmax, limit=200)[0]
        assert abs(abs(J) / closed - 1) < 0.03


def test_inputs_checked(junction):
    _, conditions, defects, rxns = junction
    bad = copy.deepcopy(conditions)
    bad.bias_voltages_V = [-1.0]
    bad.band_to_band_tunneling_prefactor = PREFACTOR
    with pytest.raises(ValueError, match='band_to_band_tunneling_field_V_cm'):
        quiet(D3RP1D_TD, bad, defects, rxns, accept_warnings=True)
