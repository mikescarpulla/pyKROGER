"""Position-dependent bands of a layered wafer (pykroger.d3rp.layer_bands):
an abrupt p/n heterojunction against the Anderson model, a graded layer,
the thermionic option at a spike, and the features that refuse a band
profile.  MATLAB: D3RP/D3RP_band_profile.m and the files it names."""

import contextlib
import copy
import io

import numpy as np
import pytest

from pykroger import D3RP1D_TD
from pykroger.d3rp import hypothetical_ab

NA = 1e17
ND = 1e16
CHI = 4.0


def _quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


@pytest.fixture(scope='module')
def material():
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
    conditions.t_out = [1e-9, 1e-6]
    return parameters, conditions, defects, rxns


def _junction(material, n_layer, voltage=0.0, accept_warnings=False, **options):
    parameters, base, defects, rxns = material
    conditions = copy.deepcopy(base)
    conditions.electron_affinity_eV = CHI
    conditions.layers = [dict(name='p', thickness_um=1.0, acceptor_density_cm3=NA),
                         dict(name='n', thickness_um=2.0, donor_density_cm3=ND, **n_layer)]
    conditions.bias_voltages_V = [voltage]
    for name, value in options.items():
        conditions[name] = value
    return _quiet(D3RP1D_TD, conditions, defects, rxns, accept_warnings=accept_warnings)


def _failed_checks(result):
    return [row.name for row in result.checks if row.status == 'fail']


def test_heterojunction_matches_anderson(material):
    parameters, base, _defects, _rxns = material
    dchi, dEg, eps2, Nc2 = 0.1, 0.2, 12.0, 2 * parameters.Nc_cm3
    result = _junction(material, dict(electron_affinity_eV=CHI + dchi, band_gap_eV=parameters.band_gap_eV + dEg,
                                      eps_r=eps2, Nc_cm3=Nc2))
    assert _failed_checks(result) == []
    P = result.prof[-1]
    # equilibrium across the band offsets: flat quasi-Fermi levels wherever
    # the carrier density is resolved (well above the concentration floor)
    for level, density in ((P.EFn, P.C[:, 0]), (P.EFp, P.C[:, 1])):
        resolved = density > 1.0
        assert np.ptp(level[resolved]) < 1e-9
    kT = base.kB * 300
    # built-in voltage from the bulk Fermi levels of the two layers
    EF_p = -(CHI + parameters.band_gap_eV) + kT * np.log(parameters.Nv_cm3 / NA)
    EF_n = -(CHI + dchi) - kT * np.log(Nc2 / ND)
    Vbi = EF_n - EF_p
    assert abs((P.psi[-1] - P.psi[0]) - Vbi) < 1e-9
    # depletion approximation with the kBT correction of each side
    eps1 = base.eps_r
    fraction_p = eps2 * ND / (eps1 * NA + eps2 * ND)
    interface = int(np.argmin(np.abs(P.x_um - 1.0)))
    bending_p = P.psi[interface] - P.psi[0]
    assert abs(bending_p - ((Vbi - 2 * kT) * fraction_p + kT)) < 2e-3
    # conduction band offset dEc = -dchi just past the interface node (plus the
    # potential drop over one small cell)
    step = P.EC[interface + 1] - P.EC[interface]
    assert abs(step + dchi) < 0.02
    # the local gap of each layer
    assert np.allclose((P.EC - P.EV)[:interface + 1], parameters.band_gap_eV)
    assert np.allclose((P.EC - P.EV)[interface + 1:], parameters.band_gap_eV + dEg)


def test_band_fields_equal_to_the_material_change_nothing(material):
    parameters, base, _defects, _rxns = material
    plain = _junction(material, dict())
    same = _junction(material, dict(eps_r=base.eps_r, band_gap_eV=parameters.band_gap_eV, electron_affinity_eV=CHI))
    assert np.max(np.abs(plain.prof[-1].psi - same.prof[-1].psi)) < 1e-12
    # the trace species differ at the concentration floor only (a minority
    # charge state of ~1 cm^-3 under a total of 1e5 cm^-3)
    resolved = plain.prof[-1].C > 1.0
    assert np.allclose(plain.prof[-1].C[resolved], same.prof[-1].C[resolved], rtol=1e-5, atol=0)


def test_graded_layer_gap_is_linear_in_depth(material):
    parameters, _base, _defects, _rxns = material
    front, back = parameters.band_gap_eV, parameters.band_gap_eV + 0.4
    result = _junction(material, dict(band_gap_eV=[front, back]))
    assert _failed_checks(result) == []
    P = result.prof[-1]
    inside = P.x_um > 1.0 + 1e-9
    expected = front + (P.x_um[inside] - 1.0) / 2.0 * (back - front)
    assert np.allclose((P.EC - P.EV)[inside], expected, atol=1e-12)


def test_thermionic_option_keeps_equilibrium_and_limits_a_spike(material):
    parameters, _base, _defects, _rxns = material
    spike = dict(electron_affinity_eV=CHI - 0.3, band_gap_eV=parameters.band_gap_eV + 0.4, eps_r=12.0,
                 Nc_cm3=2 * parameters.Nc_cm3)
    off = _junction(material, spike)
    on = _junction(material, spike, heterojunction_thermionic_flag='On')
    assert np.max(np.abs(off.prof[-1].psi - on.prof[-1].psi)) < 1e-12
    off_forward = _junction(material, spike, 1.3)
    on_forward = _junction(material, spike, 1.3, heterojunction_thermionic_flag='On')
    assert _failed_checks(on_forward) == []
    current_off = abs(off_forward.currents.J_total[-1])
    current_on = abs(on_forward.currents.J_total[-1])
    assert 0 < current_on < 0.5 * current_off


def test_interface_reactions_follow_the_band_profile(material):
    # interface states and interface reactions follow the bands of their node
    # (tests of d3rp.interface_files and test_d3rp_layer_boundary_interfaces);
    # here they run on a band profile (as a transient: the steady state of
    # this junction with interface reactions is slow to reach by
    # pseudo-transient time integration, as without a band profile)
    _parameters, _base, _defects, rxns = material
    entry = dict(name='donor interface', location='left', reservoir='metal',
                 sites=[dict(name='D_site', density_cm2=1e12)],
                 sheet_species=[dict(name='D^{+1}', charge=1, site='D_site', standard_energy_eV=0.0),
                                dict(name='D^{0}', charge=0, site='D_site', standard_energy_eV=1.5)],
                 reactions=[dict(name='e capture', reactant_names=['D^{+1}@sheet', 'e^{-}@face'],
                                 product_names=['D^{0}@sheet'], rate_type='SRH', k0=1e-15)])
    result = _junction(material, dict(band_gap_eV=2.2), accept_warnings=True, interfaces=[entry],
                       steady_state=False)
    assert np.all(np.isfinite(result.prof[-1].psi))


def test_affinity_needs_the_material_affinity(material):
    parameters, base, defects, rxns = material
    conditions = copy.deepcopy(base)
    conditions.layers = [dict(name='p', thickness_um=1.0, acceptor_density_cm3=NA),
                         dict(name='n', thickness_um=2.0, donor_density_cm3=ND, electron_affinity_eV=4.1)]
    conditions.bias_voltages_V = [0.0]
    with pytest.raises(ValueError, match='electron_affinity_eV'):
        _quiet(D3RP1D_TD, conditions, defects, rxns)
