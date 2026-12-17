"""SRH capture cross sections by the Coulomb sign of the center
(rxns_default_sigma with gen.capture_sigma_attractive_cm2,
capture_sigma_neutral_cm2, capture_sigma_repulsive_cm2; MATLAB
core/rxns_default_sigma.m, examples/E33_capture_sigma_by_charge.m): off by
default, one value each whatever |q|, all three or none, and rxns_generate
gives every SRH reaction the value of its Coulomb sign."""
import warnings

import numpy as np
import pytest

from pykroger.d3rp import hypothetical_ab
from pykroger.kinetics.rxns import rxns_default_sigma, rxns_generate
from pykroger.struct import Struct

VALUES = Struct(capture_sigma_attractive_cm2=1e-15, capture_sigma_neutral_cm2=1e-15, capture_sigma_repulsive_cm2=1e-18)
CHARGES = np.array([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0])


def test_placeholders_unchanged_without_the_values():
    sigma_n, sigma_p = rxns_default_sigma(CHARGES)
    assert list(sigma_n) == [1e-17 * 100.0 ** -2, 1e-17 * 100.0 ** -1, 1e-17, 1e-15, 1e-14, 1e-14, 1e-14]
    assert list(sigma_p) == list(sigma_n[::-1])
    assert rxns_default_sigma(CHARGES, Struct(B_rad=1e-11))[0].tolist() == sigma_n.tolist()


def test_values_by_coulomb_sign():
    gen = Struct(capture_sigma_attractive_cm2=2e-15, capture_sigma_neutral_cm2=1e-15, capture_sigma_repulsive_cm2=1e-18)
    sigma_n, sigma_p = rxns_default_sigma(CHARGES, gen)
    assert sigma_n.tolist() == [1e-18, 1e-18, 1e-18, 1e-15, 2e-15, 2e-15, 2e-15]
    assert sigma_p.tolist() == [2e-15, 2e-15, 2e-15, 1e-15, 1e-18, 1e-18, 1e-18]
    assert rxns_default_sigma(1.0, gen) == (2e-15, 1e-18)


def test_all_three_or_none():
    with pytest.raises(ValueError, match='give all three'):
        rxns_default_sigma(CHARGES, Struct(capture_sigma_repulsive_cm2=1e-18))
    with pytest.raises(ValueError, match='one number >= 0'):
        rxns_default_sigma(CHARGES, Struct(VALUES, capture_sigma_neutral_cm2=-1.0))


def test_rxns_generate_uses_the_coulomb_sign():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        parameters = hypothetical_ab.default_parameters()
        conditions, defects, _ = hypothetical_ab.setup(parameters)
    gen = Struct(nu0_attempt=1e13, r_capture_cm=0.5e-7, coulomb_flag=1, complex_dissociation_flag='DetailedBalance',
                 frenkel_flag='On', B_rad=1e-10, relax_Ea=0.5, interband_k0=1e13, polaron_nu0=1e13,
                 polaron_E_trap=[np.nan, np.nan], polaron_sigma=[np.nan, np.nan])
    plain = rxns_generate(defects, conditions, gen)
    rule = rxns_generate(defects, conditions, Struct(gen, capture_sigma_attractive_cm2=3e-15,
                                                     capture_sigma_neutral_cm2=1e-15, capture_sigma_repulsive_cm2=1e-18))
    names = list(defects.cs_names)
    checked = 0
    for k, category in enumerate(rule.category):
        assert rule.name[k] == plain.name[k]
        if category not in ('SRH_e', 'SRH_h'):
            assert rule.sigma[k] == plain.sigma[k] or (np.isnan(rule.sigma[k]) and np.isnan(plain.sigma[k]))
            continue
        carrier_charge = -1 if category == 'SRH_e' else 1
        defect = [name for name in rule.reac[k] if name not in ('e^{-}', 'h^{+}')][0]
        defect_charge = int(defects.cs_q[names.index(defect)])
        product = carrier_charge * defect_charge
        expected = 1e-18 if product > 0 else (3e-15 if product < 0 else 1e-15)
        assert rule.sigma[k] == expected
        checked += 1
    assert checked == 4
