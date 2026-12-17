"""Auger recombination from the generation fields auger_Cn_cm6_s and auger_Cp_cm6_s."""
import warnings

import numpy as np

from pykroger.struct import Struct
from pykroger.d3rp import hypothetical_ab
from pykroger.kinetics.rxns import rxns_generate, rxns_finalize
from pykroger.kinetics.network import kinetic_network, kinetic_reaction_rates

GENERATION = dict(nu0_attempt=1e13, r_capture_cm=0.5e-7, coulomb_flag=1, complex_dissociation_flag='DetailedBalance',
                  frenkel_flag='On', B_rad=1e-10, relax_Ea=0.5, interband_k0=1e13, polaron_nu0=1e13,
                  polaron_E_trap=[np.nan, np.nan], polaron_sigma=[np.nan, np.nan])


def _setup():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        conditions, defects, _ = hypothetical_ab.setup(hypothetical_ab.default_parameters())
    return conditions, defects


def test_no_auger_by_default():
    conditions, defects = _setup()
    rxns = rxns_generate(defects, conditions, Struct(GENERATION))
    assert 'auger' not in list(rxns.category)
    zero = rxns_generate(defects, conditions, Struct(GENERATION, auger_Cn_cm6_s=0.0, auger_Cp_cm6_s=0.0))
    assert list(zero.name) == list(rxns.name)


def test_auger_rate_is_cn_n_plus_cp_p_times_np_minus_ni2():
    conditions, defects = _setup()
    auger_n = 2e-30
    auger_p = 3e-31
    rxns = rxns_generate(defects, conditions, Struct(GENERATION, auger_Cn_cm6_s=auger_n, auger_Cp_cm6_s=auger_p))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        network = kinetic_network(defects, conditions, 300.0, rxns_finalize(rxns, defects, conditions, 'auger'))
    rx = network.rx
    names = list(network.names)
    labels = list(rx.label)
    electron = names.index('e^{-}')
    hole = names.index('h^{+}')
    radiative = list(rx.category).index('band_to_band')
    eeh = labels.index('Auger: e + e + h -> e')
    ehh = labels.index('Auger: e + h + h -> h')
    for n, p in [(1e18, 1e5), (1e17, 1e17), (1e10, 1e19)]:
        c = np.ones(len(names))
        c[electron] = n
        c[hole] = p
        Ef, Eb, rate, _, _, _ = kinetic_reaction_rates(rx, c, np.log(c), np.zeros((rx.Cb.shape[1], 1)))
        # forward: Cn n^2 p and Cp n p^2
        assert np.isclose(Ef[eeh, 0], auger_n * n * n * p, rtol=1e-12)
        assert np.isclose(Ef[ehh, 0], auger_p * n * p * p, rtol=1e-12)
        # backward by detailed balance: the same ni^2 / (n p) as the radiative reaction
        ratio = Eb[radiative, 0] / Ef[radiative, 0]
        assert np.isclose(Eb[eeh, 0] / Ef[eeh, 0], ratio, rtol=1e-10)
        assert np.isclose(Eb[ehh, 0] / Ef[ehh, 0], ratio, rtol=1e-10)
        ni2 = n * p * ratio
        net = rate[eeh, 0] + rate[ehh, 0]
        assert np.isclose(net, (auger_n * n + auger_p * p) * (n * p - ni2), rtol=1e-10)


def test_hypothetical_ab_parameters_turn_auger_on():
    parameters = hypothetical_ab.default_parameters()
    parameters.auger_Cn_cm6_s = 1e-28
    parameters.auger_Cp_cm6_s = 3e-29
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        _, _, rxns = hypothetical_ab.setup(parameters)
        _, _, plain = hypothetical_ab.setup(hypothetical_ab.default_parameters())
    assert list(rxns.rxn_category).count('auger') == 2
    assert 'auger' not in list(plain.rxn_category)
