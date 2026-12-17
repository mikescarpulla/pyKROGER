"""Schottky reverse leakage (pykroger.d3rp.schottky): the WKB model against the
exact triangular-barrier integral and thermionic emission, against the
Li-Jena-Xing closed form, and in field emission against the Murphy-Good
(Fowler-Nordheim) closed form."""

import numpy as np

from pykroger.d3rp.schottky import (KB_EV, HBAR, M0, Q, closed_form_field_limit_V_cm, image_force_lowering_eV,
                                    schottky_field_emission_closed_form, schottky_leakage_closed_form,
                                    schottky_leakage_wkb)

T = 300.0
BARRIER = 1.2
CONDITIONS = dict(schottky_tunneling_mass=0.3, schottky_ifl_eps_r=10.0, schottky_richardson_A_cm2K2=36.0)
NO_IMAGE = dict(CONDITIONS, schottky_ifl_eps_r=1e12)
X_UM = np.linspace(0.0, 1.0, 20001)


def _triangle(field_V_cm):
    return BARRIER - field_V_cm * X_UM * 1e-4


def test_wkb_matches_exact_triangle_without_image_force():
    kT = KB_EV * T
    for field in (3e5, 1e6):
        current = schottky_leakage_wkb(X_UM, _triangle(field), T, NO_IMAGE, depth_nm=1.8 / field * 1e7,
                                       step_nm=0.005, num_energies=600)[0]
        energies = np.linspace(-0.6, BARRIER, 4000)
        exponent = (4 * np.sqrt(2 * 0.3 * M0) * (np.clip(BARRIER - energies, 0, None) * Q) ** 1.5
                    / (3 * HBAR * Q * field * 100))
        exact = np.trapezoid(36.0 * T ** 2 / kT * np.exp(-exponent) * np.logaddexp(0, -energies / kT), energies)
        exact += 36.0 * T ** 2 * np.exp(-BARRIER / kT)
        assert abs(current / exact - 1) < 0.01


def test_wkb_low_field_is_thermionic_with_image_force_lowering():
    field = 1e4
    current, over, _tunnel, _fe = schottky_leakage_wkb(X_UM, _triangle(field), T, CONDITIONS, step_nm=0.005,
                                                  num_energies=600)
    thermionic = 36.0 * T ** 2 * np.exp(-(BARRIER - image_force_lowering_eV(field, 10.0)) / (KB_EV * T))
    assert abs(over / thermionic - 1) < 0.05
    assert abs(current / thermionic - 1) < 0.15


def test_closed_form_within_a_few_times_of_wkb():
    for field in (1e5, 3e5, 6e5, 1e6, 1.2e6):
        current = schottky_leakage_wkb(X_UM, _triangle(field), T, CONDITIONS, depth_nm=min(200.0, 1.8 / field * 1e7),
                                       step_nm=0.005, num_energies=600)[0]
        te, tfe = schottky_leakage_closed_form(field, BARRIER, T, CONDITIONS)
        assert 1 / 3 < current / (te + tfe) < 3


def test_wkb_field_emission_matches_exact_triangle_without_image_force():
    kT = KB_EV * T
    field = 1.1e7
    total, _over, _tunnel, fe = schottky_leakage_wkb(X_UM, _triangle(field), T, NO_IMAGE, step_nm=0.002,
                                                     num_energies=1500)
    energies = np.linspace(-3.0, BARRIER, 20000)
    exponent = (4 * np.sqrt(2 * 0.3 * M0) * (np.clip(BARRIER - energies, 0, None) * Q) ** 1.5
                / (3 * HBAR * Q * field * 100))
    exact = np.trapezoid(36.0 * T ** 2 / kT * np.exp(-exponent) * np.logaddexp(0, -energies / kT), energies)
    assert abs(total / exact - 1) < 0.01
    assert fe / total > 0.9                        # field emission carries the current at 11 MV/cm


def test_field_emission_negligible_at_low_field():
    total, _over, _tunnel, fe = schottky_leakage_wkb(X_UM, _triangle(3e5), T, CONDITIONS, step_nm=0.005,
                                                     num_energies=600)
    assert fe / total < 1e-3


def test_wkb_within_murphy_good_in_field_emission():
    for field in (3e6, 5e6, 8e6, 1.1e7, 1.5e7):
        current = schottky_leakage_wkb(X_UM, _triangle(field), T, CONDITIONS, step_nm=0.002, num_energies=1500)[0]
        murphy_good = float(schottky_field_emission_closed_form(field, BARRIER, T, CONDITIONS))
        assert 0.75 < current / murphy_good < 1.1


def test_murphy_good_only_above_the_te_tfe_limit():
    limit = closed_form_field_limit_V_cm(BARRIER, T, CONDITIONS)
    assert np.isnan(schottky_field_emission_closed_form(0.9 * limit, BARRIER, T, CONDITIONS))
    assert np.isfinite(schottky_field_emission_closed_form(2.0 * limit, BARRIER, T, CONDITIONS))
