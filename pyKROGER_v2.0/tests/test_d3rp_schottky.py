"""Schottky reverse leakage (pykroger.d3rp.schottky): the WKB model against the
exact triangular-barrier integral and thermionic emission, and against the
Li-Jena-Xing closed form."""

import numpy as np

from pykroger.d3rp.schottky import (KB_EV, HBAR, M0, Q, image_force_lowering_eV, schottky_leakage_closed_form,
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
    current, over, _tunnel = schottky_leakage_wkb(X_UM, _triangle(field), T, CONDITIONS, step_nm=0.005,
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
