"""The closed forms of pykroger.d3rp.schottky return NaN, not complex numbers
or an error, when the barrier is gone (barrier_eV <= 0, e.g. lowered below
zero by interface dipoles).  KROGER's twin: examples/E25_D3RP1D_TD_device_checks.m."""

import numpy as np
import pytest

from pykroger.d3rp.schottky import (closed_form_field_limit_V_cm, schottky_field_emission_closed_form,
                                    schottky_leakage_closed_form)
from pykroger.struct import Struct


def _conditions():
    return Struct(schottky_tunneling_mass=0.3, schottky_ifl_eps_r=10.0, schottky_richardson_A_cm2K2=41.0)


@pytest.mark.parametrize('barrier', [0.0, -0.3])
def test_no_barrier_gives_nan(barrier):
    conditions = _conditions()
    assert np.isnan(schottky_field_emission_closed_form(1e6, barrier, 300.0, conditions))
    te, tfe = schottky_leakage_closed_form(1e5, barrier, 300.0, conditions)
    assert np.isnan(te) and np.isnan(tfe)
    assert np.isnan(closed_form_field_limit_V_cm(barrier, 300.0, conditions))


def test_positive_barrier_unchanged():
    conditions = _conditions()
    value = schottky_field_emission_closed_form(3e6, 1.0, 300.0, conditions)
    assert np.isfinite(value) and value > 0
