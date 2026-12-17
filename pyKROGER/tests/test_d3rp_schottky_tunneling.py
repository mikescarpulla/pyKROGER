"""Net tunneling current per energy through a Schottky barrier
(pykroger.d3rp.schottky_tunneling; MATLAB D3RP/D3RP_schottky_tunneling_net.m)."""

import numpy as np
import pytest

from pykroger.d3rp.schottky import schottky_leakage_wkb
from pykroger.d3rp.schottky_tunneling import tunneling_per_energy
from pykroger.struct import Struct

CONDITIONS = Struct(schottky_tunneling_mass=0.3, schottky_ifl_eps_r=10.0, schottky_richardson_A_cm2K2=36.0)
T = 300.0
# MATLAB (Octave 8.4) J_net of the 6 MV/cm barrier with the E_Fn profile below
MATLAB_NET_6MV = 4.1907569337e+04


def _nodes_nm():
    x_nm = np.concatenate([np.arange(0, 20) * 0.1, 2 * 1.15 ** np.arange(0, 40)])
    return x_nm[x_nm < 400]


def _triangle(field_V_cm, x_nm):
    return np.maximum(1.0 - field_V_cm * x_nm * 1e-7, -0.05)


@pytest.mark.parametrize('field_V_cm', [1e6, 3e6, 6e6])
def test_zero_at_equilibrium(field_V_cm):
    x_nm = _nodes_nm()
    barrier = _triangle(field_V_cm, x_nm)
    # a charge layer that bends the barrier back up inside the depth
    barrier = barrier + 0.3 * np.exp(-((x_nm - 3.0) / 1.0) ** 2)
    result = tunneling_per_energy(x_nm * 1e-3, barrier, np.zeros(x_nm.size), T, CONDITIONS)
    assert np.all(result.current_A_cm2 == 0.0)


@pytest.mark.parametrize('field_V_cm', [1e6, 3e6, 6e6])
def test_without_backflow_equals_the_wkb_tunneling_current(field_V_cm):
    x_nm = _nodes_nm()
    barrier = _triangle(field_V_cm, x_nm)
    reference = schottky_leakage_wkb(x_nm * 1e-3, barrier, T, CONDITIONS)[2]
    result = tunneling_per_energy(x_nm * 1e-3, barrier, np.full(x_nm.size, -10.0), T, CONDITIONS)
    assert result.J_net_A_cm2 == pytest.approx(reference, rel=0.03)


def test_exit_points():
    x_nm = _nodes_nm()
    barrier = _triangle(3e6, x_nm)
    result = tunneling_per_energy(x_nm * 1e-3, barrier, np.full(x_nm.size, -10.0), T, CONDITIONS)
    has_exit = result.exit_cell >= 0
    # an exit for every energy between the flat band bottom (-0.05 eV) and the
    # top (the top bin itself has none: nothing is forbidden there)
    inside = (result.energies_eV > -0.05 + 1e-3) & (result.energies_eV < result.top_eV)
    assert np.all(has_exit[inside])
    assert not has_exit[-1]
    exit_nm = result.exit_x_um[has_exit] * 1e3
    cells = result.exit_cell[has_exit]
    assert np.all(x_nm[cells] <= exit_nm + 1e-12) and np.all(exit_nm <= x_nm[cells + 1] + 1e-12)
    # deeper exits for lower energies (monotonic barrier)
    assert np.all(np.diff(exit_nm) <= 1e-12)
    # at the exit the barrier (with image force) equals the energy
    image = 1.602176634e-19 / (16 * np.pi * 10.0 * 8.8541878128e-12 * exit_nm * 1e-9)
    barrier_at_exit = np.interp(exit_nm, x_nm, barrier) - image
    assert np.allclose(barrier_at_exit, result.energies_eV[has_exit], atol=2e-3)


def test_backflow_reverses_the_current():
    x_nm = _nodes_nm()
    barrier = _triangle(3e6, x_nm)
    forward = tunneling_per_energy(x_nm * 1e-3, barrier, np.full(x_nm.size, 0.1), T, CONDITIONS)
    assert forward.J_net_A_cm2 < 0
    assert np.all(forward.supply <= 0)


def test_matlab_equals_python():
    x_nm = _nodes_nm()
    barrier = _triangle(6e6, x_nm)
    EFn = -10 + 9.95 * np.exp(-x_nm / 20)
    result = tunneling_per_energy(x_nm * 1e-3, barrier, EFn, T, CONDITIONS)
    assert result.J_net_A_cm2 == pytest.approx(MATLAB_NET_6MV, rel=1e-9)
