import numpy as np

from conftest import max_rel, reference
from pykroger.carriers import carrier_concentrations, carrier_potential
from pykroger.fermi_dirac import eta_Fermi_Dirac, n_Fermi_Dirac
from pykroger.struct import Struct


def test_fermi_dirac_inverse_roundtrip():
    eta = np.linspace(-40, 30, 1401)
    n, dn = n_Fermi_Dirac(eta, 1.0)
    assert max_rel(eta_Fermi_Dirac(n, 1.0), eta, floor=1.0) < 1e-11
    # derivative vs finite difference
    h = 1e-6
    fd = (n_Fermi_Dirac(eta + h)[0] - n_Fermi_Dirac(eta - h)[0]) / (2 * h)
    assert max_rel(dn, fd) < 1e-6


def test_fermi_dirac_limits():
    eta = np.array([-30.0, -10.0])
    assert max_rel(n_Fermi_Dirac(eta)[0], np.exp(eta), floor=0) < 1e-4
    big = np.array([20.0, 25.0])
    degenerate = 4 / (3 * np.sqrt(np.pi)) * big**1.5
    assert max_rel(n_Fermi_Dirac(big)[0], degenerate) < 1e-2


def test_against_matlab():
    ref = reference('fermi_dirac')
    assert max_rel(n_Fermi_Dirac(ref.eta)[0], ref.F12) < 1e-13
    assert max_rel(n_Fermi_Dirac(ref.eta)[1], ref.Fm12) < 1e-13
    assert max_rel(eta_Fermi_Dirac(ref.r), ref.eta_of_r, floor=1.0) < 1e-13


def _conditions(flag):
    c = Struct(Boltz_or_FD_flag=flag, num_sites=np.full(9, 1.91e22), sth_flag=1, E_relax_sth1=0.52, E_relax_sth2=0.53)
    return c


def test_carrier_derivative_and_potential():
    for flag in ('Boltz', 'FD', 'Hybrid'):
        c = _conditions(flag)
        EF = np.linspace(-0.5, 5.5, 25)
        conc, cl, dc = carrier_concentrations(EF, 0.1, 4.9, 0.0, 1e19, 5e20, c, derivative=True)
        h = 1e-7
        fd = (carrier_concentrations(EF + h, 0.1, 4.9, 0.0, 1e19, 5e20, c)[0] -
              carrier_concentrations(EF - h, 0.1, 4.9, 0.0, 1e19, 5e20, c)[0]) / (2 * h)
        assert max_rel(dc, fd, floor=1e-300) < 1e-5
        # dPhi/dEF = -(net carrier charge)
        for e in (0.3, 2.5, 4.8):
            dphi = (carrier_potential(e + 1e-5, 0.1, 4.9, 0.0, 1e19, 5e20, c) -
                    carrier_potential(e - 1e-5, 0.1, 4.9, 0.0, 1e19, 5e20, c)) / 2e-5
            q = np.sum(cl.q * carrier_concentrations(e, 0.1, 4.9, 0.0, 1e19, 5e20, c)[0][:, 0])
            assert abs(dphi + q) <= 1e-3 * max(abs(q), 1.0)  # Gauss quadrature per kBT panel


def test_carriers_against_matlab():
    ref = reference('carriers')
    for flag in ('Boltz', 'FD', 'Hybrid'):
        c = _conditions(flag)
        conc, _, dc = carrier_concentrations(ref.EF, 0.1, 4.9, 0.0, 1e19, 5e20, c, derivative=True)
        assert max_rel(conc, ref['c_' + flag], floor=1e-300) < 1e-12
        assert max_rel(dc, ref['dc_' + flag], floor=1e-300) < 1e-11
        phi = [carrier_potential(e, 0.1, 4.9, 0.0, 1e19, 5e20, c) for e in ref.EF]
        assert max_rel(phi, ref['phi_' + flag]) < 1e-11
