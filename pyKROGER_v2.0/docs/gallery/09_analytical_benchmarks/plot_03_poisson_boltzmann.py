r"""
Poisson-Boltzmann: two mobile ions between blocking faces
=========================================================

The made-up material with both of its defects made mobile: the acceptor
:math:`X_B^-` and the donor :math:`M_i^+`, 1e16 cm\ :sup:`-3` each, in a
2 um wafer whose faces block both ions.  A Fermi-level difference between
the faces drives the ions into two double layers, one at each face.  In
steady state each ion is in Boltzmann equilibrium, :math:`c_\pm =
c_b e^{\mp q\psi/kT}`, and Poisson's equation becomes the
Poisson-Boltzmann equation of a symmetric 1:1 electrolyte, with the
Gouy-Chapman solution (Gouy, J. Phys. Theor. Appl. 9, 457 (1910),
https://doi.org/10.1051/jphystap:019100090045700; Chapman, Phil. Mag. 25,
475 (1913), https://doi.org/10.1080/14786440408634187)

.. math::

    \psi(x) = \frac{4kT}{q}\,\mathrm{artanh}\!\left[\tanh\frac{q\psi_0}{4kT}
              \, e^{-x/\lambda}\right], \qquad
    \lambda = \sqrt{\frac{\varepsilon kT}{2q^2 c_b}},

and the charge of each layer given by Grahame's relation (Grahame, Chem.
Rev. 41, 441 (1947), https://doi.org/10.1021/cr60130a002):

.. math::

    |\sigma| = \sqrt{8\varepsilon kT c_b}\;\sinh\frac{q|\psi_0|}{2kT}.

The potential :math:`\psi` is measured from the middle of the wafer, and
:math:`c_b = \sqrt{c_+ c_-}` is read there: the ions that build the
double layers come out of the bulk, so :math:`c_b` falls below the
1e16 cm\ :sup:`-3` that was put in.
"""

import contextlib
import copy
import io

import matplotlib.pyplot as plt
import numpy as np

from pykroger import D3RP1D_TD
from pykroger.d3rp import hypothetical_ab
from pykroger.defects_db import defects_db_load
from pykroger.struct import Struct


def quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


# %%
# Both ions mobile
# ----------------
#
# The material's database with the same species and levels as
# ``hypothetical_ab.build_database``, but with the same diffusivity for
# every chargestate of both defects.

def both_mobile(parameters, kB):
    Eg = parameters.band_gap_eV
    D = parameters.donor_mobility_cm2_Vs * kB * parameters.T_K
    return defects_db_load(Struct(
        element_names=['A', 'B', 'X', 'M'], defect_names=['X_{B}', 'M_{i}'],
        cs_names=['X_{B}^{0}', 'X_{B}^{-1}', 'M_{i}^{+1}', 'M_{i}^{0}'], cs_q=[0.0, -1.0, 1.0, 0.0],
        cs_Eform=[1.0, 1.0 + parameters.acceptor_level_above_Ev_eV, 2.0 - (Eg - parameters.donor_level_below_Ec_eV), 2.0],
        cs_dm=[[0, -1, 1, 0], [0, -1, 1, 0], [0, 0, 0, 1], [0, 0, 0, 1]],
        cs_num_each_site=[[0, 1, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1]], cs_indices_lo=[0, 2], cs_indices_hi=[1, 3],
        cs_degen_factor_elec=[1, 1, 1, 1], cs_degen_factor_config=[1, 1, 1, 1],
        cs_Do=[D, D, D, D], cs_Emigration=[0.0, 0.0, 0.0, 0.0]))


c0 = 1e16
parameters = hypothetical_ab.default_parameters()
parameters.acceptor_total_cm3 = c0
parameters.donor_total_cm3 = c0
parameters.donor_mobility_cm2_Vs = 1.0
parameters.right_donor_concentration_cm3 = c0
parameters.thickness_um = 2.0
original = hypothetical_ab.build_database
hypothetical_ab.build_database = both_mobile
try:
    conditions, defects, rxns = quiet(hypothetical_ab.setup, parameters)
finally:
    hypothetical_ab.build_database = original
q = conditions.q
kT = conditions.kB * 300
eps = conditions.eps_r * conditions.eps0
conditions.ambient_right = [np.nan] * 4            # both faces block the ions
conditions.EFs_ref = ['Ev', 'bulk']
conditions.carrier_vsat_cm_s = [np.nan, np.nan]
conditions.carrier_vsat_beta = [np.nan, np.nan]
conditions.bias_series_resistance_ohm = 0.0
conditions.device_area_cm2 = 1.0
conditions.steady_state = True
conditions.mesh_h0_nm = 0.2
conditions.mesh_hmax_um = 0.01
print(f'Debye length at c0: {1e7 * np.sqrt(eps * kT / (2 * q * c0)):.1f} nm')

# %%
# Three potential differences
# ---------------------------
#
# The left-face Fermi level sets the total potential difference; it
# divides equally between the two symmetric double layers.

fig, (potential, ions) = plt.subplots(1, 2, figsize=(10, 4.2))
for EF_left in (1.12, 1.22, 1.42):
    run = copy.deepcopy(conditions)
    run.EFs_left_eV = EF_left
    run.bias_times_s = [0.0]
    run.bias_voltages_V = [0.0]
    run.t_out = [1e-6, 1.0]
    result = quiet(D3RP1D_TD, run, defects, rxns, accept_warnings=True)
    P = result.prof[-1]
    x = P.x_um * 1e-4
    names = list(result.names)
    M_plus = P.C[:, names.index('M_{i}^{+1}')]
    X_minus = P.C[:, names.index('X_{B}^{-1}')]
    mid = np.argmin(np.abs(x - x[-1] / 2))
    c_b = np.sqrt(M_plus[mid] * X_minus[mid])
    lam = np.sqrt(eps * kT / (2 * q * c_b))
    psi = -(P.EC - P.EC[mid])
    left = slice(0, mid)
    psi0 = psi[0]
    gouy_chapman = 4 * kT * np.arctanh(np.tanh(psi0 / (4 * kT)) * np.exp(-x[left] / lam))
    boltzmann = np.max(np.abs(np.log(M_plus[left] / (c_b * np.exp(-psi[left] / kT)))))
    sigma = q * np.trapezoid((M_plus - X_minus)[left], x[left])
    grahame = -np.sign(psi0) * np.sqrt(8 * eps * kT * q * c_b) * np.sinh(abs(psi0) / (2 * kT))
    print(f'psi0 = {psi0:+.3f} V: c_b = {c_b:.3e}, max|psi - GC|/psi0 = {np.max(np.abs(psi[left] - gouy_chapman)) / abs(psi0):.1e}, '
          f'max|ln(c+ / Boltzmann)| = {boltzmann:.1e}, sigma / Grahame - 1 = {sigma / grahame - 1:+.1e}')
    line, = potential.plot(1e7 * x[left], psi[left], label=f'$\\psi_0$ = {psi0:+.2f} V')
    potential.plot(1e7 * x[left], gouy_chapman, 'k:', lw=1)
    ions.semilogy(1e7 * x, M_plus, color=line.get_color(), label=f'$M_i^+$, {psi0:+.2f} V')
    ions.semilogy(1e7 * x, X_minus, '--', color=line.get_color())
potential.set_xlim(0, 150)
potential.set_xlabel('Depth (nm)')
potential.set_ylabel(r'$\psi$ (V): lines solver, dotted Gouy-Chapman')
potential.legend(fontsize=8)
potential.grid(True, alpha=0.4)
ions.set_xlim(0, 150)
ions.set_xlabel('Depth (nm)')
ions.set_ylabel('Concentration (cm$^{-3}$): solid +, dashed -')
ions.legend(fontsize=8)
ions.grid(True, alpha=0.4)
fig.tight_layout()

# %%
# Each ion follows the Boltzmann factor of the solved potential to 1e-6
# or better, the potential follows Gouy-Chapman to 4e-4 of its height,
# and the charge of each double layer follows Grahame's relation to a few
# 1e-3.  The charge is the integral of a difference of two large
# concentrations over a layer only a few mesh spacings deep near the
# face, so it is the least accurate of the three.
