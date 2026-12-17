r"""
Diffusion from a fixed surface, and Frenkel-pair recombination
==============================================================

Two problems with defects and no carrier transport to speak of.

**Fick diffusion.**  A neutral mobile species held at a fixed concentration
:math:`C_s` at one face diffuses into a wafer much thicker than
:math:`\sqrt{Dt}`.  The profile is (Crank, *The Mathematics of Diffusion*,
2nd ed., Oxford (1975), ch. 3)

.. math::

    C(z, t) = C_s\,\mathrm{erfc}\frac{z}{2\sqrt{Dt}}, \qquad
    Q(t) = 2 C_s \sqrt{Dt/\pi},

with :math:`z` the depth from that face and :math:`Q` the dose.  Here the
species is the made-up material's interstitial donor :math:`M_i`, with
its level moved deep (:math:`E_c` - 0.5 eV) in an n-type wafer
(1e17 cm\ :sup:`-3`) so that nearly all of it is neutral, and with
``set_right_donor_contact`` holding it at 1e15 cm\ :sup:`-3` at the right
face.

**Frenkel-pair recombination.**  Vacancies and interstitials of the same
element, made in equal numbers :math:`c_0`, recombine when they meet.
KROGER's rate is the diffusion-limited (Smoluchowski) rate constant
:math:`k = 4\pi r (D_V + D_I)`, so a uniform population follows the
mean-field law

.. math::

    \frac{1}{c} - \frac{1}{c_0} = k t .

Waite's theory (Phys. Rev. 107, 463 (1957),
https://doi.org/10.1103/PhysRev.107.463) adds the transient of the pair
distribution: :math:`k(t) = k[1 + r/\sqrt{\pi D t}]` with :math:`D = D_V
+ D_I`, which matters only within about :math:`r^2/D` of the start and
for pairs made close together.  KROGER leaves that term out on purpose.
"""

import contextlib
import copy
import io

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import erfc

from pykroger import D3RP1D_TD
from pykroger.d3rp import hypothetical_ab
from pykroger.defects_db import defects_db_load
from pykroger.kinetics.network import kinetic_network
from pykroger.struct import Struct


def quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


# %%
# Fick diffusion
# --------------

parameters = hypothetical_ab.default_parameters()
parameters.acceptor_total_cm3 = 1e5
parameters.donor_total_cm3 = 1e5
parameters.donor_level_below_Ec_eV = 0.5
parameters.donor_mobility_cm2_Vs = 1e-8            # D = 2.6e-10 cm2/s
parameters.right_donor_concentration_cm3 = 1e15
parameters.thickness_um = 30.0
conditions, defects, rxns = quiet(hypothetical_ab.setup, parameters)
del conditions['thickness_um']
conditions.layers = [dict(name='n', thickness_um=30.0, donor_density_cm3=1e17)]
conditions.EFs_ref = ['bulk', 'bulk']
conditions.EFs_left_eV = 0.0
conditions.EFs_right_eV = 0.0
quiet(hypothetical_ab.set_right_donor_contact, conditions, defects, rxns, 1e15)   # again, with the n-type Fermi level
conditions.bias_times_s = [0.0]
conditions.bias_voltages_V = [0.0]
conditions.bias_series_resistance_ohm = 0.0
conditions.device_area_cm2 = 1.0
conditions.t_out = [10.0, 100.0, 1000.0]
result = quiet(D3RP1D_TD, conditions, defects, rxns, accept_warnings=True)
names = list(result.names)
members = [names.index('M_{i}^{+1}'), names.index('M_{i}^{0}')]
D = parameters.donor_mobility_cm2_Vs * conditions.kB * parameters.T_K
background = 1e5

fig, ax = plt.subplots(figsize=(7, 4.2))
for k, t in enumerate(result.t):
    if t <= 0:
        continue
    P = result.prof[k]
    M = P.C[:, members].sum(axis=1)
    depth = (P.x_um[-1] - P.x_um) * 1e-4
    C_s = M[-1]
    fick = (C_s - background) * erfc(depth / (2 * np.sqrt(D * t))) + background
    shown = fick > 1e-3 * C_s
    dose = np.trapezoid(M - background, P.x_um * 1e-4)
    print(f't = {t:6g} s, sqrt(Dt) = {1e4 * np.sqrt(D * t):.2f} um: neutral share {P.C[-1, members[1]] / C_s:.6f}, '
          f'max |C - erfc| / C_s = {np.max(np.abs(M[shown] - fick[shown])) / C_s:.1e}, '
          f'dose / formula - 1 = {dose / (2 * (C_s - background) * np.sqrt(D * t / np.pi)) - 1:+.1e}')
    line, = ax.plot(1e4 * depth, M, label=f'{t:g} s, solver')
    ax.plot(1e4 * depth, fick, 'k:', lw=1)
ax.set_xlim(0, 20)
ax.set_xlabel('Depth from the right face (um)')
ax.set_ylabel('$M_i$ (cm$^{-3}$): lines solver, dotted erfc')
ax.legend(fontsize=8)
ax.grid(True, alpha=0.4)
fig.tight_layout()

# %%
# Frenkel-pair recombination
# --------------------------
#
# A small database: the made-up material with a neutral vacancy
# :math:`V_A` and a neutral interstitial :math:`A_i`, each with
# :math:`D` = 1e-10 cm\ :sup:`2`/s.  ``rxns_generate`` adds the Frenkel
# reaction :math:`V_A + A_i \to 0` itself, with the capture radius
# :math:`r` = 0.5 nm of the material's generation parameters.  Both start
# at 1e17 cm\ :sup:`-3`, uniform, in a closed 0.2 um wafer
# (``init_mode = 'user'``).

D_each = 1e-10
c0 = 1e17
r_capture = 0.5e-7


def with_frenkel_pair(parameters, kB):
    Eg = parameters.band_gap_eV
    return defects_db_load(Struct(
        element_names=['A', 'B', 'X', 'M'], defect_names=['X_{B}', 'M_{i}', 'V_{A}', 'A_{i}'],
        cs_names=['X_{B}^{0}', 'X_{B}^{-1}', 'M_{i}^{+1}', 'M_{i}^{0}', 'V_{A}^{0}', 'A_{i}^{0}'],
        cs_q=[0.0, -1.0, 1.0, 0.0, 0.0, 0.0],
        cs_Eform=[1.0, 1.05, 2.0 - (Eg - 0.05), 2.0, 3.0, 3.0],     # 3 eV each: no thermal pairs at 300 K
        cs_dm=[[0, -1, 1, 0], [0, -1, 1, 0], [0, 0, 0, 1], [0, 0, 0, 1], [-1, 0, 0, 0], [1, 0, 0, 0]],
        cs_num_each_site=[[0, 1, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1], [1, 0, 0], [0, 0, 1]],
        cs_indices_lo=[0, 2, 4, 5], cs_indices_hi=[1, 3, 4, 5],
        cs_degen_factor_elec=[1] * 6, cs_degen_factor_config=[1] * 6,
        cs_Do=[0.0, 0.0, 0.0, 0.0, D_each, D_each], cs_Emigration=[0.0] * 6))


parameters = hypothetical_ab.default_parameters()
parameters.acceptor_total_cm3 = 1e5
parameters.donor_total_cm3 = 1e5
parameters.right_donor_concentration_cm3 = 1e5
parameters.thickness_um = 0.2
saved = (hypothetical_ab.build_database, hypothetical_ab.set_right_donor_contact)
hypothetical_ab.build_database = with_frenkel_pair
hypothetical_ab.set_right_donor_contact = lambda *arguments: None   # no M source in this problem
try:
    conditions, defects, rxns = quiet(hypothetical_ab.setup, parameters)
finally:
    hypothetical_ab.build_database, hypothetical_ab.set_right_donor_contact = saved
conditions.site_exclusion_site_types = []         # dilute: the interstitial sites are nearly all empty
model = kinetic_network(defects, conditions, 300.0, rxns)
species = list(model.names)
start = np.zeros(model.Ns)
start[species.index('X_{B}^{0}')] = 1e5
start[species.index('M_{i}^{0}')] = 1e5
start[species.index('V_{A}^{0}')] = c0
start[species.index('A_{i}^{0}')] = c0
conditions.init_mode = 'user'
conditions.init_user_cbulk = start
conditions.ambient_right = [np.nan] * 4
conditions.EFs_ref = ['bulk', 'bulk']
conditions.EFs_left_eV = 0.0
conditions.EFs_right_eV = 0.0
conditions.bias_times_s = [0.0]
conditions.bias_voltages_V = [0.0]
conditions.bias_series_resistance_ohm = 0.0
conditions.device_area_cm2 = 1.0
conditions.mesh_hmax_um = 0.05
k = 4 * np.pi * r_capture * 2 * D_each
conditions.t_out = np.geomspace(1e-3, 1e3, 13) / (k * c0)
print(f'k = {k:.3e} cm3/s, 1/(k c0) = {1 / (k * c0):.3g} s, r^2/D = {r_capture ** 2 / (2 * D_each):.2g} s')

fig, (decay, error) = plt.subplots(1, 2, figsize=(10, 4.2))
for rtol in (0.02, 1e-3, 2e-4):
    run = copy.deepcopy(conditions)
    run.solver.rtol = rtol
    result = quiet(D3RP1D_TD, run, defects, rxns, accept_warnings=True)
    t = np.array(result.t[1:])
    vacancies = np.array([np.mean(P.C[:, list(result.names).index('V_{A}^{0}')]) for P in result.prof[1:]])
    mean_field = c0 / (1 + k * c0 * t)
    print(f'rtol {rtol:g}: c / mean field - 1 at k c0 t = 1, 10, 1000: '
          + ', '.join(f'{vacancies[i] / mean_field[i] - 1:+.1e}' for i in (6, 8, 12)))
    decay.loglog(k * c0 * t, vacancies / c0, 'o', ms=4, label=f'solver, rtol {rtol:g}')
    error.semilogx(k * c0 * t, vacancies / mean_field - 1, 'o-', ms=3, label=f'rtol {rtol:g}')
waite = 1 / (1 / c0 + k * (t + 2 * r_capture * np.sqrt(t / (np.pi * 2 * D_each))))
decay.loglog(k * c0 * t, mean_field / c0, 'k-', label='mean field')
error.semilogx(k * c0 * t, waite / mean_field - 1, 'k--', label='Waite')
decay.set_xlabel('$k c_0 t$')
decay.set_ylabel('$c / c_0$')
decay.legend(fontsize=8)
decay.grid(True, which='both', alpha=0.4)
error.set_xlabel('$k c_0 t$')
error.set_ylabel('c / mean field - 1')
error.legend(fontsize=8)
error.grid(True, which='both', alpha=0.4)
fig.tight_layout()

# %%
# The Fick profile and its dose agree to 4e-4 and 8e-4 or better.
#
# The Frenkel decay follows the mean-field law as the time tolerance is
# tightened: 10 % fast at rtol 0.02 (the default before December 2026),
# 1.7 % at the default 1e-3 and 0.6 % at 2e-4: the global error falls
# roughly as rtol\ :sup:`0.5` to rtol\ :sup:`0.6`, close to
# the rtol\ :sup:`2/3` expected for second-order BDF steps with local
# error control.  A bimolecular
# decay followed over three decades is a hard test of the time stepping,
# because each step's error carries into all later times; set
# ``conditions.solver.rtol`` to 2e-4 when the kinetics must be right to
# better than 1 %.  The Waite curve shows what the transient term would add: at
# most 0.7 % here, because :math:`r^2/D` (1e-5 s) is short next to
# :math:`1/(kc_0)` (0.08 s).
