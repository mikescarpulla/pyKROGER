"""
Frenkel, Schottky and antisite pairs
====================================

Three kinds of intrinsic disorder, shown in CdTe with its native defects:

* **Frenkel pair**: an atom leaves its site for an interstitial,
  :math:`0 \\rightleftharpoons V_{Cd} + Cd_i`.
* **Schottky pair**: one vacancy on each sublattice,
  :math:`0 \\rightleftharpoons V_{Cd} + V_{Te}`, with a formula unit of CdTe
  added at a surface or another sink.
* **Antisite pair**: two atoms swap sublattices,
  :math:`0 \\rightleftharpoons Cd_{Te} + Te_{Cd}`.

**In equilibrium** each is a mass-action law.  When the two partners'
charges cancel, their product depends on neither the Fermi level nor the
chemical potentials, only on temperature:

.. math::

    [V_{Cd}^{2-}][Cd_i^{2+}] = K_F(T), \\quad
    [V_{Cd}^{2-}][V_{Te}^{2+}] = K_S(T), \\quad
    [Cd_{Te}^{2+}][Te_{Cd}^{2-}] = K_{AS}(T) .

KROGER does not impose these laws; they follow from its formation
energies, and they are a good check of any database.

**In kinetics** Frenkel and antisite pairs are reactions inside the
crystal (KROGER's ``rxns`` database has the Frenkel recombinations
:math:`V + I \\rightarrow 0` built in).  A Schottky pair cannot form inside a
perfect crystal: :math:`0 \\rightarrow V_{Cd} + V_{Te}` removes a Cd and a
Te atom from nowhere, and KROGER rejects any reaction that does not
conserve atoms.  Schottky disorder therefore changes only through the
sinks: vacancies made or destroyed at surfaces and dislocations (``DK``
and ``SQ`` sink reactions, or the D3RP surfaces).

The CdTe kinetic parameters in ``pykroger.materials.cdte.kinetic_setup``
(mobilities, capture radius, attempt frequency, the negative-U energy) are
placeholders, so the times below show the behaviour, not CdTe data.
"""

import matplotlib.pyplot as plt
import numpy as np

from pykroger import EQ
from pykroger.kinetics import DK
from pykroger.materials import cdte

# %%
# The mass-action laws in equilibrium
# -----------------------------------
#
# Sweep the Te chemical potential across the stability window of CdTe
# (:math:`\mu_{Cd} + \mu_{Te} = -1.39` eV) at 900 K.

conditions, defects = cdte.default_conditions([900.0], 'CdTe_Intuon_natives.json')
elements = list(defects.element_names)
iCd, iTe = elements.index('Cd'), elements.index('Te')
states = list(defects.cs_names)


def state(eq, name):
    return np.asarray(eq.cs)[0, states.index(name)]


mu_Te = np.linspace(-1.39, 0, 29)
rows = []
for m in mu_Te:
    conditions.muT_equilibrium[:, iTe] = m
    conditions.muT_equilibrium[:, iCd] = -1.39 - m
    eq = EQ(conditions, defects)
    rows.append([state(eq, 'V_{Cd}^{-2}'), state(eq, 'Cd_{i,Te}^{+2}'), state(eq, 'V_{Te}^{+2}'),
                 state(eq, 'Cd_{Te}^{+2}'), state(eq, 'Te_{Cd}^{-2}')])
rows = np.array(rows)
K_F = rows[:, 0] * rows[:, 1]
K_S = rows[:, 0] * rows[:, 2]
K_AS = rows[:, 3] * rows[:, 4]
print('largest relative spread over the sweep: K_F %.1e, K_S %.1e, K_AS %.1e'
      % tuple(np.ptp(np.log(K)) for K in (K_F, K_S, K_AS)))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))
for j, label in enumerate(['V$_{Cd}^{2-}$', 'Cd$_{i}^{2+}$', 'V$_{Te}^{2+}$', 'Cd$_{Te}^{2+}$', 'Te$_{Cd}^{2-}$']):
    ax1.semilogy(mu_Te, rows[:, j], label=label)
ax1.set_xlabel(r'$\mu_{Te}$ (eV)   Cd-rich $\leftarrow\;\;\rightarrow$ Te-rich')
ax1.set_ylabel('concentration (cm$^{-3}$)')
ax1.set_title('each partner changes by orders of magnitude')
ax1.legend(fontsize=8)
for K, label in ((K_F, '$K_F$ = [V$_{Cd}^{2-}$][Cd$_i^{2+}$]'), (K_S, '$K_S$ = [V$_{Cd}^{2-}$][V$_{Te}^{2+}$]'),
                 (K_AS, '$K_{AS}$ = [Cd$_{Te}^{2+}$][Te$_{Cd}^{2-}$]')):
    ax2.semilogy(mu_Te, K, label=label)
ax2.set_xlabel(r'$\mu_{Te}$ (eV)')
ax2.set_ylabel('product (cm$^{-6}$)')
ax2.set_title('their products do not (900 K)')
ax2.legend(fontsize=8)
fig.tight_layout()

# %%
# Frenkel and antisite pairs made by irradiation at 300 K
# -------------------------------------------------------
#
# ``conditions.defect_generation`` creates species at a given rate (events
# cm^-3 s^-1, ``rate_cm3_s``, scaled by the time table ``times_s`` /
# ``factors``: linear between the points, held at the end values outside
# them, a time listed twice is a step; the species created must carry no
# net charge).  The same field drives the 1D solvers.  Here, for 100 s: Cd Frenkel pairs at 1e15 and antisite pairs
# at 1e13 cm^-3 s^-1, in a closed crystal (no sinks), then 1e4 s of
# recovery.

kinetic_conditions, kinetic_defects, rxns, _ = cdte.kinetic_setup(True)
c = kinetic_conditions.copy()
c.DK_time = [0, 1e4]
c.T_anneal = 300
c.DK_mu_T = 300
c.DK_mu = [-0.9, 0]                      # mu_Cd, mu_Te of the starting equilibrium
c.DK_slab_thickness = np.inf             # no surface sink
c.DK_init = 'equilibrium'
c.DK_equilibrium_flag = 'Off'
c.DK_t_out = np.concatenate([[0], np.logspace(-3, 2, 26), np.logspace(2.05, 4, 20)])
c.defect_generation = [
    dict(name='Cd Frenkel pairs', species=['V_{Cd}^{-2}', 'Cd_{i,Te}^{+2}'], rate_cm3_s=1e15,
         times_s=[0, 100, 100], factors=[1, 1, 0]),
    dict(name='antisite pairs', species=['Cd_{Te}^{+2}', 'Te_{Cd}^{-2}'], rate_cm3_s=1e13,
         times_s=[0, 100, 100], factors=[1, 1, 0]),
]
sol = DK(c, kinetic_defects, rxns)
fam = list(sol.fam_names)

fig, ax = plt.subplots(figsize=(7, 4.2))
for name, label in (('V_{Cd}', 'V$_{Cd}$'), ('Cd_{i,Te}', 'Cd$_{i}$ (Te site)'), ('Cd_{Te}', 'Cd$_{Te}$'), ('Te_{Cd}', 'Te$_{Cd}$')):
    ax.loglog(sol.t[1:], np.maximum(sol.Cfam[fam.index(name), 1:], 1e-2), label=label)
ax.axvline(100, color='gray', lw=0.8, ls='--')
ax.text(110, 1e1, 'source off', fontsize=8)
ax.set_xlabel('time (s)')
ax.set_ylabel('concentration (cm$^{-3}$)')
ax.set_ylim(1e0, 1e16)
ax.legend(fontsize=8)
fig.tight_layout()

# %%
# Reading the result
# ------------------
#
# * The Cd interstitial is mobile at 300 K and recombines with vacancies, so
#   the Frenkel pairs stop growing within a second at about 1e10 cm^-3,
#   where recombination balances the 1e15 cm^-3 s^-1 made; once the source
#   stops, they anneal away.
# * Neither antisite can move at 300 K, so nothing brings the two partners
#   together and all 1e15 cm^-3 antisite pairs stay.  A Cd_Te + Te_Cd
#   annihilation would need a reaction in ``rxns`` and a mobile partner.
# * Every source and reaction conserves atoms and charge; ``DK`` reports
#   the element totals over time (``sol.element_totals_defects``) to check.
