"""
Sweeping the oxygen chemical potential
======================================

How the defect population changes between the Ga-rich and O-rich limits at
one temperature (a Brouwer-type diagram, drawn against :math:`\\mu_O`
instead of the oxygen pressure).

Ga2O3 is stable only while :math:`2\\mu_{Ga} + 3\\mu_O = \\Delta H_f`, so
there is one free chemical potential.  KROGER takes the whole vector of
chemical potentials ``conditions.muT_equilibrium`` (one row per temperature,
one column per element), so a sweep is a loop that changes it and calls
``EQ`` again.  With the G functions installed,
``pykroger.materials.ga2o3.set_pO2`` sets the row for a given oxygen
pressure instead; ``pykroger.loops`` runs such loops and saves them.
"""

import matplotlib.pyplot as plt
import numpy as np

from docs_problems import DH_GA2O3, ga2o3_problem, set_mu_O
from pykroger import EQ

T = 1500.0
conditions, defects = ga2o3_problem([T])
mu_O_values = np.linspace(DH_GA2O3 / 3, 0, 41)     # Ga-rich ... O-rich

rows = []
for mu_O in mu_O_values:
    set_mu_O(conditions, defects, mu_O)
    rows.append(EQ(conditions, defects))

conc = np.array([np.asarray(r.defects)[0] for r in rows])
n = np.array([r.n[0] for r in rows])
p = np.array([r.p[0] for r in rows])
EF = np.array([r.EFn[0] for r in rows])

# %%
# Plot the defects that matter somewhere in the sweep, with the carriers.

names = list(defects.defect_names)
top = np.argsort(conc.max(axis=0))[::-1][:7]
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 7), sharex=True, gridspec_kw={'height_ratios': [3, 1]})
for j in top:
    ax1.semilogy(mu_O_values, conc[:, j], label=f'${names[j]}$')
ax1.semilogy(mu_O_values, n, 'k--', label='electrons')
ax1.semilogy(mu_O_values, p, 'k:', label='holes')
ax1.set_ylim(1e12, 1e21)
ax1.set_ylabel('concentration (cm$^{-3}$)')
ax1.legend(fontsize=7, ncol=2)
ax1.set_title(f'beta-Ga2O3 at {T:.0f} K, nothing fixed')
ax2.plot(mu_O_values, EF)
ax2.set_ylabel('$E_F$ (eV)')
ax2.set_xlabel(r'$\mu_O$ (eV)   Ga-rich $\leftarrow\;\;\rightarrow$ O-rich')
fig.tight_layout()

# %%
# Reading the diagram
# -------------------
#
# Each defect's line has a slope set by how many oxygen atoms it adds or
# removes and by its charge (through the Fermi level).  On the Ga-rich side
# the oxygen vacancies are the most numerous and, as donors, push the Fermi
# level up; on the O-rich side the oxygen interstitials and the gallium
# vacancies take over and the Fermi level falls.  In between, at 1500 K, no
# charged defect outnumbers the thermally excited electrons and holes, so
# the Fermi level sits on a flat, nearly intrinsic plateau.  The crossing
# points move
# with temperature, so this diagram is a single slice of the full problem.
