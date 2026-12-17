"""
Defect equilibrium in beta-Ga2O3
================================

The simplest KROGER calculation: every defect and carrier in full
equilibrium with fixed chemical potentials of the elements, at a list of
temperatures.

**What KROGER solves.**  Each charge state *k* of each defect has a Gibbs
energy of formation

.. math::

    \\Delta G_k = E^{form}_k - T S^{vib}_k + q_k E_F - \\sum_i n_{ki} \\mu_i ,

where :math:`n_{ki}` is the number of atoms of element *i* added (negative
when removed) and :math:`q_k` the charge.  Its concentration is

.. math::

    c_k = N_{site}\\, g_k \\exp(-\\Delta G_k / k_B T) .

Electrons and holes follow Fermi-Dirac statistics with temperature-dependent
band edges.  At each temperature KROGER finds the one Fermi level that makes
the total charge zero:

.. math::

    p - n + \\sum_k q_k c_k = 0 .

The left side falls steadily as :math:`E_F` rises (every term does), so
there is exactly one root; KROGER brackets it and polishes it with Newton's
method (``conditions.EF_solver_flag = 'bracketed_newton'``).

This example uses the Varley hybrid-functional database for beta-Ga2O3
(259 defects, 19 elements) in the O-rich limit, with every impurity absent.
"""

# %%
# Build the problem
# -----------------
#
# A KROGER problem is two structures: ``defects`` (the database: formation
# energies, charge states, sites, element changes) and ``conditions``
# (temperatures, bands, chemical potentials, what is held fixed, solver
# options).  ``docs_problems.ga2o3_problem`` builds them with fixed
# chemical potentials, so this page needs no thermochemistry tables.

import matplotlib.pyplot as plt
import numpy as np

from docs_problems import ga2o3_problem
from pykroger import EQ

T = np.arange(2100, 699, -50.0)             # K, hottest first
conditions, defects = ga2o3_problem(T, mu_O=0.0)   # O-rich limit

print(f'{defects.num_defects} defects, {defects.num_cs} charge states, elements {list(defects.element_names)[:2]} + impurities')

# %%
# Solve
# -----
#
# ``EQ`` returns one row per temperature: the Fermi level ``EFn`` (all
# energies are measured from the valence-band edge at the reference
# conditions; both band edges move with temperature), carrier
# densities ``n`` and ``p``, each defect's total concentration ``defects``
# (all its charge states summed, cm^-3) and each charge state's ``cs``.

eq = EQ(conditions, defects)
print('EF (eV) every 200 K:', np.round(eq.EFn[::4], 3))
print('largest |charge balance error| / (n + p):', np.max(np.abs(eq.charge_bal_err) / (eq.n + eq.p)))

# %%
# Which defects dominate?
# -----------------------
#
# Plot the eight defects with the highest concentration anywhere in the
# range, against 1000/T.  In the O-rich limit the oxygen interstitials
# (the split interstitials O_si and O_I,v2 most of all) are the most
# numerous native defects, followed by the gallium vacancies.  In full
# equilibrium every native defect dies away on cooling, and the Fermi level
# stays deep in the gap.  Real samples keep much of their high-temperature
# defect population because defects cannot move fast enough at low T: that
# is the subject of the quenching examples.

conc = np.asarray(eq.defects)
top = np.argsort(conc.max(axis=0))[::-1][:8]
names = list(defects.defect_names)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))
for j in top:
    ax1.semilogy(1000 / T, conc[:, j], label=f'${names[j]}$')
ax1.semilogy(1000 / T, eq.n, 'k--', label='electrons')
ax1.semilogy(1000 / T, eq.p, 'k:', label='holes')
ax1.set_xlabel('1000 / T (1/K)')
ax1.set_ylabel('concentration (cm$^{-3}$)')
ax1.set_ylim(1e6, 1e20)
ax1.legend(fontsize=7, ncol=2)
ax1.set_title('O-rich, nothing fixed')

ax2.plot(T, eq.EFn, label='$E_F$')
ax2.plot(T, conditions.EcT_equilibrium, 'k-', lw=0.8, label='$E_c(T)$')
ax2.plot(T, conditions.EvT_equilibrium, 'k-', lw=0.8, alpha=0.5, label='$E_v(T)$')
ax2.set_xlabel('T (K)')
ax2.set_ylabel('energy (eV)')
ax2.legend(fontsize=8)
ax2.set_title('Fermi level and band edges')
fig.tight_layout()

# %%
# Things to try
# -------------
#
# * Move toward the Ga-rich limit with ``ga2o3_problem(T, mu_O=-2)``: the
#   oxygen vacancies take over and the Fermi level rises.
# * Add an impurity, e.g. ``impurity_mu={'Sn': -5.7}``, to see a donor pin
#   the Fermi level near the conduction band.
# * ``conditions.Boltz_or_FD_flag = 'Boltz'`` switches the carriers to
#   Boltzmann statistics; ``conditions.vib_ent_flag`` sets the vibrational
#   entropy model.
