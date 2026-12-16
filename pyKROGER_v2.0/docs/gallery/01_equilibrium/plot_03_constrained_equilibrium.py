"""
Constrained equilibrium: fixed dopant totals and fixed defects
==============================================================

Often a chemical potential is not known but a total is: a wafer is doped
with 1e18 Sn/cm^3, or a defect is known to be present at some density
whatever the temperature.  KROGER takes such constraints in two forms.

**Fixed element totals.**  Mark element *i* as fixed and give its total.
KROGER then solves for its chemical potential :math:`\\mu_i` together with
the Fermi level, so that all the defects holding element *i* add up to the
total:

.. math::

    \\sum_k n_{ki}\\, c_k(E_F, \\mu) = [i]_{fixed}, \\qquad
    p - n + \\sum_k q_k c_k = 0 .

**Fixed defects.**  Mark a defect as fixed and give its total
concentration.  Its charge states then share that total by their Boltzmann
weights at the current Fermi level, and it takes no part in the element
balance.  This is how a defect frozen in from earlier processing is held.

Both constraints are solved by Newton's method on
:math:`x = [E_F;\\, \\mu_{fixed}]`, falling back to nested bisection if
Newton stalls (``conditions.search_method_flag = 'Newton'``).
"""

import matplotlib.pyplot as plt
import numpy as np

from docs_problems import defect_index, element_index, element_totals, ga2o3_problem
from pykroger import EQ

T = np.arange(2100, 699, -100.0)
conditions, defects = ga2o3_problem(T, mu_O=0.0)
iSn = element_index(defects, 'Sn')

# %%
# Fixed Sn total
# --------------
#
# Hold 1e18 Sn/cm^3 at every temperature.  Sn's chemical potential is
# unknown (-30 eV means "absent"); KROGER finds it.

doped = conditions.copy()
doped.fixed_conc_flag[iSn] = 1
doped.num_fixed_elements = 1
doped.indices_of_fixed_elements = [iSn]
doped.fixed_conc_values[iSn] = 1e18
doped.search_method_flag = 'Newton'
sn = EQ(doped, defects)

print('Sn total / 1e18 - 1, worst case:', np.max(np.abs(element_totals(sn, defects)[:, iSn] / 1e18 - 1)))
print('mu_Sn (eV) found at 2100 K and 700 K:', sn.mu[0, iSn].round(3), sn.mu[-1, iSn].round(3))

# %%
# A fixed defect
# --------------
#
# Hold the gallium vacancy V_GaI at 1e17 cm^-3 at every temperature, with
# no Sn.  ``site_blocking_flag`` decides whether the fixed defects take
# lattice sites away from the others ('On_Infinite' does).

iV = defect_index(defects, 'V_{GaI}')
frozen = conditions.copy()
frozen.fixed_defects[iV] = 1
frozen.num_fixed_defects = 1
frozen.fixed_defects_concentrations = np.zeros(defects.num_defects)
frozen.fixed_defects_concentrations[iV] = 1e17
frozen.site_blocking_flag = 'On_Infinite'
fx = EQ(frozen, defects)

free = EQ(conditions, defects)

# %%
# Compare the three cases
# -----------------------
#
# Sn on a Ga site is a shallow donor, but in full O-rich equilibrium it is
# not free to give its electron away.  At 2100 K the electrons reach about
# 7e17 cm^-3; on cooling, gallium vacancies bind the Sn into V_Ga-Sn_Ga
# complexes (2.9e17 cm^-3 of V_Ga,ic-2Sn_GaII at 700 K, holding 5.8e17 Sn) that are
# acceptors, so the Sn compensates itself and the electron density falls
# far below 1e18.  This self-compensation in O-rich equilibrium is why the
# cooling path matters so much in Sn-doped Ga2O3, and the V_Ga-Sn_Ga
# complexes come back in the quenching examples.
#
# The fixed gallium vacancies are deep acceptors: they pull the Fermi level
# down wherever nothing else outnumbers them.

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))
for sol, label in ((free, 'nothing fixed'), (sn, '[Sn] = 1e18 fixed'), (fx, '[V$_{GaI}$] = 1e17 fixed')):
    ax1.plot(T, sol.EFn, label=label)
    ax2.semilogy(T, sol.n, label=label)
ax1.plot(T, conditions.EcT_equilibrium, 'k-', lw=0.8, label='$E_c(T)$')
ax1.set_xlabel('T (K)')
ax1.set_ylabel('$E_F$ (eV)')
ax1.legend(fontsize=8)
ax2.set_xlabel('T (K)')
ax2.set_ylabel('electrons (cm$^{-3}$)')
ax2.set_ylim(1e5, 1e19)
fig.tight_layout()

# %%
# Notes
# -----
#
# * Any number of elements and defects can be fixed at once; with
#   ``conditions.T_dep_fixed_defect_flag = 'On'`` the fixed defect
#   concentrations can change with temperature (one row per T).
# * A fixed element total must be one the defects can actually make: an
#   element held only in defects that also hold another fixed element in a
#   different ratio may have no solution.  KROGER checks this before it
#   starts (``composition_feasibility_check_flag``) and stops with an error
#   rather than returning a wrong answer.
