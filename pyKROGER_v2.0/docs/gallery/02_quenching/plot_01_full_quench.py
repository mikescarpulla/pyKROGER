"""
The full quench: freezing the defects of an anneal
==================================================

At room temperature almost no defect in Ga2O3 can move, so equilibrium at
300 K says little about a real sample.  The *full quench* is the opposite
limit: cool so fast that **every defect total stays at its value at the
anneal temperature**, while electrons, holes and the charge states of each
defect (which only need a carrier to be captured or emitted) come to
equilibrium at the new temperature.

``FQ(equilibrium, conditions, defects)`` does this: it takes the defect
totals of each row of an ``EQ`` solution and solves charge balance again at
``conditions.T_fullquench`` (300 K by default).  Its result has the same
fields as ``EQ``.

This example anneals Sn-doped Ga2O3 (1e18 Sn/cm^3) at 900-1700 K in three
ambients and asks how many free electrons the sample has at room
temperature afterwards.
"""

import matplotlib.pyplot as plt
import numpy as np

from docs_problems import element_index, ga2o3_problem
from pykroger import EQ, FQ

T_anneal = np.arange(1700, 899, -50.0)


def sn_doped(mu_O):
    """Ga2O3 with 1e18 Sn/cm^3 held fixed, at the anneal temperatures."""
    conditions, defects = ga2o3_problem(T_anneal, mu_O=mu_O)
    iSn = element_index(defects, 'Sn')
    conditions.fixed_conc_flag[iSn] = 1
    conditions.num_fixed_elements = 1
    conditions.indices_of_fixed_elements = [iSn]
    conditions.fixed_conc_values[iSn] = 1e18
    conditions.search_method_flag = 'Newton'
    return conditions, defects


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))
for mu_O, label in ((0.0, r'O-rich, $\mu_O$ = 0'), (-1.0, r'$\mu_O$ = -1 eV'), (-2.0, r'$\mu_O$ = -2 eV')):
    conditions, defects = sn_doped(mu_O)
    eq = EQ(conditions, defects)          # equilibrium at each anneal temperature
    fq = FQ(eq, conditions, defects)      # the same defects, frozen, at 300 K
    line, = ax1.semilogy(T_anneal, fq.n, label=label)
    ax1.semilogy(T_anneal, eq.n, '--', color=line.get_color(), lw=0.8)
    ax2.plot(T_anneal, fq.EFn, color=line.get_color(), label=label)

ax1.set_xlabel('anneal temperature (K)')
ax1.set_ylabel('electrons (cm$^{-3}$)')
ax1.set_title('solid: at 300 K after a full quench\ndashed: at the anneal temperature')
ax1.set_ylim(1e10, 3e18)
ax1.legend(fontsize=8)
ax2.set_xlabel('anneal temperature (K)')
ax2.set_ylabel('$E_F$ at 300 K (eV)')
ax2.set_title('Fermi level after the quench')
fig.tight_layout()

# %%
# Reading the result
# ------------------
#
# * In a reducing ambient (:math:`\mu_O` = -2 eV) nearly all of the Sn
#   gives its electron after anneals at 1300 K and above.
# * At lower anneal temperatures, in every ambient, equilibrium binds more
#   of the Sn into V_Ga-Sn_Ga complexes (see the constrained-equilibrium
#   example), and once frozen in they hold its electrons: after a 900 K
#   anneal even the reducing case keeps only 1.4e17 electrons.  A real
#   900 K anneal would not reach this equilibrium, which is why the
#   kinetic examples below matter.
# * O-rich anneals add gallium vacancies and oxygen interstitials, which
#   keep the electrons below 1e16 after any anneal; above 1650 K they
#   outnumber the Sn and the Fermi level drops to midgap.
# * The electron density at the anneal temperature (dashed) is not what is
#   measured afterwards: the frozen defects change charge state on cooling.
#
# The full quench is a limit.  The next examples let the defects keep
# moving during the cooling, which is what the real sample does.
