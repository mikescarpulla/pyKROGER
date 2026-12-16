"""
Fixed host composition, and whether the answer is unique
========================================================

A sealed ampoule or a capped wafer exchanges no oxygen with its
surroundings, so its composition is fixed and the chemical potentials have
to follow from it.  KROGER does this with linear constraints on the element
totals held in defects:

.. math::

    A\\,[\\text{element totals}] = b .

For Ga2O3 the natural constraint is the deviation from stoichiometry,
:math:`\\delta = [O] - \\tfrac{3}{2}[Ga]` (oxygen atoms per cm^3 in excess of
Ga2O3), so ``A = [-1.5, 1, 0, ...]`` (columns Ga, O, impurities).  The host
condition :math:`2\\mu_{Ga} + 3\\mu_O = \\Delta H_f` is kept by giving the
host coefficients ``[2, 3, 0, ...]``; each row of ``A`` must be orthogonal to
them, because a whole formula unit of Ga2O3 does not change the composition.

**Is the solution unique?**  In the dilute-defect model, yes.  Write

.. math::

    \\phi(\\mu, E_F) = k_B T \\sum_k c_k + (\\text{carrier terms}),

where each :math:`c_k \\propto \\exp[(\\sum_i n_{ki}\\mu_i - q_k E_F)/k_B T]`
and the carrier terms are the Fermi-Dirac integrals whose :math:`E_F`
derivatives are :math:`n` and :math:`-p`.  Every term is convex in
:math:`(\\mu, E_F)`, so :math:`\\phi` is convex.  Its :math:`\\mu_i`
derivatives are the element totals and its :math:`E_F` derivative is minus
the net charge, so charge balance picks the :math:`E_F` that minimises
:math:`\\phi` at fixed :math:`\\mu`.  Minimising a convex function over some
of its variables leaves a convex function of the rest,
:math:`\\psi(\\mu) = \\min_{E_F}\\phi`, and the element totals are its
gradient.  The gradient of a convex function is a monotone map, so along the
host line :math:`\\delta` can only rise as :math:`\\mu_O` rises: each
:math:`\\delta` is reached at one :math:`\\mu_O` at most, and Newton's
method cannot land on a second root.

Two limits on this statement:

* **Existence.**  :math:`\\delta` is bounded by its values at the Ga-rich
  and O-rich limits.  Ask for more and KROGER still returns an answer, with
  :math:`\\mu_O` outside the window where Ga2O3 is stable; in reality a
  second phase (O2 gas or liquid Ga) forms.  Check the chemical potentials
  you get back.
* **Non-dilute models.**  Site blocking and other interactions break the
  sum-of-exponentials form.  A scan like the one below is then the
  practical check.
"""

import matplotlib.pyplot as plt
import numpy as np

from docs_problems import DH_GA2O3, element_index, element_totals, ga2o3_problem, set_mu_O
from pykroger import EQ

T = 1300.0
conditions, defects = ga2o3_problem([T])
iGa, iO = element_index(defects, 'Ga'), element_index(defects, 'O')
A = np.zeros(defects.num_elements)
A[iGa] = -1.5
A[iO] = 1.0
host = np.zeros(defects.num_elements)
host[iGa] = 2.0
host[iO] = 3.0

# %%
# Scan: the composition as a function of mu_O
# --------------------------------------------
#
# Solve with nothing fixed across the stability window and record
# :math:`\delta`.  It rises steadily from Ga-rich (negative, oxygen
# deficient) to O-rich (positive, oxygen excess).

mu_O_values = np.linspace(DH_GA2O3 / 3, 0, 31)
delta = []
for mu_O in mu_O_values:
    set_mu_O(conditions, defects, mu_O)
    delta.append((element_totals(EQ(conditions, defects), defects) @ A)[0])
delta = np.array(delta)
print('delta rises at every step of the scan:', bool(np.all(np.diff(delta) > 0)))

# %%
# Solve for mu_O from the composition, from four different starting points
# -------------------------------------------------------------------------
#
# Take the composition made at :math:`\mu_O = -1` eV as the target, then
# start the fixed-composition solver at four very different guesses.

set_mu_O(conditions, defects, -1.0)
target = (element_totals(EQ(conditions, defects), defects) @ A)[0]

found = []
for start in (-3.0, -2.0, -0.5, 0.0):
    closed = conditions.copy()
    set_mu_O(closed, defects, start)                  # the starting guess
    closed.fixed_composition_flag = 'On'
    closed.fixed_composition_A = A
    closed.fixed_composition_b = target
    closed.fixed_composition_host_coeffs = host
    closed.search_method_flag = 'Newton'
    sol = EQ(closed, defects)
    found.append(sol.mu[0, iO])
    print(f'start mu_O = {start:5.2f} eV  ->  mu_O = {sol.mu[0, iO]:.12f} eV, EF = {sol.EFn[0]:.6f} eV, '
          f'{int(sol.newton_iterations[0])} Newton steps')

fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(mu_O_values, delta, 'o-', ms=3, label=r'scan, nothing fixed')
ax.axhline(target, color='gray', lw=0.8)
ax.plot(found, [target] * len(found), 'r*', ms=12, label='fixed-composition solutions (4 starts)')
ax.set_yscale('symlog', linthresh=1e8)     # log scale on both sides of zero
ax.set_xlabel(r'$\mu_O$ (eV)')
ax.set_ylabel(r'$\delta$ (cm$^{-3}$)')
ax.set_title(r'$\delta = [O] - 1.5[Ga]$ at 1300 K')
ax.legend(fontsize=8)
fig.tight_layout()

# %%
# Asking for a composition outside the window
# -------------------------------------------
#
# Three times the O-rich excess: the solver converges, but to
# :math:`\mu_O > 0`, where O2 gas would form instead.

beyond = conditions.copy()
beyond.fixed_composition_flag = 'On'
beyond.fixed_composition_A = A
beyond.fixed_composition_b = 3 * delta[-1]
beyond.fixed_composition_host_coeffs = host
beyond.search_method_flag = 'Newton'
mu_beyond = EQ(beyond, defects).mu[0, iO]
print(f'delta = 3 x (O-rich value): mu_O = {mu_beyond:.3f} eV, above the O-rich limit of 0')

# %%
# A sealed sample at several temperatures
# ---------------------------------------
#
# Keep the same :math:`\delta` and change temperature, as in a closed
# ampoule.  The chemical potentials now move with temperature, which is
# what makes fixed-composition anneals differ from anneals in a gas.  On
# cooling, the point defects can hold less and less excess oxygen, so
# :math:`\mu_O` climbs; at 900 K it passes the O-rich limit, meaning this
# much excess oxygen can no longer stay dissolved and would leave as O2 or
# a second phase (the same warning as above).

T_list = np.arange(1700, 899, -100.0)
sealed, defects = ga2o3_problem(T_list, mu_O=-1.0)
sealed.fixed_composition_flag = 'On'
sealed.fixed_composition_A = A
sealed.fixed_composition_b = np.full(T_list.size, target)
sealed.fixed_composition_host_coeffs = host
sealed.search_method_flag = 'Newton'
s = EQ(sealed, defects)

fig, ax = plt.subplots(figsize=(6, 3.8))
ax.plot(T_list, s.mu[:, iO], 'o-')
ax.axhline(0, color='gray', ls='--', lw=0.8, label='O-rich limit')
ax.legend(fontsize=8)
ax.set_xlabel('T (K)')
ax.set_ylabel(r'$\mu_O$ (eV)')
ax.set_title(r'$\mu_O$ of a sample with fixed $\delta$')
fig.tight_layout()
