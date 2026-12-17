"""
Anneal of a Ga2O3 wafer (1D.TR)
===============================

``D3RP1D`` follows a wafer in depth during an isothermal anneal:

* every defect chargestate, electron, hole and self-trapped hole is a
  species with its own electrochemical potential
  :math:`\\eta = g + kT\\ln(c/N) + q\\psi`, and its flux is driven by
  :math:`\\nabla\\eta` (diffusion and drift in one term);
* Poisson's equation is solved fully coupled with every continuity
  equation;
* the reactions of the ``rxns`` database run at every depth, with reverse
  rates by detailed balance;
* at each face the Fermi level is pinned and the defects are held in
  equilibrium with the ambient (here a fixed O chemical potential); Sn
  cannot leave.

The wafer is 10 um of Sn-doped (1e18 cm\\ :sup:`-3`)
:math:`\\beta`-Ga\\ :sub:`2`\\ O\\ :sub:`3`, fully quenched from
2073 K and then annealed for 60 s at 1273 K, at
:math:`\\mu_O = -0.5` eV throughout.  The wafer is symmetric, so only the
half from the front face to the middle is solved.  The run takes about
1.5 minutes.

To run your own scenario, change the fields below, or the ``set_*``
functions of ``pykroger.d3rp.ga2o3``.
"""

import contextlib
import io

import matplotlib.pyplot as plt
import numpy as np

from pykroger import D3RP1D
from pykroger.d3rp import ga2o3

with contextlib.redirect_stdout(io.StringIO()):
    conditions, defects, rxns = ga2o3.setup()
conditions.T_dep_matrix_mu_flag = 'Off'   # set mu_O directly; no thermochemistry tables needed
conditions.mu_O_fixed = -0.5
conditions.T_init = 2073.15               # the full quench that makes the starting state
conditions.T_anneal = 1273.15
conditions.fixed_element_names = ['Sn']
conditions.fixed_element_concs = [1e18]
conditions.thickness_um = 10
conditions.mesh_hmax_um = 0.5             # largest mesh step; the first is 0.5 nm at each face
conditions.EFs_ref = 'Ec'                 # surface Fermi level 1.0 eV below E_c at both faces
conditions.EFs_left_eV = 1.0
conditions.EFs_right_eV = 1.0
conditions.t_out = np.logspace(-6, np.log10(60), 13)

with contextlib.redirect_stdout(io.StringIO()):
    result = D3RP1D(conditions, defects, rxns, accept_warnings=True)
print(f'{result.nsteps} time steps, {result.prof[-1].x_um.size} mesh nodes')

# %%
# Defect profiles at four times
# -----------------------------
#
# ``result.prof[k]`` is the profile at ``result.t[k]``: ``x_um`` the depth,
# ``C`` every species, ``Cfam`` the total of each defect family (all
# chargestates), ``EC``, ``EV``, ``EFn``, ``EFp`` the band diagram.

families = list(result.fam_names)
shown = ['V_{Ga1,ic}', 'V_{Ga1,ic}-Sn_{Ga}', 'Sn_{Ga}', 'O_{i}']
times = [0, 4, 8, 13]
fig, axes = plt.subplots(2, 2, figsize=(8, 6.5), sharex=True, sharey=True)
for ax, k in zip(axes.ravel(), times):
    profile = result.prof[k]
    for name in shown:
        ax.semilogy(profile.x_um, profile.Cfam[:, families.index(name)], label=f'${name}$')
    ax.set_title(f't = {result.t[k]:.2g} s', fontsize=10)
    ax.set_ylim(1e11, 3e18)
    ax.grid(True, which='major', alpha=0.4)
for ax in axes[1]:
    ax.set_xlabel('Depth (um)')
for ax in axes[:, 0]:
    ax.set_ylabel('Family total (cm$^{-3}$)')
axes[0, 0].legend(fontsize=8)
fig.tight_layout()

# %%
# What happens
# ------------
#
# * **First 0.1 ms, everywhere at once**: the state quenched from 2073 K is
#   not in equilibrium at 1273 K, and the reactions inside the crystal
#   rearrange it long before anything can diffuse far (the diffusion length
#   of the fastest defects in 0.1 ms is about 0.1 um).  The Ga vacancy
#   complex :math:`V_{Ga1,ic}` and its pair with Sn grow, and Sn moves into
#   these pairs.
# * **Seconds**: the excess O interstitials, quenched in from 2073 K,
#   diffuse out through the faces, where the ambient holds them at their
#   1273 K value.
# * **The faces** sit at equilibrium with the ambient at all times, so the
#   near-surface values differ from the bulk.
# * **Compensation**: the vacancy complexes are acceptors, and in this
#   moderately oxidizing ambient they hold the bulk Fermi level about 1 eV
#   below :math:`E_c` despite 1e18 cm\ :sup:`-3` Sn (printed below).  The
#   pinned faces are then close to the bulk value, so the bands barely bend.

i_Oi = families.index('O_{i}')
middle = result.prof[-1].x_um.size - 1   # the last node of the half wafer is the middle
print(f'E_c - E_Fn in the middle at 60 s: {result.prof[-1].EC[middle] - result.prof[-1].EFn[middle]:.3f} eV')
print(f'O_i in the middle: {result.prof[0].Cfam[middle, i_Oi]:.2e} at t = 0, '
      f'{result.prof[-1].Cfam[middle, i_Oi]:.2e} cm^-3 at 60 s')
