"""
Steady state at fixed quasi-Fermi levels (0D.SS)
================================================

Under light or injection, electrons and holes are no longer described by
one Fermi level.  Each band keeps its own quasi-Fermi level, :math:`E_{Fn}`
for the conduction band and :math:`E_{Fp}` for the valence band, and

.. math::

    n = N_c \\exp\\left(-\\frac{E_c - E_{Fn}}{kT}\\right), \\qquad
    p = N_v \\exp\\left(-\\frac{E_{Fp} - E_v}{kT}\\right), \\qquad
    np = n_i^2 \\exp\\left(\\frac{E_{Fn} - E_{Fp}}{kT}\\right).

A defect level then sits between two reservoirs.  It captures electrons
from the conduction band and holes from the valence band, and emits them
back; its chargestates settle where capture and emission balance
(Shockley and Read, Phys. Rev. 87, 835 (1952),
https://doi.org/10.1103/PhysRev.87.835; Hall, Phys. Rev. 87, 387 (1952),
https://doi.org/10.1103/PhysRev.87.387).  Every emission rate in KROGER's
``rxns`` database comes from the capture rate by detailed balance, so with
:math:`E_{Fn} = E_{Fp}` the result is the ordinary dark occupation.

``qfl_steady_state`` solves exactly this problem:

* the band carriers are fixed by the two quasi-Fermi levels;
* the defect totals are fixed (here by a full quench from 2073 K);
* the chargestates and the self-trapped holes (STH) follow from the steady
  state of the capture, emission and trapping reactions;
* reactions that change a defect's identity (diffusion, complex formation)
  are frozen, and charge neutrality is **not** imposed, because the two
  quasi-Fermi levels are given, not solved for.

The example holds :math:`E_{Fn}` 0.1 eV below :math:`E_c` in Sn-doped
:math:`\\beta`-Ga\\ :sub:`2`\\ O\\ :sub:`3` and sweeps :math:`E_{Fp}` from
the dark value toward the valence band, as stronger and stronger light
would.  The defects and reactions are the D3RP Ga\\ :sub:`2`\\ O\\ :sub:`3`
databases shipped with pyKROGER.
"""

import contextlib
import io

import matplotlib.pyplot as plt
import numpy as np

from pykroger.d3rp import ga2o3
from pykroger.d3rp.qfl import qfl_steady_state
from pykroger.kinetics import kinetic_species

# %%
# The problem
# -----------
#
# ``ga2o3.setup()`` returns the conditions, the 17-defect database and the
# 269-reaction ``rxns`` database.  The O chemical potential is set directly
# (``T_dep_matrix_mu_flag = 'Off'``, :math:`\mu_O = -1` eV, moderately
# reducing), so no thermochemistry tables are needed; the Ga chemical
# potential follows from :math:`2\mu_{Ga} + 3\mu_O = -10.22` eV.  Sn is held
# at 1e18 cm\ :sup:`-3`.

with contextlib.redirect_stdout(io.StringIO()):
    conditions, defects, rxns = ga2o3.setup()
conditions.T_dep_matrix_mu_flag = 'Off'
conditions.mu_O_fixed = -1.0
ga2o3.set_qfl_conditions(conditions)
conditions.qfl_T = 300
conditions.qfl_totals_mode = 'fullquench'        # totals frozen at T_init = 2073 K
conditions.qfl_EF_ref = 'band_edges'
conditions.qfl_EFp_above_Ev = np.linspace(4.0, 0.3, 75)    # E_Fp - E_v, one entry per case
conditions.qfl_EFn_below_Ec = 0.1 * np.ones(75)              # E_c - E_Fn, the same for every case

result = qfl_steady_state(conditions, defects, rxns)
print(f'{result.EFn.size} cases, Newton iterations {result.iterations.min()} to {result.iterations.max()}, '
      f'largest residual {result.residual.max():.1e}')

# %%
# Carriers and chargestates against the splitting
# -----------------------------------------------
#
# The splitting :math:`E_{Fn} - E_{Fp}` measures how far from equilibrium
# the crystal is.  At small splitting the holes are far too few to matter.
# As the splitting grows, holes are captured by the deep acceptors (the Ga
# vacancy complexes go from 3- to 2- and 1-) and self-trap into STH, whose
# density follows :math:`p` because self-trapping is fast.

species = kinetic_species(defects, conditions, conditions.qfl_T)
names = list(species.names)
splitting = result.EFn - result.EFp
shown = ['e^{-}', 'h^{+}', 'STH_{1}^{+1}', 'V_{Ga1,ic}^{-3}', 'V_{Ga1,ic}^{-2}', 'V_{Ga1,ic}^{-1}',
         'O_{i}^{-2}', 'O_{i}^{-1}', 'Sn_{Ga}^{0}']
fig, (top, bottom) = plt.subplots(2, 1, figsize=(7, 8), sharex=True)
for name in shown:
    top.semilogy(splitting, result.C[:, names.index(name)], label=f'${name}$')
top.set_ylim(1e8, 1e19)
top.set_ylabel('Concentration (cm$^{-3}$)')
top.legend(fontsize=8, ncol=3)
top.grid(True, which='major', alpha=0.4)
bottom.semilogy(splitting, np.abs(result.U_SRH), label='through defects (SRH)')
bottom.semilogy(splitting, result.U_rad, '--', label='radiative')
bottom.set_ylim(1e-10, 1e30)
bottom.set_xlabel('$E_{Fn} - E_{Fp}$ (eV)')
bottom.set_ylabel('Recombination rate (cm$^{-3}$ s$^{-1}$)')
bottom.legend()
bottom.grid(True, which='major', alpha=0.4)
fig.tight_layout()

# %%
# Reading the result
# ------------------
#
# * **Detailed balance check.**  Both recombination rates rise as
#   :math:`\exp[(E_{Fn}-E_{Fp})/kT]`, a factor of 10 for every 60 meV,
#   because each is proportional to :math:`np - n_i^2`; both would vanish
#   where the two quasi-Fermi levels meet.  The printed slope below is
#   :math:`1/(kT\ln 10)` to four digits.
# * **Defects dominate recombination** by several orders of magnitude over
#   radiative recombination, as expected in a wide-gap oxide with deep
#   levels.
# * **The defect totals do not change**, only their chargestates.  To let
#   the defects themselves react, move or be created, use the time-dependent
#   solvers (next example, and the 1D examples).

i0 = names.index('V_{Ga1,ic}^{-3}')
print(f"V_Ga,ic 3- : {result.C[0, i0]:.2e} cm^-3 in the dark, {result.C[-1, i0]:.2e} at the largest splitting")
slope = np.polyfit(splitting[-20:], np.log10(np.abs(result.U_SRH[-20:])), 1)[0]
print(f'd log10(U_SRH) / d(E_Fn - E_Fp) = {slope:.2f} per eV (1/(kT ln 10) = {1 / (conditions.kB * 300 * np.log(10)):.2f})')
