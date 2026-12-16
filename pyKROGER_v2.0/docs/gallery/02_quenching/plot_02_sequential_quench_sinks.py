"""
Sequential quenching: cooling with diffusion to sinks and sources
=================================================================

Between the two limits (equilibrium all the way down, or everything frozen
at the anneal temperature) is what really happens: the defects keep
reacting and diffusing while the sample cools, more and more slowly, until
they stop.  ``pykroger.kinetics.SQ`` integrates this in time.

**What SQ includes** (it is the 0D kinetic solver ``DK`` with a cooling
temperature history):

* the reaction network of the ``rxns`` database: capture and emission of
  carriers, formation and break-up of complexes, Frenkel recombination,
  each with detailed balance, so the network relaxes to the equilibrium
  that ``EQ`` would give;
* **sinks and sources**: a defect can diffuse to a free surface or another
  fixed sink and exchange its atoms with the ambient there.  For a slab of
  thickness *L* with both faces open the sink strength is
  :math:`k^2 = \\pi^2/L^2` (``SQ_slab_thickness``), and the rate of
  :math:`X^q \\rightarrow` (its atoms, at the ambient chemical potentials)
  :math:`+\\,|q|` carriers is :math:`D_X k^2 c_X`, with the reverse rate set
  by detailed balance.  So a surface is a sink when the bulk holds more of
  a defect than the ambient wants, and a source when it holds fewer;
* fixed element totals (here 1e18 Sn/cm^3, which cannot leave).

The problem is the Ga2O3 kinetic set-up ``pykroger.d3rp.ga2o3.setup()``
(17 native and Sn-related defects and 269 reactions, with literature
values cited in its source), cooled from 1273 K to 400 K in O2.  Its
chemical potentials are held at the O-rich limit here
(``T_dep_matrix_mu_flag = 'Off'``), so no thermochemistry tables are needed.
"""

import matplotlib.pyplot as plt
import numpy as np

from pykroger.d3rp import ga2o3
from pykroger.kinetics import SQ, ambient_mu_table

conditions, defects, rxns = ga2o3.setup()
conditions.T_dep_matrix_mu_flag = 'Off'     # mu_O = mu_O_fixed, mu_Ga from 2 mu_Ga + 3 mu_O = -10.22 eV
conditions.mu_O_fixed = 0.0


def cool(seconds, thickness_cm):
    """Linear cooling 1273 K -> 400 K in `seconds`, slab of the given thickness."""
    c = conditions.copy()
    c.SQ_time = [0, seconds]
    c.SQ_T = [1273.15, 400]
    c.SQ_t_out = np.linspace(0, seconds, 101)
    c.SQ_mu_T = np.linspace(400, 1300, 46)                  # the ambient, tabulated in T
    c.SQ_mu = ambient_mu_table(c.SQ_mu_T, 1, c, defects)
    c.SQ_slab_thickness = thickness_cm
    c.SQ_k2_extra = 0                                       # no other sinks (dislocations, ...)
    return SQ(c, defects, rxns, None)


runs = {
    'cooled in 10 s': cool(10, 0.065),
    'cooled in 1e4 s': cool(1e4, 0.065),
}

# %%
# Gallium vacancies and free Sn during cooling
# --------------------------------------------
#
# ``sol.Cfam`` holds each defect family (all charge states and
# configurations of one defect) at the output times; ``sol.fam_names``
# names them.

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))
for label, sol in runs.items():
    names = list(sol.fam_names)
    vacancies = sum(sol.Cfam[f] for f, name in enumerate(names) if name.startswith('V_{Ga') and 'Sn' not in name)
    paired = sum(sol.Cfam[f] for f, name in enumerate(names) if name.startswith('V_{Ga') and 'Sn' in name)
    line, = ax1.semilogy(sol.T, vacancies, label=label)
    ax2.semilogy(sol.T, paired, color=line.get_color(), label=label)
ax1.invert_xaxis()
ax2.invert_xaxis()
ax1.set_xlabel('T (K)')
ax1.set_ylabel('isolated V$_{Ga}$, all configurations (cm$^{-3}$)')
ax1.set_ylim(1e6, 1e18)
ax2.set_xlabel('T (K)')
ax2.set_ylabel('V$_{Ga}$-Sn$_{Ga}$ complexes (cm$^{-3}$)')
ax1.legend(fontsize=8)
fig.tight_layout()

for label, sol in runs.items():
    print(f'{label:<22s} {sol.nsteps} time steps')

# %%
# Reading the result
# ------------------
#
# * Isolated gallium vacancies disappear on cooling, mostly by meeting Sn
#   and forming V_Ga-Sn_Ga complexes: the complexes grow from 1.5e17 to
#   3.3e17 cm^-3 while the isolated vacancies fall.  The total number of
#   Ga vacancies, free and paired, hardly changes.
# * Cooling in 10 s instead of 1e4 s leaves about 250 times more isolated
#   vacancies at 400 K (8e13 against 3e11 cm^-3): they freeze in near 600 K.
# * Here the wafer faces barely matter.  With 1e18 Sn/cm^3 a vacancy finds
#   a Sn atom about 10 nm away, far sooner than it can reach a surface, and
#   the same run for a 2 um film gives the same vacancies to two digits.
# * The sink reactions use the bulk carrier densities for the reverse
#   (source) rate.  Started far from equilibrium with the ambient, the
#   density the sink would hold (:math:`c_b`) can exceed the sites of the
#   defect (:math:`N`); the sink then fills the sites as a Langmuir
#   (Fermi-Dirac) occupancy, :math:`c_b' = c_b/(1 + c_b/N)`, which equals
#   :math:`c_b` when :math:`c_b \ll N`.  Even so, start SQ and DK runs in
#   equilibrium with the ambient, as here, or check the element totals over
#   time.
#
# The same calculation with the G functions installed (``conditions.T_dep_
# matrix_mu_flag = 'On'``) uses the real chemical potentials of Ga2O3 in O2
# at each temperature: ``examples/sq_ga2o3.py`` in the repository.
