"""
A pulse of electron-hole pairs in time (0D.TD)
==============================================

The previous example held the quasi-Fermi levels fixed.  Here nothing is
held: a light pulse makes electron-hole pairs at a given rate for 1 us, and
``DK`` (KROGER's 0D kinetics engine) follows every species in time through
the same capture, emission and trapping reactions, and then the recovery in
the dark.

A generation source is ``conditions.defect_generation``, the same field
the 1D solvers read: a dict with a ``name``, the ``species`` made (here one
electron and one hole per event), the rate ``rate_cm3_s``
(cm\\ :sup:`-3` s\\ :sup:`-1`) and a time table ``times_s`` /
``factors`` that scales the rate, linear between the points and held at
its end values outside them.  The same field makes defect pairs (Frenkel
pairs, for example) with other species; see the generation section.  The
temperature is ``conditions.T_anneal``, also shared with the 1D solvers.
(The older ``DK_T`` and ``DK_generation`` still work, with a note.)

The crystal is Sn-doped :math:`\\beta`-Ga\\ :sub:`2`\\ O\\ :sub:`3` at 300 K
after a full quench from 1273 K at :math:`\\mu_O = -1` eV, closed (an
infinite slab: no surfaces).  Electrons are the majority carriers, so the
interesting part is what happens to the few holes.
"""

import contextlib
import io

import matplotlib.pyplot as plt
import numpy as np

from pykroger.d3rp import ga2o3
from pykroger.kinetics import DK
from pykroger.kinetics.equilibrium import ambient_mu_table

with contextlib.redirect_stdout(io.StringIO()):
    conditions, defects, rxns = ga2o3.setup()
conditions.T_dep_matrix_mu_flag = 'Off'
conditions.mu_O_fixed = -1.0

# %%
# Time, temperature and the starting state
# ----------------------------------------
#
# ``DK_init = 'fullquench'`` starts from the defect totals of equilibrium
# at ``DK_init_T`` with the ambient ``DK_mu``, redistributed over
# chargestates at the run temperature.  ``DK_slab_thickness = inf`` turns the
# surface sinks off, so no atom enters or leaves.

conditions.DK_time = [0, 100]
conditions.T_anneal = 300
conditions.DK_init = 'fullquench'
conditions.DK_init_T = 1273.15
conditions.DK_mu_T = [300.0]
conditions.DK_mu = ambient_mu_table([300.0], 1, conditions, defects)
conditions.DK_slab_thickness = np.inf
conditions.DK_t_out = np.concatenate([[0], np.logspace(-12, 2, 57)])

# %%
# The pulse: 1e21 pairs cm\ :sup:`-3` s\ :sup:`-1` for 1 us
# ---------------------------------------------------------
#
# The rate rises over 1 ns, holds and stops, so 1e15 pairs cm\ :sup:`-3`
# are made in all.  (A rate that jumps from zero is also allowed, but the
# ramp lets the solver start with time steps that suit the slowest
# species.)

conditions.defect_generation = dict(name='electron-hole pairs', species=['e^{-}', 'h^{+}'], rate_cm3_s=1e21,
                                    times_s=[0, 1e-9, 1e-6, 1.001e-6], factors=[0, 1, 1, 0])
sol = DK(conditions, defects, rxns)
print(f'{sol.nsteps} time steps')

names = list(sol.names)
shown = ['h^{+}', 'STH_{1}^{+1}', 'V_{Ga1,ic}^{-2}', 'O_{i}^{-1}']
fig, ax = plt.subplots(figsize=(7, 4.5))
for name in shown:
    ax.loglog(sol.t[1:], sol.c[names.index(name), 1:], label=f'${name}$')
ax.axvspan(1e-9, 1e-6, color='gold', alpha=0.25, label='light on')
ax.set_ylim(1e2, 1e15)
ax.set_xlabel('Time (s)')
ax.set_ylabel('Concentration (cm$^{-3}$)')
ax.legend(fontsize=9)
ax.grid(True, which='major', alpha=0.4)
fig.tight_layout()

# %%
# Reading the result
# ------------------
#
# * **The electrons barely change**: 1e15 cm\ :sup:`-3` new electrons on
#   top of the Sn donors' electrons, a fraction of a percent.
# * **Free holes stay rare**: during the pulse a hole lives only a few
#   picoseconds (:math:`p/G`, printed below) before it is captured.  The
#   deep acceptor :math:`V_{Ga1,ic}^{3-}` becomes :math:`V_{Ga1,ic}^{2-}`
#   and then captures an electron, so most of the 1e15 holes have already
#   recombined by the end of the pulse; the few 1e13 cm\ :sup:`-3` left
#   trapped on :math:`V_{Ga1,ic}^{2-}` still outnumber the free and
#   self-trapped holes (STH) together.
# * **Recovery in the dark**: after the pulse the trapped holes recombine
#   with the abundant electrons within a millisecond, and every
#   concentration returns toward its value before the pulse.  The recovery times come from the capture cross
#   sections in the ``rxns`` database.

i_e, i_h, i_VGa2 = names.index('e^{-}'), names.index('h^{+}'), names.index('V_{Ga1,ic}^{-2}')
at_end_of_pulse = np.argmin(np.abs(sol.t - 1e-6))
print(f'hole lifetime during the pulse p/G = {sol.c[i_h, at_end_of_pulse] / 1e21:.1e} s')
print(f'electrons: {sol.c[i_e, 0]:.3e} before, {sol.c[i_e, at_end_of_pulse]:.3e} at the end of the pulse')
print(f'V_Ga1,ic 2-: {sol.c[i_VGa2, at_end_of_pulse]:.2e} cm^-3 at 1 us, {sol.c[i_VGa2, -1]:.2e} at {sol.t[-1]:g} s')
