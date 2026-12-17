"""Kinetic sequential quenching (0D) of a beta-Ga2O3 wafer cooled from 1273 K to 400 K in 1000 s,
with diffusion to both faces of a 650 um wafer as sink reactions.  Needs the G functions.
(MATLAB: examples/KROGER_SQ_Ga2O3_script.m)"""

import matplotlib.pyplot as plt
import numpy as np

import _setup  # noqa: F401
from pykroger.d3rp import ga2o3
from pykroger.io import save_json
from pykroger.kinetics import SQ, ambient_mu_table, kinetic_network
from pykroger.struct import Struct

conditions, defects, rxns = ga2o3.setup()
conditions.SQ_time = [0, 1000]
conditions.SQ_T = [1273.15, 400]
conditions.SQ_t_out = np.linspace(0, 1000, 101)
conditions.SQ_mu_T = np.linspace(400, 1300, 46)
conditions.SQ_mu = ambient_mu_table(conditions.SQ_mu_T, 1, conditions, defects)
conditions.SQ_slab_thickness = 0.065
conditions.SQ_k2_extra = 0
sol = SQ(conditions, defects, rxns, None)
print(f'kinetic SQ: {sol.nsteps} steps ({sol.nrejected} rejected)')
m_end = kinetic_network(defects, conditions, sol.T[-1], rxns)
for f, name in enumerate(sol.fam_names):
    if np.max(sol.Cfam[f]) > 1e13:
        Ceq = sol.c_equilibrium[m_end.fam_members[f], -1].sum()
        print(f'  {name:<28s} start {sol.Cfam[f, 0]:.3e}  end {sol.Cfam[f, -1]:.3e}  (equilibrium at {sol.T[-1]:.0f} K: {Ceq:.3e})')
big = np.flatnonzero(sol.Cfam.max(axis=1) > 1e13)
fig, ax = plt.subplots()
for f in big:
    ax.semilogy(sol.T, sol.Cfam[f], label=sol.fam_names[f], linewidth=1.5)
ax.invert_xaxis()
ax.set_xlabel('T (K)')
ax.set_ylabel('family total (cm$^{-3}$)')
ax.legend(fontsize='small', loc='center left', bbox_to_anchor=(1, 0.5))
ax.set_title('Kinetic SQ, 650 um wafer, 1273 K -> 400 K in 1000 s')
fig.tight_layout()
save_json('KROGER_SQ_Ga2O3_result.json', Struct(sol=sol, conditions=conditions))
plt.show()
