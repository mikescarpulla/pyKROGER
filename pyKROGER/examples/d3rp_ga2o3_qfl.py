"""Steady-state defect chargestates and self-trapped carriers in beta-Ga2O3 for
given quasi-Fermi levels of band electrons and holes (illumination or
injection), from the KROGER defect database and the rxns reaction database
(capture/emission/trapping kinetics with detailed balance).
Needs the G functions (the defect totals come from a full quench).
(MATLAB: D3RP/D3RP_Ga2O3_QFL_Master_Script.m)
"""

import matplotlib.pyplot as plt
import numpy as np

import _setup  # noqa: F401
from pykroger.constants import physical_constants
from pykroger.d3rp import ga2o3
from pykroger.d3rp.qfl import qfl_steady_state
from pykroger.defects_db import defects_db_load
from pykroger.io import save_json
from pykroger.kinetics import kinetic_species, rxns_load
from pykroger.struct import Struct

conditions = physical_constants()
conditions.defect_db_fname = ga2o3.DEFECT_DATABASE
conditions.rxns_db_fname = ga2o3.RXNS_DATABASE
defects = defects_db_load(conditions.defect_db_fname)
ga2o3.set_material_conditions(conditions)
ga2o3.set_thermo_conditions(conditions)
ga2o3.set_kinetic_conditions(conditions)
ga2o3.set_qfl_conditions(conditions)
rxns = rxns_load(conditions.rxns_db_fname, defects, conditions)

# steady state for every pair of quasi-Fermi levels
qfl = qfl_steady_state(conditions, defects, rxns)
print(f'{qfl.EFn.size} cases, Newton iterations {qfl.iterations.min()} to {qfl.iterations.max()}, '
      f'largest residual {qfl.residual.max():.1e}')
save_name = f'D3RP_Ga2O3_QFL_T{round(conditions.qfl_T)}K.json'
save_json(save_name, Struct(D3RP_qfl=qfl, conditions=conditions, defects=defects, rxns=rxns))
print(f'Saved results to {save_name}')

# carriers, recombination and the main defect chargestates vs QFL splitting
species = kinetic_species(defects, conditions, conditions.qfl_T)
splitting = qfl.EFn - qfl.EFp
fig, ax = plt.subplots(num=1)
for kc in range(species.ncar):
    ax.semilogy(splitting, qfl.C[:, species.icar[kc]], linewidth=1.5, label=species.names[species.icar[kc]])
ax.semilogy(splitting, np.abs(qfl.U_SRH), 'k--', label='|U_SRH| (cm$^{-3}$s$^{-1}$)')
ax.set_xlabel('E$_{Fn}$ - E$_{Fp}$ (eV)')
ax.set_ylabel('Concentration (cm$^{-3}$)')
ax.legend(loc='best')
ax.grid(True)
fig, ax = plt.subplots(num=2)
C_max = qfl.C.max(axis=0)
for k in np.flatnonzero((species.carrier < 0) & (C_max > 1e-3 * qfl.Cfam_target.max())):
    ax.semilogy(splitting, qfl.C[:, k], linewidth=1.5, label=species.names[k])
ax.set_xlabel('E$_{Fn}$ - E$_{Fp}$ (eV)')
ax.set_ylabel('Concentration (cm$^{-3}$)')
ax.set_title('Defect chargestates')
ax.legend(loc='best', fontsize='small')
ax.grid(True)
plt.show()
