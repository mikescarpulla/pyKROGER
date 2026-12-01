"""E16: radiation damage in CdTe at 300 K: Cd Frenkel pairs created at 1e15 cm^-3 s^-1
for 100 s in a closed crystal, then recovery.  (MATLAB: examples/E16_DK_radiation_damage.m)"""

import numpy as np

import _setup  # noqa: F401
from pykroger.kinetics import DK, DK_generation_source
from pykroger.loops import report_check
from pykroger.materials import cdte

conditions, defects, rxns, _ = cdte.kinetic_setup(True)
conditions.DK_time = [0, 1e4]
conditions.DK_T = 300
conditions.DK_mu_T = 300
conditions.DK_mu = [-0.9, 0]
conditions.DK_slab_thickness = np.inf
conditions.DK_init = 'equilibrium'
conditions.DK_t_out = np.concatenate([[0], np.logspace(-3, 2, 21), np.logspace(2.05, 4, 15)])
conditions.DK_equilibrium_flag = 'Off'
dark = DK(conditions, defects, rxns)
relevant = dark.c[:, 0] > 1
report_check('(1) no source: max rel. change of the equilibrium', np.max(np.abs(dark.c[relevant] / dark.c[relevant, :1] - 1)), 1e-6)
conditions.DK_generation = [DK_generation_source('Cd Frenkel pairs', ['V_{Cd}^{-2}', 'Cd_{i,Te}^{+2}'], [1, 1], [0, 100], [1e15, 1e15])]
sol = DK(conditions, defects, rxns)
print(f'{sol.nsteps} steps')
pairs_created = 1e15 * 100
report_check('(2) Cd, Te totals in the defects: max change / pairs created',
             np.max(np.abs(sol.element_totals_defects - sol.element_totals_defects[:, :1])) / pairs_created, 1e-8)
report_check('(3) max |net charge| / (n + p)', np.max(np.abs(sol.q @ sol.c) / (sol.c[0] + sol.c[1])), 1e-8)
iV = sol.fam_names.index('V_{Cd}')
i100 = int(np.argmin(np.abs(sol.t - 100)))
start, peak, end = sol.Cfam[iV, 0], sol.Cfam[iV, i100], sol.Cfam[iV, -1]
print(f'V_Cd: {start:.3e} at the start, {peak:.3e} after 100 s, {end:.3e} after 1e4 s')
report_check('(4) V_Cd rises during the irradiation (start/peak, must be < 1)', start / peak, 1)
report_check('(5) V_Cd recovers after it ((end - start)/(peak - start), must be < 1)', (end - start) / (peak - start), 1)
inside = (sol.t > 0) & (sol.t < 100)
report_check('(6) recorded generation rate / 1e15 - 1', np.max(np.abs(sol.generation_rates[0, inside] / 1e15 - 1)), 1e-12)
