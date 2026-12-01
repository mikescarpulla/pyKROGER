"""E18: Te implantation into CdTe at 900 K (1e17 cm^-3 over 1000 s) with Te precipitate seeds.
(MATLAB: examples/E18_DK_implantation.m)"""

import numpy as np

import _setup  # noqa: F401
from pykroger.kinetics import DK, DK_generation_source, kinetic_network, precips_setup
from pykroger.loops import report_check
from pykroger.materials import cdte

conditions, defects, rxns, precips = cdte.kinetic_setup(True)
conditions.DK_time = [0, 1.1e4]
conditions.DK_T = 900
conditions.DK_mu_T = 900
conditions.DK_mu = [-0.9, 0]
conditions.DK_slab_thickness = np.inf
conditions.DK_init = 'equilibrium'
conditions.DK_equilibrium_flag = 'Off'
conditions.DK_t_out = np.concatenate([[0], np.logspace(-2, 3, 26), 1000 + np.logspace(0, 4, 13)])
cells = precips_setup(precips, kinetic_network(defects, conditions, 900, rxns), defects)
seed = np.zeros(cells[0].nz)
seed[np.flatnonzero((cells[0].cell_a <= 1000) & (cells[0].cell_b >= 1000))[0]] = 1e12
conditions.DK_init_precips = seed
dose = 1e17
conditions.DK_generation = [DK_generation_source('Te implant', ['Te_{I,split}^{0}'], [1], [0, 1000], [dose / 1000, dose / 1000])]
sol = DK(conditions, defects, rxns, precips)
print(f'{sol.nsteps} steps')
iTe = sol.element_names.index('Te')
iCd = sol.element_names.index('Cd')
Te = sol.element_totals_defects[iTe] + sol.element_totals_precips[iTe]
Cd = sol.element_totals_defects[iCd] + sol.element_totals_precips[iCd]
report_check('(1) Te added / dose - 1', abs((Te[-1] - Te[0]) / dose - 1), 1e-6)
report_check('(2) Cd change / dose', np.max(np.abs(Cd - Cd[0])) / dose, 1e-8)
ie, ih = sol.names.index('e^{-}'), sol.names.index('h^{+}')
report_check('(3) max |net charge| / (n + p)', np.max(np.abs(sol.q @ sol.c) / (sol.c[ie] + sol.c[ih])), 1e-6)
in_precipitates = sol.element_totals_precips[iTe, -1] - sol.element_totals_precips[iTe, 0]
print(f'precipitates {sol.precips_number[0, -1]:.3e} cm^-3, mean radius {sol.precips_mean_radius_nm[0, -1]:.2f} nm')
report_check('(4) implanted Te not in precipitates (fraction)', 1 - in_precipitates / dose, 0.1)
