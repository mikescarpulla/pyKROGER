"""E13: loop over the O2 partial pressure (X) and the total Sn content (Y) for beta-Ga2O3.

Equilibrium at 1500..1000 K with the Ga vacancies, V_Ga-V_O complexes and O
vacancies grouped.  The results are (num_T, num_items, num_pO2, num_Sn)
arrays saved to a JSON file.  (MATLAB: examples/E13_loop_Ga2O3_pO2_and_Sn.m;
needs the G functions.)
"""

import os
import tempfile
import time

import numpy as np

import _setup  # noqa: F401
from pykroger import EQ
from pykroger.loops import defect_groups_from_patterns, loop_calculation, loop_export, loop_extract, report_check
from pykroger.materials import ga2o3

conditions, defects = ga2o3.default_conditions(np.arange(1500, 999, -100))
iSn = list(defects.element_names).index('Sn')
conditions.fixed_conc_flag[iSn] = 1
conditions.num_fixed_elements = 1
conditions.indices_of_fixed_elements = [iSn]
conditions.fixed_conc_values[iSn] = 3e18
conditions.search_method_flag = 'Newton'

pO2_values = np.logspace(-8, 0, 5)
Sn_values = np.array([3e17, 3e18])
loop_variables = [dict(name='pO2', units='atm', values=pO2_values, apply=ga2o3.set_pO2),
                  dict(name='Sn total', units='cm^-3', values=Sn_values, field='fixed_conc_values', index=iSn)]
options = dict(grouping=defect_groups_from_patterns(defects, ['V_Ga', 'V_Ga-V_O', 'V_O'],
                                                    [r'^V_\{Ga[^-]*$', r'^V_\{Ga.*-.*V_\{O', r'^V_\{O[^-]*$']),
               fullquench_flag='On', save_file=os.path.join(tempfile.gettempdir(), 'KROGER_loop_Ga2O3_pO2_Sn.json'),
               quiet_flag='On')
t = time.time()
results = loop_calculation(conditions, defects, loop_variables, options)
print(f'{results.ok.size} points x {results.T.size} temperatures in {time.time() - t:.1f} s; saved to {options["save_file"]}')

num_T = conditions.T_equilibrium.size
report_check('shape of equilibrium.cs (mismatches)', int(results.equilibrium.cs.shape != (num_T, defects.num_cs, 5, 2)), 0)
report_check('all points solved (failures)', int(np.sum(~results.ok)), 0)
direct_conditions = ga2o3.set_pO2(conditions.copy(), defects, pO2_values[2])
direct_conditions.fixed_conc_values[iSn] = Sn_values[1]
direct = EQ(direct_conditions, defects)
from_loop = results.equilibrium.defects[:, :, 2, 1]
report_check('loop point vs direct solve: max rel. diff', np.max(np.abs(from_loop - direct.defects) / np.maximum(direct.defects, 1e-300)), 1e-10)
Sn_totals = results.equilibrium.elements[:, iSn, :, :]
report_check('Sn total at every point and T: max rel. error', np.max(np.abs(Sn_totals / Sn_values[None, None, :] - 1)), 1e-8)
curve = loop_extract(results, 'equilibrium', 'groups', 'V_Ga', 1, [0, 0, 1])
print(f'V_Ga at {curve.fixed_values[0]:g} K, Sn = {curve.fixed_values[1]:g} cm^-3 vs pO2: {curve.data[:, 0]}')
surface = loop_extract(results, 'equilibrium', 'groups', 'V_Ga', [1, 0], [0, 0, 1])
loop_export(curve, os.path.join(tempfile.gettempdir(), 'KROGER_loop_VGa_vs_pO2.txt'))
loop_export(surface, os.path.join(tempfile.gettempdir(), 'KROGER_loop_VGa_vs_pO2_T.json'))
