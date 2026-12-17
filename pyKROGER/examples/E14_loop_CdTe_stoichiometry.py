"""E14: loop over the composition x = [Te]/([Te] + [Cd]) of CdTe (Intuon native defects).

Equilibrium at 1173 and 1073 K with the composition fixed by the
fixed-composition Newton solver (pykroger.materials.cdte.set_stoichiometry).
(MATLAB: examples/E14_loop_CdTe_stoichiometry.m.)
"""

import numpy as np

import _setup  # noqa: F401
from pykroger import EQ
from pykroger.loops import loop_calculation, loop_extract, report_check
from pykroger.materials import cdte

conditions, defects = cdte.default_conditions([1173, 1073])
values = 0.5 + np.linspace(-0.2e-4, 2e-4, 23)
loop_variables = [dict(name='x_Te', units='[Te]/([Te]+[Cd])', values=values, apply=cdte.set_stoichiometry)]
results = loop_calculation(conditions, defects, loop_variables, dict(quiet_flag='On'))
report_check('all points solved (failures)', int(np.sum(~results.ok)), 0)
names = results.item_names.elements
Cd = results.equilibrium.elements[:, names.index('Cd'), :]
Te = results.equilibrium.elements[:, names.index('Te'), :]
report_check('max |x - x_target|', np.max(np.abs(Te / (Te + Cd) - values[None, :])), 1e-12)
V_Cd = loop_extract(results, 'equilibrium', 'defects', 'V_{Cd}', 1, [0, 0]).data[:, 0]
V_Te = loop_extract(results, 'equilibrium', 'defects', 'V_{Te}', 1, [0, 0]).data[:, 0]
EF = loop_extract(results, 'equilibrium', 'carriers', 'EF', 1, [0, 0]).data[:, 0]
report_check('V_Cd rises with x (1 = no)', int(not np.all(np.diff(V_Cd) > 0)), 0)
report_check('V_Te falls with x (1 = no)', int(not np.all(np.diff(V_Te) < 0)), 0)
report_check('EF lower on the Te-excess end (1 = no)', int(EF[-1] >= EF[0]), 0)
reference = EQ(conditions, defects)
iCd, iTe = names.index('Cd'), names.index('Te')
x_Te_rich = reference.element_totals[:, iTe] / (reference.element_totals[:, iTe] + reference.element_totals[:, iCd])
print('Te-rich ambient: x - 1/2 =', x_Te_rich - 0.5)
report_check('Te-rich composition inside the sweep (1 = no)', int(not np.all((x_Te_rich > values[0]) & (x_Te_rich < values[-1]))), 0)
