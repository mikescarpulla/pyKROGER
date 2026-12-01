"""E04: conditions.vibent_f_S scales the 'Quantum' vibrational entropy term (0 = none, 1 = full).

Checks: f_S = 1 is identical to leaving the field out, f_S = 0 to vib_ent_flag
= 'Off', the term is linear in f_S, and EF changes smoothly with f_S.
(MATLAB: examples/E04_vibrational_entropy_fraction.m; needs the G functions.)
"""

import numpy as np

import _setup  # noqa: F401
from pykroger import EQ, FQ
from pykroger.loops import report_check
from pykroger.materials import ga2o3
from pykroger.vibrational import defect_vibrational_TdS

conditions, defects = ga2o3.default_conditions([1500, 1000])
a = EQ(conditions, defects)
fa = FQ(a, conditions, defects)
c = conditions.copy()
c.vibent_f_S = 1
b = EQ(c, defects)
fb = FQ(b, c, defects)
report_check('f_S = 1 vs no field: max |dc|/c (equilibrium)', np.max(np.abs(b.cs - a.cs) / np.maximum(a.cs, 1e-300)), 0)
report_check('f_S = 1 vs no field: max |dc|/c (full quench)', np.max(np.abs(fb.cs - fa.cs) / np.maximum(fa.cs, 1e-300)), 0)
c0 = conditions.copy()
c0.vibent_f_S = 0
z = EQ(c0, defects)
fz = FQ(z, c0, defects)
co = conditions.copy()
co.vib_ent_flag = 'Off'
o = EQ(co, defects)
fo = FQ(o, co, defects)
report_check('f_S = 0 vs Off: max |dc|/c (equilibrium)', np.max(np.abs(z.cs - o.cs) / np.maximum(o.cs, 1e-300)), 1e-12)
report_check('f_S = 0 vs Off: max |dc|/c (full quench)', np.max(np.abs(fz.cs - fo.cs) / np.maximum(fo.cs, 1e-300)), 1e-12)
T = conditions.T_equilibrium[0]
ch = conditions.copy()
ch.vibent_f_S = 0.5
full = defect_vibrational_TdS(defects, conditions, conditions.kB * T, T)
half = defect_vibrational_TdS(defects, ch, conditions.kB * T, T)
report_check('max |T*dS_vib(f_S = 0.5) - 0.5*T*dS_vib(f_S = 1)| (eV)', np.max(np.abs(half - 0.5 * full)), 1e-14)
f_S_list = np.linspace(0, 1, 11)
EF_list = np.zeros((f_S_list.size, conditions.T_equilibrium.size))
for k, f_S in enumerate(f_S_list):
    ch.vibent_f_S = f_S
    EF_list[k, :] = EQ(ch, defects).EFn
print(f'\nEF (eV) at {conditions.T_equilibrium} K:')
for f_S, row in zip(f_S_list, EF_list):
    print(f'  f_S = {f_S:.1f}  {np.round(row, 5)}')
report_check('EF at f_S = 0 and 1 vs the solves above: max |dEF| (eV)',
             np.max(np.abs(np.concatenate([EF_list[0] - z.EFn, EF_list[-1] - a.EFn]))), 1e-10)
report_check('largest EF change between neighbouring f_S (eV)', np.max(np.abs(np.diff(EF_list, axis=0))), 0.05)
