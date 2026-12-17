"""E01: the bracketed Newton EF solver and the legacy grid search + root finding give the same EF.

Charge balance at fixed chemical potentials is strictly monotone in EF, so it
has exactly one root.  Cases: beta-Ga2O3 (Varley database), pO2 = 1 atm,
2100..500 K, (1) undoped, (2) Na = 1e17 cm^-3, (3) one fixed defect with site
blocking (method 2), and (4) the full quench to 300 K.
(MATLAB: examples/E01_EF_solver_bracketed_Newton.m; needs the G functions.)
"""

import time

import numpy as np

import _setup  # noqa: F401
from pykroger import EQ, FQ
from pykroger.loops import report_check
from pykroger.materials import ga2o3

conditions, defects = ga2o3.default_conditions()
for Na in (0, 1e17):
    c = conditions.copy()
    c.Na = Na
    c.EF_solver_flag = 'grid_fzero'
    t = time.time()
    a = EQ(c, defects)
    ta = time.time() - t
    c.EF_solver_flag = 'bracketed_newton'
    t = time.time()
    b = EQ(c, defects)
    tb = time.time() - t
    print(f'\nNa = {Na:g} cm^-3: grid + root finding {ta:.2f} s, bracketed Newton {tb:.2f} s, iterations per T {b.newton_iterations.astype(int).tolist()}')
    report_check('max |EF(bracketed) - EF(grid + root finding)| (eV)', np.max(np.abs(a.EFn - b.EFn)), 1e-9)
    report_check('max |charge balance error|/(n + p + Na)', np.max(np.abs(b.charge_bal_err) / (b.n + b.p + c.Na)), 1e-8)
    c.EF_solver_flag = 'grid_fzero'
    fa = FQ(b, c, defects)
    c.EF_solver_flag = 'bracketed_newton'
    fb = FQ(b, c, defects)
    report_check('full quench max |dEF| (eV)', np.max(np.abs(fa.EFn - fb.EFn)), 1e-9)

c = conditions.copy()
c.site_blocking_flag = 'On_Infinite'
c.fixed_defects[19] = 1
c.num_fixed_defects = 1
c.fixed_defects_concentrations = np.zeros(defects.num_defects)
c.fixed_defects_concentrations[19] = 1e17
c.EF_solver_flag = 'grid_fzero'
a = EQ(c, defects)
c.EF_solver_flag = 'bracketed_newton'
b = EQ(c, defects)
print(f'\nfixed {defects.defect_names[19]} = 1e17 cm^-3 with site blocking: iterations per T {b.newton_iterations.astype(int).tolist()}')
report_check('max |dEF| (eV)', np.max(np.abs(a.EFn - b.EFn)), 1e-9)
