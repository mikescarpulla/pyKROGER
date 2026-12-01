"""E03: nested-bisection fallback of the composition solver, and the feasibility check.

(1) Newton limited to 2 iterations falls back to nested bisection, which
always converges when a solution exists.  (2) A linear program checks that
the targets lie inside the cone of compositions the defects can make:
impossible targets stop with an error.  (MATLAB: examples/E03_...m; needs
the G functions.)
"""

import numpy as np

import _setup  # noqa: F401
from pykroger import EQ
from pykroger.loops import report_check
from pykroger.materials import ga2o3

conditions, defects = ga2o3.default_conditions()
el = list(defects.element_names)
iFe, iSn = el.index('Fe'), el.index('Sn')
conditions.muT_equilibrium[:, iSn] = -5.7
conditions.muT_equilibrium[:, iFe] = -5.9
ref = EQ(conditions, defects)
tot = ref.cs @ np.asarray(defects.cs_dm)

c1 = conditions.copy()
c1.muT_equilibrium[:, [iFe, iSn]] = -30
c1.fixed_conc_flag[[iFe, iSn]] = 1
c1.num_fixed_elements = 2
c1.indices_of_fixed_elements = [iFe, iSn]
c1.fixed_conc_values = np.zeros(defects.num_elements)
c1.fixed_conc_values[iFe] = tot[0, iFe]
c1.fixed_conc_values[iSn] = tot[0, iSn]
c1.search_method_flag = 'Newton'
c1.newton_maxit = 2
s1 = EQ(c1, defects)
print(f'(1) Newton limited to 2 iterations: fallbacks per T {s1.newton_fallbacks.astype(int).tolist()}')
report_check('fallback used at every T (1 = no)', float(not np.all(s1.newton_fallbacks)), 0)
report_check('|dEF| at T(1) (eV)', abs(s1.EFn[0] - ref.EFn[0]), 1e-9)
report_check('|d mu_Sn|, |d mu_Fe| at T(1) (eV)', np.max(np.abs(s1.mu[0, [iSn, iFe]] - ref.mu[0, [iSn, iFe]])), 1e-9)

c2 = c1.copy()
c2.newton_maxit = 100
c2.fixed_conc_values[iFe] = -1e15
try:
    EQ(c2, defects)
    detected = False
except ValueError as error:
    detected = True
    print(f'\n(2a) [Fe] = -1e15: {error}')
report_check('negative Fe total detected (1 = no)', float(not detected), 0)

c3 = conditions.copy()
c3.muT_equilibrium[:, [iFe, iSn]] = -30
c3.fixed_conc_flag[iFe] = 1
c3.num_fixed_elements = 1
c3.indices_of_fixed_elements = [iFe]
c3.fixed_conc_values = np.zeros(defects.num_elements)
c3.fixed_conc_values[iFe] = 1e16
c3.search_method_flag = 'Newton'
c3.fixed_composition_flag = 'On'
A = np.zeros(defects.num_elements)
A[iFe] = 1
A[iSn] = -2
c3.fixed_composition_A = A
c3.fixed_composition_b = 2e16
try:
    EQ(c3, defects)
    detected = False
except ValueError as error:
    detected = True
    print(f'\n(2b) [Fe] = 1e16 and [Fe] - 2[Sn] = 2e16: {error}')
report_check('joint infeasibility detected (1 = no)', float(not detected), 0)
c3.fixed_composition_b = 0
s3 = EQ(c3, defects)
tot3 = s3.cs @ np.asarray(defects.cs_dm)
print(f'\n(2c) feasible: [Fe] {tot3[0, iFe]:.4e}, [Sn] {tot3[0, iSn]:.4e} cm^-3 (target 5e15)')
report_check('max rel. error of [Sn] over T', np.max(np.abs(tot3[:, iSn] / 5e15 - 1)), 1e-8)
