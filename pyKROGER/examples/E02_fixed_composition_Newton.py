"""E02: fixed element totals and fixed host composition, solved by Newton on x = [EF; s].

A reference equilibrium at known mu (Sn, Fe dopants in beta-Ga2O3) gives the
targets; starting far away (mu = -30 eV) the solver recovers EF and mu.
  case 1: fixed Sn and Fe totals
  case 2: fixed host composition [O] - 1.5[Ga] at every T, starting 0.7 eV off
  case 3: host composition + Sn + Fe together (one temperature)
(MATLAB: examples/E02_fixed_composition_Newton.m; needs the G functions.)
"""

import numpy as np

import _setup  # noqa: F401
from pykroger import EQ
from pykroger.loops import report_check
from pykroger.materials import ga2o3

conditions, defects = ga2o3.default_conditions()
el = list(defects.element_names)
iGa, iO, iFe, iSn = el.index('Ga'), el.index('O'), el.index('Fe'), el.index('Sn')
conditions.muT_equilibrium[:, iSn] = -5.7
conditions.muT_equilibrium[:, iFe] = -5.9
ref = EQ(conditions, defects)
tot = ref.cs @ np.asarray(defects.cs_dm)
a_host = np.zeros(defects.num_elements)
a_host[iGa] = -1.5
a_host[iO] = 1
delta = tot @ a_host
print(f'reference at {conditions.T_equilibrium[0]:g} K: [Sn] = {tot[0, iSn]:.3e}, [Fe] = {tot[0, iFe]:.3e} cm^-3')

c1 = conditions.copy()
c1.muT_equilibrium[:, [iFe, iSn]] = -30
c1.fixed_conc_flag[[iFe, iSn]] = 1
c1.num_fixed_elements = 2
c1.indices_of_fixed_elements = [iFe, iSn]
c1.fixed_conc_values = np.zeros(defects.num_elements)
c1.fixed_conc_values[iFe] = tot[0, iFe]
c1.fixed_conc_values[iSn] = tot[0, iSn]
c1.search_method_flag = 'Newton'
s1 = EQ(c1, defects)
tot1 = s1.cs @ np.asarray(defects.cs_dm)
print(f'\ncase 1 (fixed Sn, Fe): Newton iterations per T {s1.newton_iterations.astype(int).tolist()}')
report_check('|dEF| at T(1) (eV)', abs(s1.EFn[0] - ref.EFn[0]), 1e-10)
report_check('|d mu_Sn|, |d mu_Fe| at T(1) (eV)', np.max(np.abs(s1.mu[0, [iSn, iFe]] - ref.mu[0, [iSn, iFe]])), 1e-10)
report_check('max rel. error of the Sn and Fe totals at all T', np.max(np.abs(tot1[:, [iSn, iFe]] / tot[0, [iSn, iFe]] - 1)), 1e-8)

c2 = c1.copy()
c2.fixed_composition_flag = 'On'
c2.fixed_composition_A = a_host
c2.fixed_composition_b = delta
c2.fixed_composition_host_coeffs = np.zeros(defects.num_elements)
c2.fixed_composition_host_coeffs[iGa] = 2
c2.fixed_composition_host_coeffs[iO] = 3
c2.fixed_conc_flag[:] = 0
c2.num_fixed_elements = 0
c2.indices_of_fixed_elements = []
c2.muT_equilibrium[:, [iFe, iSn]] = ref.mu[:, [iFe, iSn]]
c2.muT_equilibrium[:, [iGa, iO]] = ref.mu[:, [iGa, iO]] + 0.7 * np.array([-1.5, 1])
s2 = EQ(c2, defects)
print(f'\ncase 2 (host composition): Newton iterations per T {s2.newton_iterations.astype(int).tolist()}')
report_check('max |dEF| over T (eV)', np.max(np.abs(s2.EFn - ref.EFn)), 1e-9)
report_check('max |d mu_Ga|, |d mu_O| over T (eV)', np.max(np.abs(s2.mu[:, [iGa, iO]] - ref.mu[:, [iGa, iO]])), 1e-9)

c3 = c2.copy()
c3.fixed_conc_flag[[iFe, iSn]] = 1
c3.num_fixed_elements = 2
c3.indices_of_fixed_elements = [iFe, iSn]
c3.muT_equilibrium[:, [iFe, iSn]] = -30
for field in ('T_equilibrium', 'kBT_equilibrium', 'EgT_equilibrium', 'EcT_equilibrium', 'EvT_equilibrium',
              'NcT_equilibrium', 'NvT_equilibrium'):
    c3[field] = conditions[field][:1]
c3.num_T_equilibrium = 1
c3.muT_equilibrium = c3.muT_equilibrium[:1, :]
c3.fixed_composition_b = delta[0]
s3 = EQ(c3, defects)
print(f'\ncase 3 (host + Sn + Fe at {c3.T_equilibrium[0]:g} K): {int(s3.newton_iterations[0])} Newton iterations')
report_check('|dEF| (eV)', abs(s3.EFn[0] - ref.EFn[0]), 1e-9)
report_check('max |d mu| of Ga, O, Fe, Sn (eV)', np.max(np.abs(s3.mu[0, [iGa, iO, iFe, iSn]] - ref.mu[0, [iGa, iO, iFe, iSn]])), 1e-9)
