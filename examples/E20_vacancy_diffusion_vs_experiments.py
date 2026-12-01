"""E20: Ga-vacancy and V_Ga-Sn_Ga diffusion in Sn-doped beta-Ga2O3 against the
experiments the defect database is calibrated to (experiments are weighted
above computed diffusivities):
  (a) V_Ga-Sn_Ga pairs normal to (001): Frodason et al., APL Mater. 11,
      041121 (2023), SIMS on a (001) substrate, D = 0.2*exp(-3.0 eV/kBT)
  (b) the vacancy diffusivity along [010] that Rock et al., APL Mater. 12,
      081101 (2024) measured with (Al,Ga)2O3/Ga2O3 superlattices on Sn-doped
      (010) wafers in 1 atm O2: 4e-13, 4e-13, 1.3e-12 cm^2/s at 1000, 1050,
      1100 C.  The vacancies exchange quickly between the free and the
      Sn-paired states, so the measured D is the KROGER-weighted mean
      D_eff = sum(D_depth*c)/sum(c) over the V_Ga-containing species, at
      Sn = 4e18 cm^-3 in equilibrium with 1 atm O2
  (c) the b-axis prefactor of the free V_Ga tensor in the database is the
      weighted fit of (b): Rock's values with a factor-2 uncertainty, Lee,
      Varley, Scarpulla and Ertekin's computed b/c prefactor ratio (2.84) as
      a prior with a factor-100 uncertainty, Lee's b - c activation energy
      (0.99 eV) kept
  (d) free V_Ga normal to (001) stay at least 1000 times faster than the
      vacancies Rock measured
Needs the G thermochemistry functions of Ga2O3, Ga and O2.
(MATLAB: examples/E20_vacancy_diffusion_vs_experiments.m)
"""

import numpy as np
from scipy.optimize import minimize_scalar

import _setup  # noqa: F401
from pykroger.d3rp import ga2o3
from pykroger.kinetics import kinetic_equilibrium, kinetic_network
from pykroger.loops import report_check

conditions, defects, rxns = ga2o3.setup()
element_names = list(defects.element_names)
iGa = element_names.index('Ga')
iO = element_names.index('O')
iSn = element_names.index('Sn')
Sn_total = 4e18
T_list = np.array([1273.15, 1323.15, 1373.15])
D_Rock = np.array([4e-13, 4e-13, 1.3e-12])
prefactor_b_Lee = 2.84
uncertainty_experiment = np.log(2)
uncertainty_Lee = np.log(100)

# KROGER equilibrium at Rock's conditions: free and paired V_Ga, D along [010]
conditions_010 = conditions.copy()
conditions_010.depth_direction = '[010]'
conditions_001 = conditions.copy()
conditions_001.depth_direction = '(001)'
n_T = T_list.size
fraction_free = np.zeros(n_T)
D_paired_010 = np.zeros(n_T)
D_free_010 = np.zeros(n_T)
D_pair_001 = np.zeros(n_T)
D_free_001 = np.zeros(n_T)
print(f'Sn {Sn_total:.1e} cm^-3, 1 atm O2: V_Ga-containing species in KROGER equilibrium')
for k, T in enumerate(T_list):
    model = kinetic_network(defects, conditions_010, T, rxns)
    model_001 = kinetic_network(defects, conditions_001, T, rxns)
    mu_Ga, mu_O, _ = ga2o3.chem_potentials(T, conditions.ambient_left, conditions)
    mu = np.full(int(defects.num_elements), -np.inf)
    mu[iGa] = mu_Ga
    mu[iO] = mu_O
    mu[iSn] = np.nan
    equilibrium = kinetic_equilibrium(model, conditions_010, T, mu, [iSn], [Sn_total])
    c = equilibrium.c
    has_vacancy = np.zeros(model.Ns, dtype=bool)
    is_free = np.zeros(model.Ns, dtype=bool)
    for name, members in zip(model.fam_names, model.fam_members):
        if 'V_{Ga' in name:
            has_vacancy[members] = True
            is_free[members] = '-' not in name
    c_vacancy = np.sum(c[has_vacancy])
    fraction_free[k] = np.sum(c[is_free]) / c_vacancy
    # D-weighted contribution of everything but the free V_Ga, along [010]
    is_bound = has_vacancy & ~is_free
    D_paired_010[k] = np.sum(model.D_depth[is_bound] * c[is_bound]) / c_vacancy
    D_free_010[k] = np.sum(model.D_depth[is_free] * c[is_free]) / np.sum(c[is_free])
    k_pair = model.names.index('V_{Ga2}-Sn_{Ga}^{-2}')
    D_pair_001[k] = model_001.D_depth[k_pair]
    D_free_001[k] = np.sum(model_001.D_depth[is_free] * c[is_free]) / np.sum(c[is_free])
    print(f'  {T:.0f} K: V_Ga total {c_vacancy:.2e}, free fraction {fraction_free[k]:.3f}; D along [010]: '
          f'free {D_free_010[k]:.2e}, pair {model.D_depth[k_pair]:.2e} cm^2/s')
D_effective_010 = fraction_free * D_free_010 + D_paired_010

# (a) pairs normal to (001)
kT = conditions.kB * T_list
D_Frodason = 0.2 * np.exp(-3.0 / kT)
print(f'\n(a) V_Ga-Sn_Ga normal to (001): database / Frodason fit = {np.array2string(D_pair_001 / D_Frodason, precision=4)}')
report_check('max |ln(D_pair(001)/D_Frodason)|', np.max(np.abs(np.log(D_pair_001 / D_Frodason))), 1e-12)

# (b) vacancy diffusivity along [010]
print(f'\n(b) effective vacancy D along [010] (cm^2/s): model {np.array2string(D_effective_010, precision=3)}, '
      f'Rock {np.array2string(D_Rock, precision=3)}')
print(f'    ratio model/Rock {np.array2string(D_effective_010 / D_Rock, precision=3)}; '
      f'pairs alone {np.array2string(D_paired_010 / D_Rock, precision=3)}')
report_check('max |log10(D_eff/D_Rock)| (factor 2 = 0.30)', np.max(np.abs(np.log10(D_effective_010 / D_Rock))), np.log10(2))

# (c) the weighted fit of the b-axis prefactor of free V_Ga
k_free = defects.cs_names.index('V_{Ga2}^{-3}')
prefactor_b_database = defects.cs_D_axes_prefactor[k_free, 1]


def mismatch(x):
    # D_free along b is proportional to the b prefactor (the reference axis is c)
    model_D = fraction_free * D_free_010 * np.exp(x) / prefactor_b_database + D_paired_010
    return np.sum(np.log(model_D / D_Rock) ** 2) / uncertainty_experiment**2 + (x - np.log(prefactor_b_Lee)) ** 2 / uncertainty_Lee**2


x_fit = minimize_scalar(mismatch, bounds=(np.log(1e-6), np.log(10)), method='bounded', options={'xatol': 1e-8}).x
prefactor_b_fit = np.exp(x_fit)
print(f'\n(c) b-axis prefactor of free V_Ga (relative to c): fit {prefactor_b_fit:.4f}, database {prefactor_b_database:.4f}, '
      f'Lee {prefactor_b_Lee:.2f}')
print(f'    free V_Ga [010]/(001) at {T_list[0]:.0f} K: {D_free_010[0] / D_free_001[0]:.2e} '
      f'(Lee: {D_free_010[0] / D_free_001[0] * prefactor_b_Lee / prefactor_b_database:.2e})')
report_check('|prefactor_fit/prefactor_database - 1|', abs(prefactor_b_fit / prefactor_b_database - 1), 0.05)

# (d) free V_Ga normal to (001) against Rock's vacancies
print(f"\n(d) free V_Ga normal to (001) / Rock's [010] vacancy D: {np.array2string(D_free_001 / D_Rock, precision=3)}")
report_check('1e3*D_Rock/D_free(001), at most 1 (free V_Ga >= 1000 times faster)', 1e3 / np.min(D_free_001 / D_Rock), 1)
