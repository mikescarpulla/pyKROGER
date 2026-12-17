"""E21: per-chargestate formation vibrational entropy vs temperature
(defects.cs_formation_vibrational_entropy, vibrational.defect_vibrational_TdS):
a chargestate with a table [T (K), dS_vib (kB)] uses it, interpolated
linearly in T and held at the end values, in place of the per-atom estimate.
Checks on the beta-Ga2O3 KROGER.D3RP1D database:
  (1) interpolation and holding of a two-point table
  (2) tables equal to the per-atom estimate (10 K grid) reproduce it, in the
      formation energies and in the equilibrium of kinetic_equilibrium and
      of KROGER.EQ
  (3) adding 2 kB to the V_Ga2^-3 table lowers its formation energy by
      exactly 2*kBT
  (4) KROGER.EQ and kinetic_equilibrium both read the tables
  (5) vib_ent_flag = 'Off' turns the tables off too; a table whose
      temperatures do not increase is refused
Fixed chemical potentials (T_dep_matrix_mu_flag = 'Off'): no G functions needed.
(MATLAB: examples/E21_vibrational_entropy_tables.m)
"""

import numpy as np

import _setup  # noqa: F401
from pykroger import EQ, load_defects
from pykroger.d3rp import ga2o3
from pykroger.defects_db import defects_db_set_vibrational_entropy
from pykroger.kinetics import kinetic_equilibrium, kinetic_network
from pykroger.loops import report_check
from pykroger.vibrational import defect_vibrational_TdS

conditions, defects, rxns = ga2o3.setup()
conditions.T_dep_matrix_mu_flag = 'Off'
T = 1500
kT = conditions.kB * T
element_names = list(defects.element_names)
iGa = element_names.index('Ga')
iO = element_names.index('O')
iSn = element_names.index('Sn')
Sn_total = 1e18
mu_Ga, mu_O, _ = ga2o3.chem_potentials(T, conditions.ambient_left, conditions)
mu = np.full(int(defects.num_elements), -np.inf)
mu[iGa] = mu_Ga
mu[iO] = mu_O
mu[iSn] = np.nan

# (1) interpolation and holding
print('(1) a two-point table [1000 K 1 kB; 2000 K 3 kB] for V_Ga2^-3')
k_test = defects.cs_names.index('V_{Ga2}^{-3}')
defects_two_point = defects_db_set_vibrational_entropy(defects.copy(), 'V_{Ga2}^{-3}', np.array([[1000, 1], [2000, 3]]))
worst = 0.0
for T_check in (500, 1250, 1500, 2500):
    S_expected = min(max(1 + 2 * (T_check - 1000) / 1000, 1), 3)
    TdS_check = defect_vibrational_TdS(defects_two_point, conditions, conditions.kB * T_check, T_check)
    worst = max(worst, abs(TdS_check[k_test] - conditions.kB * T_check * S_expected))
report_check('max |T*dS - kBT*S_expected| at 500, 1250, 1500, 2500 K (eV)', worst, 1e-14)

# (2) tables equal to the per-atom estimate
print(f'\n(2) every chargestate with a table equal to the per-atom estimate (10 K grid) at {T:.0f} K')
T_grid = np.arange(200, 2501, 10, dtype=float)
S_grid = np.array([defect_vibrational_TdS(defects, conditions, conditions.kB * Tg, Tg) / (conditions.kB * Tg) for Tg in T_grid])
tables = [np.column_stack([T_grid, S_grid[:, k]]) for k in range(defects.num_cs)]
defects_tabulated = defects_db_set_vibrational_entropy(defects.copy(), list(defects.cs_names), tables)
T_between = 1503
TdS_between = defect_vibrational_TdS(defects, conditions, conditions.kB * T_between, T_between)
TdS_between_tabulated = defect_vibrational_TdS(defects_tabulated, conditions, conditions.kB * T_between, T_between)
report_check('max |T*dS(table) - T*dS(estimate)| between grid points, 1503 K (eV)', np.max(np.abs(TdS_between_tabulated - TdS_between)), 1e-4)
model = kinetic_network(defects, conditions, T, rxns)
model_tabulated = kinetic_network(defects_tabulated, conditions, T, rxns)
equilibrium = kinetic_equilibrium(model, conditions, T, mu, [iSn], [Sn_total])
equilibrium_tabulated = kinetic_equilibrium(model_tabulated, conditions, T, mu, [iSn], [Sn_total])
big = equilibrium.c > 1e8
report_check('kinetic_equilibrium: max |ln(c_table/c_estimate)| (c > 1e8)',
             np.max(np.abs(np.log(equilibrium_tabulated.c[big] / equilibrium.c[big]))), 1e-9)

# KROGER.EQ on the database file as stored (as in E11), same tables
kroger_defects = load_defects(conditions.defect_db_fname)
kroger_defects_tabulated = defects_db_set_vibrational_entropy(kroger_defects.copy(), list(kroger_defects.cs_names), tables)
kroger_conditions = conditions.copy()
kroger_conditions.T_equilibrium = [T]
kroger_conditions.num_T_equilibrium = 1
kroger_conditions.kBT_equilibrium = [kT]
kroger_conditions.EgT_equilibrium = [model.bands.Eg]
kroger_conditions.EcT_equilibrium = [model.bands.Ec]
kroger_conditions.EvT_equilibrium = [model.bands.Ev]
kroger_conditions.NcT_equilibrium = [model.bands.Nc]
kroger_conditions.NvT_equilibrium = [model.bands.Nv]
kroger_conditions.num_elements = defects.num_elements
muT = -30 * np.ones(int(defects.num_elements))
muT[iGa] = mu_Ga
muT[iO] = mu_O
kroger_conditions.muT_equilibrium = muT[None, :]
kroger_conditions.Nd = 0
kroger_conditions.Na = 0
kroger_conditions.fixed_defects = np.zeros(int(defects.num_defects))
kroger_conditions.num_fixed_defects = 0
kroger_conditions.T_dep_fixed_defect_flag = 'Off'
kroger_conditions.fixed_defects_concentrations = 0
kroger_conditions.fixed_conc_flag = np.zeros(int(defects.num_elements))
kroger_conditions.fixed_conc_flag[iSn] = 1
kroger_conditions.fixed_conc_values = np.zeros(int(defects.num_elements))
kroger_conditions.fixed_conc_values[iSn] = Sn_total
kroger_conditions.num_fixed_elements = 1
kroger_conditions.indices_of_fixed_elements = [iSn]
kroger_conditions.search_method_flag = 'Newton'
kroger_conditions.Ef_mu_guesses_supplied_flag = 'Off'
kroger_conditions.site_blocking_flag = 'Off'
kroger_conditions.host_element_names = ['Ga', 'O']
kroger_conditions.host_element_sites = [[0, 1], [2, 3, 4]]
kroger = EQ(kroger_conditions, kroger_defects)
kroger_tabulated = EQ(kroger_conditions, kroger_defects_tabulated)
big_cs = kroger.cs[0] > 1e8
report_check('KROGER.EQ: max |ln(c_table/c_estimate)| (c > 1e8)',
             np.max(np.abs(np.log(kroger_tabulated.cs[0][big_cs] / kroger.cs[0][big_cs]))), 1e-6)

# (3) 2 kB more for V_Ga2^-3
print('\n(3) V_Ga2^-3 table = per-atom estimate + 2 kB')
tables_shifted = [table.copy() for table in tables]
tables_shifted[k_test][:, 1] += 2
defects_shifted = defects_db_set_vibrational_entropy(defects.copy(), list(defects.cs_names), tables_shifted)
model_shifted = kinetic_network(defects_shifted, conditions, T, rxns)
i_test = model.names.index('V_{Ga2}^{-3}')
i_level = model.names.index('V_{Ga2}^{-2}')
report_check('|g(shifted) - g(table) + 2*kBT| (eV)', abs(model_shifted.g[i_test] - model_tabulated.g[i_test] + 2 * kT), 1e-12)
level_shift = (model_shifted.g[i_test] - model_shifted.g[i_level]) - (model_tabulated.g[i_test] - model_tabulated.g[i_level])
print(f'    -2/-3 level of V_Ga2 moves by {-level_shift:.4f} eV (2*kBT = {2 * kT:.4f} eV)')
equilibrium_shifted = kinetic_equilibrium(model_shifted, conditions, T, mu, [iSn], [Sn_total])

# (4) both engines read the tables
print('\n(4) KROGER.EQ and kinetic_equilibrium with the shifted table')
kroger_shifted = EQ(kroger_conditions, defects_db_set_vibrational_entropy(kroger_defects.copy(), list(kroger_defects.cs_names), tables_shifted))
c_kinetic_cs = equilibrium_shifted.c[model_shifted.cs_map[:int(defects.num_cs)]]
c_kroger_cs = kroger_shifted.cs[0]
big_shifted = c_kroger_cs > 1e8
report_check('max |ln(c_KROGER.EQ/c_kinetic)| (c > 1e8)', np.max(np.abs(np.log(c_kroger_cs[big_shifted] / c_kinetic_cs[big_shifted]))), 1e-6)
print(f'    V_Ga2^-3: {equilibrium_tabulated.c[i_test]:.3e} -> {equilibrium_shifted.c[i_test]:.3e} cm^-3; Ec - EF '
      f'{model.bands.Ec - equilibrium_tabulated.EF:.4f} -> {model.bands.Ec - equilibrium_shifted.EF:.4f} eV')

# (5) 'Off' and a bad table
print("\n(5) vib_ent_flag = 'Off'; a bad table")
conditions_off = conditions.copy()
conditions_off.vib_ent_flag = 'Off'
report_check('max |T*dS| with tables and vib_ent_flag Off (eV)', np.max(np.abs(defect_vibrational_TdS(defects_shifted, conditions_off, kT, T))), 0)
refused = False
try:
    defects_db_set_vibrational_entropy(defects.copy(), 'V_{Ga2}^{-3}', np.array([[1000, 1], [900, 2]]))
except ValueError:
    refused = True
report_check('a table with decreasing T is refused (0 = refused)', float(not refused), 0)
