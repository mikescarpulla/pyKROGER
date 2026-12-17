"""Ga2O3 equilibrium and full-quench calculation, the Python counterpart of the
MATLAB workflow KROGER_Load_Ga2O3_Database_and_Calc_Settings ->
KROGER_Set_Ga2O3_Thermo_Conditions -> KROGER_Set_Ga2O3_Material_Conditions ->
KROGER_Set_Ga2O3_Defect_Conditions -> KROGER.EQ -> KROGER.FQ -> save -> plot.

Copy this file and edit the settings.  Needs the G functions (see README).
"""

import numpy as np

import _setup  # noqa: F401
from pykroger import EQ, FQ
from pykroger.constants import physical_constants
from pykroger.io import load_defects
from pykroger.materials import ga2o3
from pykroger.outputs import plot_outputs, save_equilibrium_outputs, save_fullquench_outputs, save_names

# ---- database and calculation settings (KROGER_Load_Ga2O3_Database_and_Calc_Settings) ----
conditions = physical_constants()
defects = load_defects('Ga2O3_Varley_all_defects_new_092724.json')
save_names(conditions, 'Ga2O3_run')            # output files in the current folder
conditions.plot_log10_min = 12
conditions.plot_log10_max = 20
conditions.save_min = 1e12
conditions.host_element_names = ['Ga', 'O']
conditions.host_element_sites = [[0, 1], [2, 3, 4]]
conditions.save_files_flag = 'Sig_Only'        # or 'All'
conditions.defect_group_flag = 'Off'
conditions.Boltz_or_FD_flag = 'FD'             # 'Boltz', 'FD' or 'Hybrid'
conditions.site_blocking_flag = 'Off'          # 'On_Infinite', 'On_Finite' or 'Off'
conditions.vib_ent_flag = 'Quantum'            # '3kB', 'Quantum' or 'Off'
conditions.T_dep_bands_flag = 'On'
conditions.sth_flag = 0
conditions.E_relax_sth1 = 0.0
conditions.E_relax_sth2 = 0.0
conditions.T_dep_matrix_mu_flag = 'On'
conditions.T_dep_fixed_defect_flag = 'Off'
conditions.Ef_mu_guesses_supplied_flag = 'Off'
conditions.fullquench_EF_search_step_divisor = 5
conditions.search_method_flag = 'Newton'

# ---- temperatures and chemical potentials (KROGER_Set_Ga2O3_Thermo_Conditions) ----
conditions.T_equilibrium = np.arange(2100, 499, -100)
conditions.num_T_equilibrium = conditions.T_equilibrium.size
conditions.kBT_equilibrium = conditions.kB * conditions.T_equilibrium
conditions.T_fullquench = 300
conditions.kBT_fullquench = conditions.kB * conditions.T_fullquench
conditions.P_tot = 1
conditions.P_units = 'atm'
conditions.num_elements = defects.num_elements
conditions.mu_conditions_flag = 'pO2-variable'
conditions.pO2 = 0.2
conditions.muT_equilibrium = -30 * np.ones((conditions.num_T_equilibrium, defects.num_elements))
mu_Ga, mu_O = ga2o3.chem_potentials_from_conditions(conditions)
conditions.muT_equilibrium[:, 0] = mu_Ga
conditions.muT_equilibrium[:, 1] = mu_O

# fixed element totals: Sn = 4.5e18 cm^-3
conditions.fixed_conc_flag = np.zeros(defects.num_elements)
conditions.fixed_conc_values = np.zeros(defects.num_elements)
conditions.fixed_elements_mu_ranges = np.zeros((defects.num_elements, 2))
iSn = list(defects.element_names).index('Sn')
conditions.fixed_conc_flag[iSn] = 1
conditions.fixed_conc_values[iSn] = 4.5e18
conditions.fixed_elements_mu_ranges[iSn, :] = [-6.5, -3]
conditions.indices_of_fixed_elements = [int(i) for i in np.flatnonzero(conditions.fixed_conc_flag)]
conditions.num_fixed_elements = len(conditions.indices_of_fixed_elements)

# ---- bands, sites (KROGER_Set_Ga2O3_Material_Conditions) ----
ga2o3.set_material_conditions(conditions, defects)

# ---- doping and fixed defects (KROGER_Set_Ga2O3_Defect_Conditions) ----
conditions.Nd = 0
conditions.Na = 0
conditions.fixed_defects = np.zeros(defects.num_defects)
conditions.fixed_defects_concentrations = np.zeros(defects.num_defects)
conditions.num_fixed_defects = 0

# ---- calculate, save, plot ----
equilib_dark_sol = EQ(conditions, defects)
fullquench_dark_sol = FQ(equilib_dark_sol, conditions, defects)
save_equilibrium_outputs(equilib_dark_sol, conditions, defects, fullquench_dark_sol)
save_fullquench_outputs(fullquench_dark_sol, equilib_dark_sol, conditions, defects)
plot_outputs(equilib_dark_sol, fullquench_dark_sol, conditions, defects, show=True)
