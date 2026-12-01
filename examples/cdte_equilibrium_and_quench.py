"""CdTe equilibrium and full-quench calculation, the Python counterpart of the
MATLAB workflow KROGER_CdTe_Master_Script: KROGER_Load_CdTe_Database_and_Calc_Settings ->
KROGER_Set_CdTe_Thermo_Conditions -> KROGER_Set_CdTe_Material_Conditions ->
KROGER_Set_CdTe_Defect_Conditions -> KROGER.EQ -> KROGER.FQ -> save -> plot.

CdTe in contact with Cd (mu_Cd = G_Cd(l,s)), As limited by Cd3As2, every
other impurity absent.  Copy this file and edit the settings.  Needs the G
functions Cd_ls, CdTe_ls and Cd3As2_ls (see README).
"""

import numpy as np

import _setup  # noqa: F401
from pykroger import EQ, FQ
from pykroger.constants import physical_constants
from pykroger.io import load_defects
from pykroger.materials import cdte
from pykroger.outputs import plot_outputs, save_equilibrium_outputs, save_fullquench_outputs, save_names
from pykroger.thermo import G

# ---- database and calculation settings (KROGER_Load_CdTe_Database_and_Calc_Settings) ----
conditions = physical_constants()
defects = load_defects('CdTe_defects_Intuon_10062025.json')
save_names(conditions, 'CdTe_run')             # output files in the current folder
conditions.plot_log10_min = 12
conditions.plot_log10_max = 20
conditions.save_min = 1e12
conditions.host_element_names = ['Cd', 'Te']
conditions.host_element_sites = [[0], [1]]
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
conditions.search_method_flag = 'Newton'       # the MATLAB script uses 'particleswarm_pattern_simplex'

# ---- temperatures and chemical potentials (KROGER_Set_CdTe_Thermo_Conditions) ----
conditions.T_equilibrium = np.arange(900, 299, -20)
conditions.num_T_equilibrium = conditions.T_equilibrium.size
conditions.kBT_equilibrium = conditions.kB * conditions.T_equilibrium
conditions.T_fullquench = 300
conditions.kBT_fullquench = conditions.kB * conditions.T_fullquench
conditions.P_tot = 1
conditions.P_units = 'atm'
conditions.num_elements = defects.num_elements
conditions.mu_CdTe = -1.39
conditions.mu_conditions_flag = 'CdTe_touching_Cd(l,s)'
conditions.muT_equilibrium = -30 * np.ones((conditions.num_T_equilibrium, defects.num_elements))
mu_Cd, mu_Te = cdte.chem_potentials_from_conditions(conditions)
names = list(defects.element_names)
conditions.muT_equilibrium[:, names.index('Cd')] = mu_Cd
conditions.muT_equilibrium[:, names.index('Te')] = mu_Te
# As limited by Cd3As2: 3 mu_Cd + 2 mu_As = G_Cd3As2
G_Cd3As2 = G('Cd3As2_ls', conditions.T_equilibrium, conditions.P_tot, 1, conditions.P_units)
conditions.muT_equilibrium[:, names.index('As')] = (G_Cd3As2 - 3 * mu_Cd) / 2

# no fixed element totals
conditions.fixed_conc_flag = np.zeros(defects.num_elements)
conditions.fixed_conc_values = np.zeros(defects.num_elements)
conditions.fixed_elements_mu_ranges = np.zeros((defects.num_elements, 2))
conditions.indices_of_fixed_elements = []
conditions.num_fixed_elements = 0

# ---- bands, sites (KROGER_Set_CdTe_Material_Conditions) ----
cdte.set_material_conditions(conditions, defects)

# ---- doping and fixed defects (KROGER_Set_CdTe_Defect_Conditions) ----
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
