# MATLAB (KROGER) to Python (pyKROGER)

| MATLAB | Python |
|---|---|
| `KROGER.EQ(conditions, defects)` | `pykroger.EQ(conditions, defects)` |
| `KROGER.FQ(equilib, conditions, defects)` | `pykroger.FQ(equilib, conditions, defects)` |
| `defect_fullquench_from_totals` | `pykroger.defect_fullquench_from_totals` |
| `KROGER_physical_constants` | `pykroger.physical_constants` |
| `calc_stoich` | `pykroger.calc_stoich` |
| `n_Fermi_Dirac`, `eta_Fermi_Dirac` | `pykroger.fermi_dirac.n_Fermi_Dirac`, `eta_Fermi_Dirac` (return tuples) |
| `carrier_list`, `carrier_concentrations`, `carrier_degeneracy`, `carrier_lnr_from_eta`, `carrier_potential`, `carrier_legacy_totals` | `pykroger.carriers.*` (`carrier_concentrations(..., derivative=True)` for the third output) |
| `vibrational_entropy_TdS`, `defect_vibrational_TdS` | `pykroger.vibrational.*` |
| `load('database.mat')` | `pykroger.load_defects('database.mat' or '.json')` |
| `G_<substance>(T, P, X, units)` | `pykroger.thermo.G('<substance>', T, P, X, units)` or `G_function(...)` |
| `KROGER_loop_calculation`, `_solve_point`, `_apply_values`, `_extract`, `_export` | `pykroger.loops.loop_calculation`, `loop_solve_point`, `loop_apply_values`, `loop_extract`, `loop_export` |
| `KROGER_results_file` | `pykroger.loops.results_file` |
| `group_defects`, `defect_groups_from_patterns`, grouping `.mat` files | `pykroger.loops.group_defects`, `defect_groups_from_patterns`, `load_grouping` |
| `KROGER_set_fixed_defect_concentration`, `KROGER_set_fixed_element_total` | `pykroger.loops.set_fixed_defect_concentration`, `set_fixed_element_total` |
| `KROGER_elements_in_defects`, `contains_element`, `report_check` | `pykroger.loops.elements_in_defects`, `contains_element`, `report_check` |
| `KROGER_Save_Full_Equilibrium_Outputs`, `KROGER_Save_Full_Quench_Outputs`, `KROGER_Plot_Outputs` | `pykroger.outputs.save_equilibrium_outputs`, `save_fullquench_outputs`, `plot_outputs` |
| `KROGER_Ga2O3_default_conditions`, `KROGER_Ga2O3_set_pO2`, `KROGER_Set_Ga2O3_Material_Conditions`, `Ga_O_Ga2O3_chem_potentials_from_conditions`, `impurity_mu_limit_imposed_by_pO2`, `Mu_Boundaries` | `pykroger.materials.ga2o3.default_conditions`, `set_pO2`, `set_material_conditions`, `chem_potentials_from_conditions`, `impurity_mu_limit_imposed_by_pO2`, `mu_boundaries` |
| `KROGER_CdTe_default_conditions`, `KROGER_CdTe_set_stoichiometry`, `KROGER_Set_CdTe_Material_Conditions`, `Cd_Te_CdTe_chem_potentials_from_conditions`, `Cd_CdTe_Te_Thermochem` | `pykroger.materials.cdte.default_conditions`, `set_stoichiometry`, `set_material_conditions`, `chem_potentials_from_conditions`, `vapor_pressures` |
| `KROGER_Set_GaN_Material_Conditions`, `Ga_N2_GaN_chem_potentials_from_conditions` | `pykroger.materials.gan.set_material_conditions`, `chem_potentials_from_conditions`, `default_conditions` |
| `KROGER_Load_*`, `KROGER_Set_*_Thermo/Defect_Conditions`, `KROGER_EQ_FQ_master_script` (interactive scripts) | `examples/ga2o3_equilibrium_and_quench.py` (copy and edit) |
| `examples/E01..E04, E13, E14` | `examples/E01..E04, E13, E14 *.py` and `tests/` |
