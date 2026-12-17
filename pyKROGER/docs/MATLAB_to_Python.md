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
| `KROGER_Load_*`, `KROGER_Set_*_Thermo/Defect_Conditions`, `KROGER_EQ_FQ_master_script`, `KROGER_CdTe_Master_Script`, `KROGER_Run_Example_Master_Script`, `KROGER_loop_Nd_master_script`, `KROGER_Validate_and_Save_Conditions_and_Do_Calculations` (interactive scripts) | `examples/ga2o3_equilibrium_and_quench.py`, `examples/cdte_equilibrium_and_quench.py` (copy and edit); loops: `examples/E13`, `E14` |
| `examples/E01..E04, E13, E14` | `examples/E01..E04, E13, E14 *.py` and `tests/` |
| `kinetic_species`, `kinetic_network`, `kinetic_network_at_T`, `kinetic_mediated_reactions`, `kinetic_reaction_rates`, `kinetic_reaction_jacobian`, `kinetic_qe_concentrations`, `kinetic_bernoulli`, `kinetic_band_params` | `pykroger.kinetics.*` (same names) |
| `kinetic_equilibrium`, `kinetic_fullquench`, `ambient_mu_table`, `KROGER_kinetic_defects_left_out` | `pykroger.kinetics.kinetic_equilibrium`, `kinetic_fullquench`, `ambient_mu_table`, `kinetic_defects_left_out` |
| `diffusion_coefficients`, `diffusion_capture_coefficient`, `crystal_direction_vector` | `pykroger.kinetics.*` |
| `rxns_new`, `rxns_add`, `rxns_finalize`, `rxns_load`, `rxns_generate`, `rxns_energetics`, `rxns_print`, `rxns_find`, `rxns_code`, `rxns_reserved`, `rxns_default_sigma` | `pykroger.kinetics.*` (species codes: chargestate = 0-based index, carrier k = -(k+1), empty = `EMPTY_CODE`) |
| `precips_new`, `precips_setup`, `precips_at_T`, `precips_initial`, `precips_attach`, `precips_rates`, `precips_face_factors`, `precips_sink_strength`, `precips_size_grid`, `precips_size_distribution` | `pykroger.kinetics.*` (precipitate types are lists of Structs) |
| `KROGER.DK`, `KROGER.SQ`, `DK_generation_source`, `DK_light_rates` | `pykroger.kinetics.DK`, `SQ`, `DK_generation_source`, `DK_light_rates` (illumination needs a Python dbt package) |
| `defects_db_load`, `defects_db_new`, `defects_db_add_defect`, `defects_db_finalize`, `defects_db_insert_intermediates`, `defects_db_set_vibrational_entropy`, `defects_db_check_vibrational_entropy` | `pykroger.defects_db.*` |
| `workflow_helpers/manipulate_mat_data_file_script.m`, `modify_defects_db_script.m` | `pykroger.defects_db.defects_db_select` |
| `workflow_helpers/convert_defects_db_to_current_names.m` | done by `pykroger.load_defects` |
| `workflow_helpers/chargestate_analysis.m` | `pykroger.chargestates.chargestate_analysis` |
| `CdTe_kinetic_setup`, `CdTe_dbt_params` | `pykroger.materials.cdte.kinetic_setup`, `dbt_params` |
| `D3RP_Ga2O3_setup`, `D3RP_Ga2O3_Set_*`, `D3RP_Ga2O3_ambient_mu`, `D3RP_Ga2O3_chem_potentials`, `D3RP_constant_ambient_mu`, `D3RP_Set_Solver_Defaults` | `pykroger.d3rp.ga2o3.setup`, `set_material_conditions`, ..., `ambient_mu`, `chem_potentials`; `pykroger.d3rp.common.constant_ambient_mu`, `set_solver_defaults` |
| function names in conditions (`ambient_mu_function = 'D3RP_Ga2O3_ambient_mu'`) | a function or a registered name (`pykroger.functions`) |
| `G_<substance>.m` (MATLAB) | `tools/convert_matlab_G_functions.py` makes the Python versions (into the git-ignored G_thermo_local) |
| `examples/E05..E10, E15..E18`, `KROGER_SQ_Ga2O3_script`, `KROGER_SQ_CdTe_Te_precipitates_script` | `examples/E05..E18 *.py`, `sq_ga2o3.py`, `sq_cdte_te_precipitates.py`, `tests/test_kinetics.py` |
| `KROGER.D3RP1D(conditions, defects, rxns, precips)` | `pykroger.D3RP1D` / `pykroger.d3rp.D3RP1D` (result: `prof` is a list of Structs, indices 0-based) |
| `D3RP_mesh`, `D3RP_surface_bc`, `D3RP_initial_bulk`, `D3RP_initial_profile`, `D3RP_assemble`, `D3RP_transient`, `D3RP_postprocess`, `D3RP_report_diffusion` | `pykroger.d3rp.d3rp_mesh`, `surface_bc`, `initial_bulk`, `initial_profile`, `assemble`, `transient`, `postprocess`, `report_diffusion` |
| `D3RP_qfl_steady_state`, `D3RP_Ga2O3_Set_QFL_Conditions` | `pykroger.d3rp.qfl.qfl_steady_state`, `pykroger.d3rp.ga2o3.set_qfl_conditions` (`rate_rxns_index` 0-based) |
| `D3RP_plot_results(D3RP_sol, defects, conditions, 'times', ...)` | `pykroger.d3rp.plots.plot_results(result, defects, conditions, times=...)` (matplotlib) |
| `D3RP_Ga2O3_Build_Database`, `D3RP_Ga2O3_Build_Reactions` (scripts) | `pykroger.d3rp.ga2o3.build_database()`, `build_reactions(defects, edit=...)` (save with `pykroger.save_json`) |
| `D3RP_Ga2O3_Master_Script`, `D3RP_Ga2O3_QFL_Master_Script`, `D3RP_CdTe_Te_precipitates_example` | `examples/d3rp_ga2o3_anneal.py`, `d3rp_ga2o3_qfl.py`, `d3rp_cdte_te_precipitates.py` |
| `problems/Ga2O3_thick_wafer_kinetics.m` | `problems/ga2o3_thick_wafer_kinetics.py` |
| `examples/E11, E12, E19..E21` | `examples/E11, E12, E19..E21 *.py`, `tests/test_d3rp.py` |
| `KROGER_gui` (main window) | `python -m pykroger.gui`, the command `pykroger-gui`, or `pykroger.gui.main()` (tkinter + matplotlib) |
| `KROGER_gui_equilibrium`, `KROGER_gui_sweep`, `KROGER_gui_settings_panel` | `pykroger.gui.equilibrium_window.EquilibriumWindow`, `SweepWindow`, `pykroger.gui.settings_panel.SettingsPanel` |
| `KROGER_loop_viewer`, `KROGER_plot_extracted` | `pykroger.gui.loop_viewer.LoopViewer`, `pykroger.gui.plot_extracted` (draws on any matplotlib figure, no window needed) |
| `KROGER_gui_DK`, `KROGER_gui_D3RP`, `KROGER_gui_open_results` | `pykroger.gui.kinetics_window.KineticsWindow`, `pykroger.gui.d3rp_window.D3RPWindow`, `pykroger.gui.open_results(path)` |
| `KROGER_gui_values` (fields with MATLAB expressions) | `pykroger.gui.gui_values` (reads 2100:-100:500, logspace(-8, 0, 5), [1e16 1e17], ...; no eval) |
| `KROGER_materials` | `pykroger.gui.materials.kroger_materials` |
| the data sets the windows plot (`local_curves`, `local_profiles`, `local_histogram`, ...) | `pykroger.gui.data` (usable from scripts) |
| MATLAB base workspace ("To workspace", "From workspace", `assignin`) | the dict `pykroger.gui.workspace` |
| results and problem `.mat` files of the windows | pyKROGER JSON files (`pykroger.load_json`) |
| `examples/run_all_examples.m` | `examples/run_all_examples.py` |
| `matlab_variable_depth_nested_for_loop` | `itertools.product` inside `pykroger.loops.loop_calculation` |
| `workflow_helpers/Chargestate_Analysis_Test.m` | `tests/test_cdte_gan.py::test_chargestate_analysis` |
| `G_file_template_dont_edit_me.m` | the template that `tools/convert_matlab_G_functions.py` reads |

## KROGER.D3RP1D-TD and the mobile-ion additions (December 2026, in both versions)

| MATLAB | Python |
|---|---|
| `KROGER.D3RP1D_TD(conditions, defects, rxns, start, precips)` ("KROGER.D3RP1D-TD") | `pykroger.D3RP1D_TD(conditions, defects, rxns, start=None, precips=None)` ("pyKROGER.D3RP1D-TD"), `pykroger.d3rp.time_dependent` |
| `D3RP_build_model`, `D3RP_finish_result`, `D3RP_mesh_from_nodes` | `pykroger.d3rp.run.build_model`, `finish_result`, `pykroger.d3rp.geometry.mesh_from_nodes` |
| `D3RP_site_exclusion_setup/_excess/_coupling/_surface` (`conditions.site_exclusion_site_types`, 1-based site types) | `pykroger.d3rp.site_exclusion` (0-based site types) |
| `conditions.EFs_ref = {'Ev', 'bulk'}`, `D3RP_surface_EF_reference` | `conditions.EFs_ref = ['Ev', 'bulk']`, `pykroger.d3rp.geometry.surface_EF_reference` |
| `conditions.EFs_ref = 'equilibrium'`, `D3RP_surface_concentrations` | `conditions.EFs_ref = 'equilibrium'`, `pykroger.d3rp.geometry.surface_concentrations` |
| `conditions.carrier_surface_velocity_left_cm_s`, `D3RP_surface_carrier_velocity`, `D3RP_thermionic_emission_velocity(conditions, k)` | the same fields, `surface_carrier_velocity`, `pykroger.d3rp.thermionic_emission_velocity(conditions, k)` (0-based carrier) |
| `conditions.frozen_species_names` (cell array) | `conditions.frozen_species_names` (list) |
| `D3RP_bias_settings`, `D3RP_bias_voltage`, `D3RP_sine_bias`, `D3RP_table_value` | `pykroger.d3rp.time_dependent.BiasProtocol`, `pykroger.d3rp.protocols.PiecewiseProtocol` |
| `D3RP_bias_table_cyclic_sweep`, `D3RP_bias_table_steps`, `D3RP_bias_table_staircase` | `pykroger.d3rp.bias_table_cyclic_sweep`, `bias_table_steps`, `bias_table_staircase` |
| `D3RP_light_settings`, `D3RP_light_factor`, `D3RP_light_cell_generation`, `D3RP_has_light` | `pykroger.d3rp.light.LightSource`, `has_light` |
| `D3RP_lockin`, `D3RP_small_signal_impedance`, `D3RP_capacitance_voltage` (quiet with evalc) | `pykroger.d3rp.lockin`, `small_signal_impedance`, `capacitance_voltage` |
| `D3RP_sol.currents` (columns of per-step arrays), `prof(k).J_species`, `J_displacement`, `J_total`, `flux` | `result.currents`, `prof[k].J_species`, `J_displacement`, `J_total`, `flux` |
| `D3RP_hypothetical_AB_parameters/_database/_setup/_right_donor_contact/_equilibrium_charge` | `pykroger.d3rp.hypothetical_ab` (the Poisson-Boltzmann charge is written out in E22) |
| `conditions.layers` (struct array), `D3RP_layers`, `D3RP_layer_nodes` | `conditions.layers` (list of dicts or Structs), `pykroger.d3rp.layers.layers`, `layer_nodes` |
| `D3RP_problem_from_conditions`, `D3RP_problem_save`, `D3RP_problem_load`, `D3RP_problem_conditions`, `D3RP_problem_stage_conditions`, `D3RP_problem_run` | `pykroger.d3rp.problem.problem_from_conditions`, `save_problem`, `load_problem`, `problem_conditions`, `stage_conditions`, `run_problem` (the same files; index fields 1-based in the file) |
| `kroger_json_write`, `kroger_json_read`, `defects_db_save`, `rxns_save`, `defects_db_from_xlsx`, `defects_db_from_sheets` | `pykroger.io.write_kroger_json`, `read_kroger_json`, `save_defects`, `save_rxns`, `defects_from_xlsx`, `defects_from_sheets` (the same files) |
| `examples/E22..E25*.m` | `examples/E22..E25*.py`, `tests/test_d3rp_mobile_ions.py` (same step counts and results to round-off) |
