# Porting status

The port follows the MATLAB KROGER repository (mikescarpulla/KROGER), in
four stages; each stage is tested against the MATLAB code before the next.

| Stage | Contents | Status |
|---|---|---|
| 1 | Databases, KROGER.EQ/FQ, carriers, loops, outputs, Ga2O3/CdTe/GaN set-ups, examples E01-E04, E13, E14 | done |
| 2 | Kinetics: KROGER.DK, KROGER.SQ, kinetic networks, reactions (rxns_*), precipitates, defect database builders (defects_db_*), examples E05-E10, E15-E18 | to do |
| 3 | KROGER.D3RP1D and D3RP/*, diffusion tensors, examples E11, E12, E19-E21 | to do |
| 4 | GUIs (KROGER_gui*, KROGER_loop_viewer, KROGER_gui_D3RP) | to do |

## Stage 1 notes

* Results agree with the MATLAB functions run in Octave to round-off
  (Ga2O3 and CdTe default problems, Newton composition solves, Fermi-Dirac
  integrals, carriers): see `tests/reference` and `tools/make_reference.py`.
* Not ported: the long single-file scripts `Ga2O3/Ga2O3_script.m`,
  `Ga2O3/Ga2O3_defect_equilib_script_with_frozen.m`,
  `CdTe/CdTe_Intuon_equilib_quench_script.m` and
  `core/KROGER_loop_pressure_master_script.m` (older all-in-one copies of the
  modular workflow, which is ported), and the GaN analysis scripts that use
  another database (`GaN/Milos_revised_KROGER_Master_Script.m`,
  `chargestate_analysis_v2.m`, `plot_mu_vs_T_GaN.m`, `test_mu_vs_T_GaN.m`,
  `NH3_G_vs_x.m`, `Plot_AlN_FormationEnergies.m`).
* MATLAB code paths that do not run in MATLAB either raise
  NotImplementedError: CdTe mu cases 'Cd_vapor_over_Cd_at_T_Cd' and
  'Te2_vapor_over_Te_at_T_Te', GaN 'Ga_equilibrium_vapor_pressure_over_Ga_at_T'.
* The MATLAB GaN set-up writes the old field name `cs_prefactor`, which
  KROGER.EQ no longer reads; pyKROGER renames old field names on loading and
  sets `cs_tot_prefactor`.
