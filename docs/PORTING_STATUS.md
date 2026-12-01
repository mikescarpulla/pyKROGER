# Porting status

The port follows the MATLAB KROGER repository (mikescarpulla/KROGER), in
four stages; each stage is tested against the MATLAB code before the next.

| Stage | Contents | Status |
|---|---|---|
| 1 | Databases, KROGER.EQ/FQ, carriers, loops, outputs, Ga2O3/CdTe/GaN set-ups, examples E01-E04, E13, E14 | done |
| 2 | Kinetics: KROGER.DK, KROGER.SQ, kinetic networks, reactions (rxns_*), precipitates, defect database builders (defects_db_*), examples E05-E10, E15-E18 | done |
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

## Stage 2 notes

* Kinetic networks, rate constants, equilibria, precipitate rates and their
  Jacobians agree with Octave runs of the MATLAB code to round-off; the
  time integrations (SQ, DK) agree to 1e-7 or better, except the 1e5 s
  ripening of E08 (4e-4: the size functions (x+1)^(2/3) - x^(2/3) at 1e8
  atoms lose 8 digits to cancellation in both codes, and ripening amplifies
  the round-off).
* E06 (A): the family totals drift by 1.5e-10 in Python (6e-14 in MATLAB);
  both are within the Newton tolerance (1e-10 on turnover-scaled residuals);
  the Python test allows 1e-9.
* E17 (illumination) needs the dbt optics package, which is MATLAB only;
  `DK_light_rates` calls a Python package importable as `dbt` if one exists.
* Not ported: `CdTe/KROGER_SQ_Set_CdTe_Thermo_Conditions.m` (used only by the
  archived "SQ diffusion" script).
* Slow in Python: precipitate runs (E09 about 2 minutes); `pytest --runslow`
  runs E09.
