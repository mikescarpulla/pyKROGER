# Porting status

The port follows the MATLAB KROGER repository (mikescarpulla/KROGER), in
four stages; each stage is tested against the MATLAB code before the next.

| Stage | Contents | Status |
|---|---|---|
| 1 | Databases, KROGER.EQ/FQ, carriers, loops, outputs, Ga2O3/CdTe/GaN set-ups, examples E01-E04, E13, E14 | done |
| 2 | Kinetics: KROGER.DK, KROGER.SQ, kinetic networks, reactions (rxns_*), precipitates, defect database builders (defects_db_*), examples E05-E10, E15-E18 | done |
| 3 | KROGER.D3RP1D and D3RP/* (transport, Poisson, surfaces, growth, precipitates, quasi-Fermi-level engine, database builders), examples E11, E12, E19-E21 | done |
| 4 | GUIs (KROGER_gui*, KROGER_loop_viewer, KROGER_plot_extracted, KROGER_gui_D3RP) in tkinter + matplotlib | done |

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
* Not ported: the archived folder `SQ diffusion` (`KROGER_SQ_diffusion_script`,
  `SQ_calculation_diffusion`, `SQ_find_Tfreeze_diffusion`, `SQ_plot_outputs`,
  `modify_SQ_by_defect_removal`) and `CdTe/KROGER_SQ_Set_CdTe_Thermo_Conditions.m`
  that only it uses: KROGER.SQ replaces them.  Also not ported, because they
  call functions that are no longer in KROGER: `Ga2O3/Ga2O3_GaO_mu_boundaries.m`
  (`Ga2O3_G0`) and the old body of
  `KROGER_Validate_and_Save_Conditions_and_Do_Calculations.m`
  (`defect_equilibrium_dark_with_frozen`).
* Slow in Python: precipitate runs (E09 about 2 minutes); `pytest --runslow`
  runs E09.

## Stage 3 notes

* KROGER.D3RP1D runs take the same time steps as the MATLAB code in Octave
  (same step count, rejections and full-Newton retries) and agree to 1e-10
  or better: a 10 um Ga2O3 wafer with surface growth (1 s), a full floating
  wafer with different faces, Robin exchange and mediated diffusion, and
  CdTe with Te precipitates (1e-9 in the family totals; 3e-5 in individual
  precipitate cells near their noise floor).  The quasi-Fermi-level engine
  agrees to 1e-13 with the same Newton iteration counts.
* The sparse LU is SciPy's SuperLU with partial pivoting and no column
  reordering (the MATLAB code calls `lu` with three outputs).
* The precipitate rates of the 1D model are evaluated for all nodes at once
  (`kinetics.precips_rates_columns`, checked against the pointwise
  `precips_rates`); the CdTe precipitate runs are 10x faster than in
  Octave (E12: 75 s).  Ga2O3 runs take about 60 % of the Octave time.
* As in the MATLAB code, the initial precipitate cells enter the time
  integration as z0 + c_shift (1e3 cm^-3 per cell): KROGER.D3RP1D writes
  ln(z0 + c_shift) and D3RP_transient shifts once more.  Kept for
  agreement with MATLAB; negligible next to atol_conc = 1e8.
* `D3RP_Ga2O3_Build_Database` and `D3RP_Ga2O3_Build_Reactions` are functions
  (`build_database`, `build_reactions`) and reproduce the shipped databases
  exactly.
* `pytest --runslow` runs E11 (about 2 minutes) and E12.

## Stage 4 notes

* The windows are tkinter (standard library) with matplotlib plots:
  `python -m pykroger.gui` or `pykroger-gui`.  They follow the MATLAB
  windows field by field; calculations run in a background thread, so the
  windows stay responsive (progress in the terminal).
* Fields take the same expressions as in MATLAB (2100:-100:500,
  logspace(-8, 0, 5), [1e16 1e17], 0.5 + (-2:2)*1e-5); they are parsed, not
  evaluated, with the error messages of KROGER_gui_values.
* Results and saved problems are pyKROGER JSON files; the MATLAB .mat
  results of the MATLAB windows are not read.  "To/From workspace" use the
  dict `pykroger.gui.workspace`.
* 3D surfaces (two-variable sweeps) show log10 of the data on a log scale
  (matplotlib 3D axes have no log scale).
* Growth sites in the D3RP window are 0-based (num_sites indices).
* Tests: `tests/test_gui.py`; the data sets and plots run headless, the
  windows with `pytest --rungui` (needs a display; xvfb-run on Linux).
* Seen in the D3RP size distributions: empty precipitate cells sit at
  1e3 cm^-3 (= c_shift), the MATLAB initial-cell quirk noted in stage 3.
