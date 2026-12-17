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
* `pytest --runslow` runs E11 (about 4 minutes) and E12.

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

## Additions after the port (December 2026)

* Site exclusion in KROGER.D3RP1D (`conditions.site_exclusion_site_types`):
  the excess chemical potential -kBT*sum_s n_is*ln(1 - theta_s) of the
  species on limited site types enters the Scharfetter-Gummel fluxes (in the
  slot of the carrier degeneracy correction, with the cross-species terms in
  the Jacobian), the surface (Dirichlet) values and the post-processed
  chemical potentials.  The Jacobian is checked against finite differences.
  Reactions that change the occupancy of a limited site type would need
  site-blocking factors in their rates and are refused.
* Per-face surface Fermi-level references (`EFs_ref = [left, right]`) and
  surface recombination velocities of the carriers.
* A free surface Fermi level (`EFs_ref = 'equilibrium'`, symmetric half
  wafer): solved at every step from equilibrium of the surface with the
  ambient and zero field at the surface (no surface charge); uniform initial state;
  `result.EFs_left_t`; the wafer's total charge is held exactly through
  surface growth and the dopant rescaling (restored from the free carriers).
  Jacobian checked against finite differences.
* Layered wafers (`conditions.layers`, pykroger.d3rp.layers): layers of the
  same material with their own fixed ionized doping and defect totals; a
  bulk state per layer (kinetic_equilibrium / kinetic_fullquench take a
  fixed charge), a node and refinement at every interface, the fixed doping
  of each control volume in Poisson's equation, an ohmic face at its own
  layer's bulk Fermi level.  Unlayered runs are bit-identical to before; one
  layer reproduces them bit for bit (tests/test_d3rp_layers_problem.py).
* Problem definition files (pykroger.d3rp.problem; MATLAB D3RP_problem_*.m):
  a whole problem (material, layers, boundary and initial conditions,
  time-dependent stages with concentrations added at the start of a stage,
  mesh, solver) in one plain-text JSON file that both versions read, write
  and run.  First problem: problems/ag_tid_sim (Python and Octave runs agree
  within 5e-5 of the injected pairs).
* KROGER JSON databases (format "KROGER JSON 1", shared with MATLAB's
  defects_db_save / rxns_save): save_defects and save_rxns now write it (1-based
  indices, as the .mat files); load_defects / load_rxns read it, the .mat
  files, the older pyKROGER JSON copies, and (load_defects) the KROGER Defect
  Database Template spreadsheet (defects_from_xlsx, needs openpyxl).
* A localized carrier may have a drift mobility (carrier_mu300, Einstein
  relation) instead of a hopping diffusivity.
* Currents: every run records the conduction current of every species and
  the displacement current (BDF formula of the step, so the total current is
  the same at every face to ~1e-11 of the one-way fluxes).
* `pykroger.D3RP1D_TD` (pyKROGER.D3RP1D-TD; MATLAB `KROGER.D3RP1D_TD`,
  KROGER.D3RP1D-TD): the floating-potential row of D3RP1D becomes the
  external circuit vR = (V(t) - R_s*J)/kBT.  Voltage tables (sweeps, steps
  with a restart of the BDF history at each jump), sine protocols with a
  lock-in impedance and C-V, Beer-Lambert light (also in D3RP1D), species
  frozen in place, start from a previous result.  Checked: ohmic resistor
  J = sigma*V/L to 1e-14, series resistance, impedance 1/(G + i*omega*C) of
  the resistor to 2e-3, Mott-Schottky doping to 1.1 %, photoelectron
  collection exp(-alpha*h0/2) to 1e-12, open circuit (R_s -> infinity) equal
  to the floating D3RP1D, ideality 0.99 of the Schottky diode of E23.
  Ideas from Driftfusion (AGPL-3.0; protocols, contacts, series resistance,
  ion volume exclusion, light) and the ASU solvers (PVRD-FASP: carriers and
  defects alike, stress/measure separation of time scales, light soaking,
  thermionic contacts, the staircase I-V schedule from a snapshot,
  `bias_table_staircase`); no code from either was copied.  The ASU MATLAB
  engine (pvrd_matlab, no licence given; read as a reference) decouples the
  reaction, diffusion and Poisson solvers in Gummel loops (operator
  splitting or full operator, a "DAE" Poisson form to stabilize the
  decoupling, step doubling/halving); none of that is used: in 1D the fully
  coupled L-stable BDF2 needs no splitting, keeps the discrete current
  continuous, and has local error control.  A natural next step from their
  design: position-dependent material properties (heterostructures, grain
  boundaries).
* The MATLAB version was written alongside: E22-E25 give the same step
  counts and results in Octave and Python, and the stored Octave references
  of D3RP1D (d3rp_ga2o3, d3rp_ga2o3_asymmetric) are reproduced bit for bit
  by the changed MATLAB code.
* Example problem `d3rp.hypothetical_ab` and examples E22 (floating wafer,
  steady state equal to an independent Poisson-Boltzmann solve to 4e-9 V),
  E23 (J-V hysteresis from the mobile donors; the site cap at the blocking
  contact), E24 (light soaking with frozen-donor J-V and C-V before and
  after) and E25 (device checks against closed forms).
* Mesh caveat for E23: the donor layer at the blocking contact in strong
  forward bias is thinner than the 1 nm first cell; the cap keeps it
  bounded, but its structure is not resolved.
