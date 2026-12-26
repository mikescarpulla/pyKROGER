# pyKROGER

Python version of **KROGER**, the defect-concentration program of Mike
Scarpulla's group (University of Utah).  The MATLAB original is at
[github.com/mikescarpulla/KROGER](https://github.com/mikescarpulla/KROGER).

**Documentation** (both versions, with a quick start and runnable
examples): https://mikescarpulla.github.io/pyKROGER/

pyKROGER is a port of the current MATLAB code: KROGER.EQ, KROGER.FQ, the
loops and the material set-ups, the kinetic codes KROGER.DK and KROGER.SQ
(reaction networks, precipitates), KROGER.D3RP1D (1D drift-diffusion-
reaction-Poisson anneals) and the KROGER windows (see
[docs/PORTING_STATUS.md](docs/PORTING_STATUS.md)).  Its results are checked
against the MATLAB code: the tests compare with results of the MATLAB
functions run in Octave/MATLAB (`tests/reference`, made by
`tools/make_reference.py`) and repeat the self-checks of the KROGER examples.
The first Python port (v1) is kept in [`../pyKROGER_v1`](../pyKROGER_v1).

## Install

From this folder (`pyKROGER` of the repository):

```
pip install -e .            # numpy, scipy, matplotlib
pip install -e .[mat,test]  # also mat-io (reads KROGER .mat databases) and pytest
```

Python 3.9 or newer.

## The G thermochemistry functions

The Gibbs energies of the pure substances (`G_O2_gv`, `G_Ga2O3_ls`, ...) hold
copyrighted thermochemical data.  They may be used internally but **must not
be redistributed**, so they are not in this repository.  Keep them in a local
folder that git ignores:

```
pyKROGER/                <- the repository
  G_thermo_local/        <- put G_O2_gv.py, G_Ga2O3_ls.py, ... here (ignored by git)
  pyKROGER/src/pykroger/...
```

pyKROGER looks for them, in this order, in folders given with
`pykroger.thermo.set_G_thermo_folder(...)`, in the folders of the environment
variable `PYKROGER_G_THERMO_DIR`, in `G_thermo_local` or `G_thermo_files` in
the current folder or any folder above it, and in `~/.pykroger/G_thermo`.
Each substance is one Python file defining one function of the same name,
`G0_<substance>.py` or `G_<substance>.py`, with the signature of the MATLAB
files: `G(T, P_tot, X_i, P_units)` in eV per formula unit.  The `.gitignore`
excludes `G_thermo_local/`, `G_thermo_files/`, `G0_*.py` and `G_*.py` so
that they cannot be committed by accident.  If a folder holds both forms for
a substance, the `G_` file is used.

To make the Python files from your MATLAB `G_*.m` files:

```
python tools/convert_matlab_G_functions.py path/to/G_thermo_files G_thermo_local
python tools/convert_matlab_G_functions.py path/to/G_thermo_files G_thermo_local --check   # compare with Octave
```

Calculations with T-independent chemical potentials (e.g. the CdTe default
problem) need no G functions; tests that need them are skipped when none are
found.

## Quick start

```python
import numpy as np
import pykroger
from pykroger.materials import ga2o3

conditions, defects = ga2o3.default_conditions(np.arange(2100, 499, -200))  # Ga2O3 in O2 at 1 atm
equilibrium = pykroger.EQ(conditions, defects)          # KROGER.EQ
quench = pykroger.FQ(equilibrium, conditions, defects)  # KROGER.FQ
print(equilibrium.EFn, quench.n)
```

A 1D anneal (KROGER.D3RP1D) of a beta-Ga2O3 wafer:

```python
import numpy as np
import pykroger
from pykroger.d3rp import ga2o3
from pykroger.d3rp.plots import plot_results

conditions, defects, rxns = ga2o3.setup()     # 650 um (001) wafer, 1273 K in 1 atm O2
conditions.thickness_um = 10
conditions.t_out = np.logspace(-9, 3, 13)
result = pykroger.D3RP1D(conditions, defects, rxns)
plot_results(result, defects, conditions)
```

The same wafer model with a voltage source across it, pyKROGER.D3RP1D-TD
(`pykroger.D3RP1D_TD`; MATLAB `KROGER.D3RP1D_TD`): voltage sweeps, steps or a
sine (impedance, C-V), optional series resistance, Beer-Lambert light,
contact recombination velocities, site exclusion of mobile ions, species
frozen in place for measurements on a fixed defect configuration, and the
conduction current of every species plus the displacement current at every
step (ideas from Driftfusion and the ASU PVRD-FASP solver; see
`docs/PORTING_STATUS.md`):

```python
import numpy as np
import pykroger
from pykroger.d3rp import bias_table_cyclic_sweep, hypothetical_ab

conditions, defects, rxns = hypothetical_ab.setup()   # made-up 2 eV semiconductor with a mobile donor
conditions.t_out = np.logspace(-12, 5, 18)
equilibrated = pykroger.D3RP1D(conditions, defects, rxns)
conditions.bias_times_s, conditions.bias_voltages_V = bias_table_cyclic_sweep(0.0, [1.0, -1.0], 1e3)  # V/s
conditions.t_out = conditions.bias_times_s[1:]
result = pykroger.D3RP1D_TD(conditions, defects, rxns, start=equilibrated)
V, J = result.currents.V_applied, result.currents.J_total      # J-V curve (A/cm2)
```

Solver names (`pykroger.solvers`): every problem is 0D or 1D, solved for
equilibrium (EQ), steady state (SS), a transient under constant drive (TR) or a
time-dependent drive (TD).  `pykroger.solve('auto', conditions, defects, rxns)`
picks the name from the conditions (`solver_choice`) and runs its engine (EQ,
qfl_steady_state, DK or SQ, D3RP1D, D3RP1D_TD) with results identical to calling
it directly; `solver_problems` checks a given name.  1D.SS
(`conditions.steady_state = True`, `pykroger.d3rp.steady_state`, off by default)
starts D3RP1D_TD from the steady state at the drive of t = 0 (bias and light): the conserved combinations of species (left null space of the stoichiometry, in reduced row echelon form: one law per node for immobile species, one law over the wafer for mobile species with no exchange at the surfaces) are held at their start values; it tries Newton at the full drive, then continuation in the drive, then time integration (a pseudo-transient with a 1 s bias ramp, out to 1e12 s) and a Newton polish (`solver.steady_state_method` 'auto', 'continuation' or 'pseudo-transient'); the run's transient then starts from it; `result.steady_state` says how it was found (tests/test_d3rp_steady_state.py). Electronic interface states (`interface_defects`) are unknowns of the steady equations, with the total of each energy bin held, so Newton solves them directly; so are the sheet species of interface reactions (`interfaces`), with each total the reactions conserve (the occupants of a site) held (tests/test_d3rp_steady_interface_states.py).
A problem stage may set `steady_state`.  1D.EQ is not built yet.  A problem
file may give `solver` as `1D.TD` or `1D.TR`.

Frozen processes (`pykroger.kinetics.frozen_processes`, off by default):
`conditions.frozen_processes` holds slow processes fixed so the solver can skip
them: `defect_transport` (no defect moves: drift-diffusion-reaction-Poisson,
DDRP), `charge_exchange` (no capture or emission at defects: fixed defect
charge, as for a sweep faster than the traps), `defect_reactions` (no complexes
or Frenkel pairs form or break up), and `reactions` and `species` by name.  Each
reaction has a kind (`reaction_kind`: band, charge exchange or defect reaction;
`model.rx.kind`), and a frozen run equals the run with those reactions frozen
in the rxns database.
When every defect is frozen (no transport, no reaction), the run solves only the
electronic carriers and the potential, with the defects as fixed charge
(drift-diffusion-Poisson, `pykroger.d3rp.reduced_solver`), and expands the
result back to every species; `frozen_processes.reduced_solver = False` keeps
every species in the solve.

Every run is checked before it starts (`pykroger.d3rp.problem_check`: errors
stop it, warnings ask whether to go on, unless `accept_warnings=True`) and
after it ends (`result.checks`, a pass/fail table; `pykroger.d3rp.solution_check`
re-checks a saved result).  D3RP1D-TD runs need `bias_series_resistance_ohm`
(0 for none) and take `device_area_cm2` (1 cm2 by default).  Switches, all off
by default: velocity saturation (`carrier_vsat_cm_s`, `carrier_vsat_beta`), a
thermionic Schottky contact (`schottky_thermionic_emission_contact`), the
tunneling current through the Schottky barrier fed back into the solver
(`schottky_tunneling_feedback`), with its energy floor held from step to step
while it is still good (`conditions.solver.tunneling_floor_hold`, for runs at a
tight `rtol` whose steps the floor's small jumps would otherwise keep small)
and its exit spread over the last part of the barrier
(`schottky_tunneling_exit_spread`, so the exit moves continuously when a
second hump of the barrier rises through an energy),
the total current in the step control
(`conditions.solver.current_step_control`) and defect states on either
contact or on layer boundaries (`conditions.interface_defects`, plots in
`pykroger.d3rp.plots.plot_interface_states`), chemical species on a face or a
layer boundary made and removed by interface reactions with the bulk (on
either side of a boundary, with species that cross it only by those
reactions), the band carriers and the metal or ambient, with interface dipoles (`conditions.interfaces`, also a
problem stage field; `pykroger.d3rp.interface_reactions`), traps near the Schottky contact
that exchange electrons with the metal by tunneling
(`schottky_trap_tunneling_reactions`) and field-enhanced trap emission and
capture (`trap_field_enhancement_reactions`, Hurkx;
`pykroger.d3rp.trap_tunneling`), and the image potential of every charged
species near a Schottky contact (`image_potential_flag`,
`image_potential_cutoff_nm`; `pykroger.d3rp.image_potential`), which also
moves the trap levels of those reactions with the local bands.  All the barrier physics is one package
(`pykroger.d3rp.barrier`) for band electrons or holes at either contact:
`conditions.schottky_barriers` lists the barriers (`'left electron'`, the
default, `'left hole'`, `'right electron'`, `'right hole'`), with the hole
constants `schottky_tunneling_mass_hole` and
`schottky_richardson_hole_A_cm2K2`.  Inputs, method and limits: KROGER
`D3RP/README_D3RP.md`, the same in both codes.

`conditions` and `defects` are `pykroger.Struct`s: dicts whose keys are also
attributes, holding the same fields as the MATLAB structs.  Copy one with
`c = conditions.copy()` before changing it (assignment does not copy in
Python).

Differences from MATLAB:

* **Indices are 0-based**: `cs_ID`, `cs_indices_lo`, `cs_indices_hi` (still
  inclusive), `indices_of_fixed_elements`, `host_element_sites`,
  `carrier_site_index`, defect numbers in groupings (padded with -1), loop
  item numbers and dimensions.  The database loader converts the MATLAB files.
* Vectors are 1-D numpy arrays (no row/column distinction); per-temperature
  tables are `num_T x num_items`.
* Databases: `pykroger.load_defects` reads KROGER `.mat` files directly
  (MATLAB string arrays need `mat-io`) and the JSON copies of the KROGER
  databases in `src/pykroger/data` (a bare file name is enough:
  `load_defects('Ga2O3_Varley_all_defects_new_092724.json')`).
  `save_defects` and `save_rxns` write plain-text KROGER JSON databases
  (format "KROGER JSON 1"), which KROGER (MATLAB) reads and writes too;
  `load_defects` also reads the KROGER Defect Database Template spreadsheet.
* D3RP problems can be kept in one plain-text JSON file that both versions
  load and run (`pykroger.d3rp.problem`, e.g. `problems/ag_tid_sim`), with
  layered wafers (`conditions.layers`: fixed doping per layer).  A stage may
  set its own temperature (`T_anneal`, or a table with `T_anneal_times_s`),
  and with `self_heating_flag = 'On'` the wafer has one uniform temperature
  from the heat balance with its heat sink, C dT/dt = A J V + P_other -
  (T - T_sink)/R_th, updated between short pieces of the run
  (`pykroger.d3rp.self_heating`; off by default).
* Layers can name materials kept in material definition files
  (`pykroger.d3rp.material_files`, format "KROGER material 1"; Ga2O3 ships in
  `data/materials`).  Band offsets come only from the materials' electron
  affinities and gaps at the run temperature.  Materials can be changed in
  memory and run again under the same name, and saved as new files (never
  over an existing file unless asked).  `run_problem_results` returns, and
  saves as JSON, one record with complete copies of the problem, the
  materials, the databases and every run, from which the run can be repeated
  (`load_results`).
* Each layer can use its own defect and reaction databases
  (`pykroger.d3rp.layer_databases`; layer fields `defect_database`,
  `reaction_database`; a material file names none, so one material can be
  run with different databases): the species are the union over
  the layers, a level that differs between layers enters the position-
  dependent shifts so each layer keeps detailed balance, and a species a
  layer's database leaves out is held at zero there.  Off unless a layer
  names a database.
* Interface definition files (`pykroger.d3rp.interface_files`, format
  "KROGER interface 1") describe one specific interface: the materials on
  either side (checked against the layers before a run), orientation and
  termination, fixed dipoles (number per area and length as separate
  inputs), electronic states, sheet species and reactions at either contact, and
  the transport across a layer boundary (thermionic emission by default) or
  into the metal at a contact (thermionic emission, equilibrium or a
  surface velocity).
  There is no band offset field: the offset is the affinity difference plus
  the dipole step.  `conditions.layer_interfaces` places them; the results
  record holds copies of the interfaces used.
* Results are saved as pyKROGER JSON (or `.mat` with `pykroger.io.save_mat`).
* The legacy global searches for fixed element totals ('particleswarm_*',
  'grid_fminsearch') use SciPy stand-ins; the default Newton solver is the
  same as in MATLAB.

## The KROGER windows

```
python -m pykroger.gui                 # or: pykroger-gui
python -m pykroger.gui results.json    # a saved result in its analysis window
```

The main window sets up the problem (material, defect database,
temperatures, defects to include) and opens the calculation windows:
KROGER.EQ / KROGER.FQ, variable sweeps with the loop viewer (curves and
surfaces), KROGER.SQ and KROGER.DK (with precipitates, generation sources and
light) and KROGER.D3RP1D (profiles vs depth).  Every window saves its results
(pyKROGER JSON) and every plotted data set (JSON, .mat or text).  The windows
need tkinter (part of the standard Python installers; on Linux the package
`python3-tk`).

## Importing defects from doped

```
pip install doped                                   # only to read the doped file
python -m pykroger.gui.doped CdTe_thermo.json.gz    # or: pykroger-doped
```

The converter window turns the output of
[doped](https://github.com/SMTG-Bham/doped) (a `DefectThermodynamics` JSON
file, or a dict of `DefectEntry` objects) into a KROGER defect database
(KROGER JSON and .mat) and a KROGER material file.  It fills in what doped
gives (formation energies, charge states, degeneracies, site densities, band
gap, dielectric constant, Nc and Nv from the bulk DOS; KROGER's dilute
concentrations then equal doped's) and asks, with typed and checked fields,
for what it does not: diffusion (doped computes no migration barriers), the
two constituents of each complex and its binding energies against them
(doped identifies no complex constituents), and the remaining host values.
Its choices are kept in a recipe that `python -m pykroger.doped_import
recipe.json` rebuilds from.  See docs/guide/doped_import.rst.

## Importing defects from other point-defect programs

```
python -m pykroger.gui.defect_import [file] [--program KEY] [--formula CdTe]    # or: pykroger-defect-import
```

The same converter for pymatgen-analysis-defects (and atomate2), pydefect,
SC-Fermi and py-sc-fermi, Spinney, DefAP, PyDEF, PyCDT (legacy pymatgen) and
AiiDA-defects.  Besides the doped converter's tabs it asks for the element
changes and host sites of defects a program records only by name, the cell
volume and sites per cell where it gives no structure, and the elemental
reference energies or the chemical potentials the energies were computed at.
None of these programs computes migration barriers; pymatgen-analysis-defects
(DefectComplex), pydefect (its complex maker) and PyDEF (multi-defect studies)
record complex constituents.  `python -m pykroger.defect_import recipe.json`
rebuilds the files.  See docs/guide/defect_program_import.rst.

## Migration barriers from NEB results

```
python -m pykroger.neb_import neb_output.json --host CdTe    # lists the hops of NEB files
```

Every converter window (doped, DASP, the other programs) has a Migration (NEB) tab that reads NEB results:
atomate2 / emmet `NebResult` (ASE and machine-learned-potential NEB), `NebTaskDoc` (VASP NEB) and
`NebPathwayResult` (ApproxNEB), pymatgen `NEBAnalysis` (JSON, or a VASP NEB folder with pymatgen installed) and
pymatgen-analysis-diffusion `MigrationGraph` hops with barriers added to them.  No tool records which defect or
charge state a hop is for, so the moving atom, the element changes (supercell composition minus whole host formula
units) and the structure charge are worked out from the images; a hop that matches one defect and one kept charge
state fills that charge state's Em, and the others are listed for you to assign.  D0 stays on the Defects tab.  See
docs/guide/neb_import.rst.

## Examples and tests

`examples/` holds Python versions of the KROGER examples (`E01_...py`,
...), a complete Ga2O3 equilibrium/quench workflow
(`ga2o3_equilibrium_and_quench.py`), the kinetic SQ scripts (`sq_*.py`) and
the D3RP scripts (`d3rp_ga2o3_anneal.py`, `d3rp_ga2o3_qfl.py`,
`d3rp_cdte_te_precipitates.py`) and four examples with a mobile ion that are
also in the MATLAB code: E22 (floating wafer with a midgap-pinned surface),
E23 (the same wafer under bias: J-V sweeps, a voltage step), E24 (light
soaking) and E25 (device checks against closed forms).  Run the tests with `pytest`
(`pytest --runslow` adds the long runs, `pytest --rungui` the window tests).  The
correspondence of MATLAB files and Python functions is in
[docs/MATLAB_to_Python.md](docs/MATLAB_to_Python.md).

`problems/` holds research calculations whose results are reported rather than
checked, with the same names as the MATLAB ones:
`ga2o3_thick_wafer_kinetics.py` anneals a 600 um Sn-doped beta-Ga2O3 wafer in
O2 from two initial defect contents (see `problems/README.md`).

The Ga2O3 D3RP databases (`Ga2O3_D3RP_*_12082026.json`) take their diffusion
and reaction parameters from the literature, checked in December 2026; the
sources, with DOIs, are listed in the MATLAB `D3RP/README_D3RP.md` and at the
top of `src/pykroger/d3rp/ga2o3.py`.

## License

GPL-3.0 (see LICENSE).
