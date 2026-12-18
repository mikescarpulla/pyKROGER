Files and structures
====================

This page describes the inputs of a KROGER problem: the structures that
hold them in memory, the files that keep them, and how they combine to
specify a problem fully.

Every problem, from one equilibrium to a heterostructure device, is made
of the same few structures, each of which can be kept in its own
plain-text JSON file.  Every input lives in one place only, and the
solvers never write their working values back into it, so a set of files
always describes exactly one problem.  MATLAB and Python read the same
files.

The three structures
--------------------

Every calculation needs three things: which defects exist and their
energies, how they react, and the conditions to solve under.

``defects``, the defect database
    Every defect and its charge states: formation energies at the
    valence-band maximum, the atoms each adds or removes (``cs_dm``), its
    site, degeneracies and, for mobile defects, the diffusion prefactor and
    migration barrier.  Load with ``pykroger.load_defects`` (MATLAB
    ``defects_db_load``, which also reads .mat and the spreadsheet
    template).  Ga\ :sub:`2`\ O\ :sub:`3`, CdTe and GaN databases ship with
    both versions.

``rxns``, the reaction database
    For the kinetic and device solvers: reactions between defects and
    carriers (capture and emission, complexes, Frenkel pairs), each with
    its rate law.  Reverse rates follow by detailed balance.  Load with
    ``pykroger.load_rxns`` (MATLAB ``rxns_load``).

``conditions``
    Everything else: temperatures, bands and densities of states, the
    chemical potentials (``muT_equilibrium``, temperatures by elements),
    what is held fixed, solver settings, and for kinetics and devices the
    times, bias, light, generation, faces and layers.  The set-ups in
    ``pykroger.materials`` (MATLAB ``KROGER_Ga2O3_default_conditions`` and
    the like) fill in a material.

Equilibrium and quenching need ``conditions`` and ``defects``; kinetics and
devices need all three.

The files of a device problem
-----------------------------

A device is more than one material: it has layers, contacts and
interfaces, each with values that a study may want to change or reuse.  So
a 1D wafer or device is split further, and each kind of input has its own
file:

.. list-table::
   :header-rows: 1
   :widths: 22 30 48

   * - File (format)
     - Python / MATLAB
     - What it holds
   * - defect database
     - ``load_defects``, ``save_defects`` / ``defects_db_load``, ``defects_db_save``
     - the defects (above)
   * - reaction database
     - ``load_rxns``, ``save_rxns`` / ``rxns_load``, ``rxns_save``
     - the reactions (above)
   * - material (``KROGER material 1``)
     - ``pykroger.d3rp.material_files`` / ``D3RP_material_*.m``
     - one material: bands at ``TRef`` and their temperature dependence,
       ``electron_affinity_eV``, ``eps_r``, carrier, lattice and site fields,
       ``name``, ``description``, ``sources``
   * - interface (``KROGER interface 1``)
     - ``pykroger.d3rp.interface_files`` / ``D3RP_interface_*.m``
     - one specific interface: the materials on either side, orientation,
       dipoles, electronic states, sheet species and reactions, transport
       (see "Faces, contacts and interfaces")
   * - problem (``KROGER D3RP problem 1``)
     - ``pykroger.d3rp.problem`` / ``D3RP_problem_*.m``
     - the conditions sorted into sections, the layers, the names of the
       other files, and the stages
   * - results record (``KROGER D3RP results 1``)
     - ``run_problem_results``, ``load_results`` / ``D3RP_problem_run_results``, ``D3RP_results_load``
     - complete copies of everything a run used, and its results (see
       "Examining the results")

How they fit together:

.. code-block:: text

    problem.json
      layers[k]          thickness, doping, material, defect_database, reaction_database
      layer_interfaces   which interface sits where
      material_files     name -> AB.json, ...
      interface_files    name -> AB_AC_001.json, ...
      database_files     defects.json, rxns.json (the problem's own)
      stages[s]          drive and output times of each part of the run

Each file holds one thing, and nothing is copied between them: a layer
names its material, never its band gap; a material names no database; an
interface names its materials, and the checker confirms they are those of
the layers on either side.

Layers
------

Layers say what is where in depth.  ``conditions.layers`` lists them from
the front face to the back, and a layer holds only what is its own: ``name``, ``thickness_um``, mesh, doping
(``acceptor_density_cm3``, ``donor_density_cm3``) and defect totals,
``material`` (or ``[front, back]`` with ``grading = 'linear'`` for a graded
layer), and optionally ``defect_database`` and ``reaction_database``.  A
layer with ``insulator_flag = 'On'`` is an insulator (MOS capacitor).

Materials and band offsets
--------------------------

A material file holds the values of one semiconductor (gap, electron
affinity, permittivity, densities of states, mobilities), so that it can be
used in many devices.  The band offset between two layers comes only from
their materials: the
conduction band steps by the difference of the electron affinities, the
valence band by that plus the difference of the gaps, both at the run
temperature.  Interface dipoles in an interface file add their step.  There
is no band-offset input, so an offset cannot disagree with the materials.

The material at the back face of the last semiconductor layer is the
reference that fills the run's conditions; every other layer gets band
fields that give the right offsets.  A wafer whose layers all name one
material runs bit for bit as the same wafer without material files.  The
carrier, lattice and site fields come from the reference material in every
layer (the checker warns if another layer's material differs in them).
Run settings such as ``T_anneal`` and the statistics flags stay in the
conditions.  Ga\ :sub:`2`\ O\ :sub:`3` ships as ``Ga2O3.json``.

Databases per layer
-------------------

Defects in different layers of a heterostructure need not be the same, and
a study may want to compare two databases for one material.  So databases
are assigned to layers, not to materials.  A layer that names no database
uses the problem's.  A layer that names one
uses it there, so a heterostructure can give a dopant another level, or
leave it out, in one layer; and because a material names no database, one
material can be tried with two databases.  In a script the run takes one
set of databases in memory:

.. code-block:: python

    from pykroger.d3rp.layer_databases import layer_database_set

    conditions.layers[1]['defect_database'] = 'AlGaO'
    databases = layer_database_set({'': defects, 'AlGaO': algao_defects},   # '' = the problem's
                                   {'': rxns})
    result = D3RP1D_TD(conditions, databases, databases)

The layers share one model:

* The species are the union by name over the databases.  A defect in
  several databases has the same charge states in each, and every database
  the same elements in the same order.
* Where a layer's database gives a species another formation energy,
  degeneracy or site prefactor, the difference enters the same
  position-dependent shifts as the band offsets, so every node keeps
  detailed balance with its own values.  Formation energies are referenced
  to each material's own valence-band maximum.
* A species a layer's database leaves out is zero there, and no flux of it
  crosses into that layer.
* Diffusion coefficients are each layer's own; a face between two layers
  uses their harmonic mean.
* Reactions are the union by name and act only where their database lists
  them and all their species exist.

Contacts and interfaces keep the problem's databases.

Changing inputs in memory
-------------------------

Studies change inputs and compare runs.  Materials, interfaces and
databases are ordinary structures in memory, so a sweep changes a value and runs again under the same name, with no files
written; ``save_material`` and ``save_interface`` write a changed one as a
new file and refuse to overwrite unless asked (``overwrite=True``; MATLAB a
third argument ``true``).  ``run_problem`` and ``run_problem_results``
(MATLAB ``D3RP_problem_run``, ``D3RP_problem_run_results``) take
``materials``, ``interfaces``, ``defects`` and ``rxns`` in memory in place
of the files.  Step 6 of the quick start shows a sweep.

Stages, temperature and self-heating
------------------------------------

An experiment is a sequence: an anneal, a bias step, a cooldown.  Stages
describe that sequence.  A problem runs its stages one after another, each from the last profile of
the one before.  A stage holds its drive (bias, light and defect
generation tables, times from the start of the stage), its output times,
and optionally its own temperature: ``T_anneal``, or a piecewise-linear
table ``T_anneal`` with ``T_anneal_times_s`` (and ``T_anneal_dT_max_K``).

With ``self_heating_flag = 'On'`` (off by default) the wafer has one
uniform temperature :math:`T_w` from the heat balance with its heat sink at
the stage temperature :math:`T_\mathrm{sink}`:

.. math::

    C \frac{dT_w}{dt} = A J V + P_\mathrm{other} - \frac{T_w - T_\mathrm{sink}}{R_\mathrm{th}}

.. code-block:: python

    stage = Struct(name='forward', output_times_s=[1e-4, 1e-3],
                   bias_times_s=[0.0, 1e-9, 1e-3], bias_voltages_V=[0.0, -0.5, -0.5],
                   self_heating_flag='On',
                   self_heating_thermal_resistance_K_W=100.0,   # R_th
                   self_heating_heat_capacity_J_K=1e-6,         # C
                   self_heating_power_W=0.0,                    # P_other (W), or a table
                   self_heating_dT_max_K=1.0)

``self_heating_history(results)`` returns :math:`T_w` against time.  How the
temperature is stepped is under "Under the hood".  See the example
"Self-heating of a forward-biased diode".
