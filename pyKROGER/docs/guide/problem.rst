How a problem is set up
=======================

Every KROGER calculation reads the same few structures.  Each input is kept
in one place only, and the solvers never write their in-progress values
back into them.

``defects``
    The defect database: every defect, its charge states, their formation
    energies at the valence-band maximum, the atoms each adds or removes
    (``cs_dm``), the lattice site it sits on, degeneracies and, for mobile
    defects, the diffusion prefactor and migration barrier.  Databases are
    JSON files (``pykroger.load_defects``); the Ga2O3, CdTe and GaN
    databases ship with pyKROGER.

``conditions``
    Everything about the calculation that is not the database: the
    temperatures, band edges and densities of states, the chemical
    potentials (``muT_equilibrium``, one row per temperature, one column
    per element), what is held fixed, the solver settings, and for the
    kinetic and device solvers the times, temperatures, bias, light and
    generation.  The material set-ups in ``pykroger.materials`` fill in the
    material constants.

``rxns``
    For the kinetic and device solvers only: the reactions between defects
    and carriers (capture and emission, complex formation, Frenkel pairs,
    ...), each with its rate law, from a JSON file (``pykroger.load_rxns``).

The solvers
-----------

Every problem is one of eight kinds: a uniform crystal (0D) or a wafer
resolved in depth (1D), solved for equilibrium (EQ), steady state (SS), a
transient under a constant drive (TR) or a drive that changes in time (TD).

.. list-table::
   :header-rows: 1
   :widths: 10 22 68

   * - Name
     - Engine
     - What it solves
   * - 0D.EQ
     - ``EQ``
     - Defect equilibrium at each temperature of ``conditions.T_equilibrium``
       (then ``FQ`` for the full quench).
   * - 0D.SS
     - ``qfl_steady_state``
     - Charge states at fixed quasi-Fermi levels.
   * - 0D.TR
     - ``DK``
     - Kinetics at one temperature under constant generation.
   * - 0D.TD
     - ``DK`` or ``SQ``
     - Kinetics with a temperature history, timed generation or light
       (``SQ`` for sequential quenching on cooling).
   * - 1D.EQ
     - not built yet
     - The wafer in equilibrium.
   * - 1D.SS
     - ``D3RP1D_TD``
     - The wafer starts from its steady state under the drive at t = 0.
   * - 1D.TR
     - ``D3RP1D`` or ``D3RP1D_TD``
     - Drift, diffusion, reaction and Poisson's equation under constant
       bias and light.
   * - 1D.TD
     - ``D3RP1D_TD``
     - Bias, light or defect generation that change in time.

``pykroger.solver_choice(conditions)`` reads the conditions and names the
solver that fits; ``pykroger.solve(name, ...)`` checks that the conditions
fit the name, then runs the engine, so its results are exactly those of the
engine called directly.  TR and TD use the same engine: the name only tells
the checker to confirm that the drive is constant.

Problems in stages, their temperature, and self-heating
--------------------------------------------------------

A whole 1D problem can be kept in one plain-text JSON file that both
versions load and run (``pykroger.d3rp.problem``; MATLAB
``D3RP_problem_run.m``): the conditions sorted into sections, the database
files, and stages run one after the other, each from the last profile of
the one before.  A stage holds the drive of that part of the run (bias,
light and defect generation tables, with times from the start of the
stage) and its output times.

A stage may set its own temperature: ``T_anneal`` (one value), or
``T_anneal`` with ``T_anneal_times_s`` and ``T_anneal_dT_max_K`` (a table,
piecewise linear).  ``run_problem`` then runs it as consecutive pieces,
each a ``D3RP1D_TD`` run at one temperature, with the drive tables cut to
each piece.

With ``self_heating_flag = 'On'`` (off by default;
``pykroger.d3rp.self_heating``) the wafer has one uniform temperature
:math:`T_w` from the heat balance with its heat sink,

.. math::

    C \frac{dT_w}{dt} = A J V + P_\mathrm{other} - \frac{T_w - T_\mathrm{sink}}{R_\mathrm{th}},

where :math:`T_\mathrm{sink}` is the stage's temperature and :math:`A J V`
is the electrical power delivered to the device, all of it counted as heat
(exact in a steady state; the charging energy of the device capacitance at
a bias step is counted too, which moves a real wafer by microkelvins).

.. code-block:: python

    stage = Struct(name='forward', output_times_s=[1e-4, 1e-3],
                   bias_times_s=[0.0, 1e-9, 1e-3], bias_voltages_V=[0.0, -0.5, -0.5],
                   self_heating_flag='On',
                   self_heating_thermal_resistance_K_W=100.0,   # R_th
                   self_heating_heat_capacity_J_K=1e-6,         # C
                   self_heating_power_W=0.0,                    # other heat (W), or a table
                   self_heating_dT_max_K=1.0)                   # the default
    results, run_conditions, defects, rxns = run_problem(problem, folder)
    history = self_heating_history(results)   # T_w against time, power per piece

The temperature is updated between pieces, outside the Newton iteration:
each piece is long enough for :math:`T_w` to change by about
``self_heating_dT_max_K``, runs at the mean of :math:`T_w` at its start and
its predicted end, and the heat balance is then integrated exactly over
it; a piece that changed :math:`T_w` by more than 1.5 times that is run
again at half the length.  ``self_heating_power_W`` (with
``self_heating_power_times_s`` for a table) adds other heat, such as an
ion beam.  The next stage starts at the wafer temperature this one ended
at when it has self-heating too.  See the gallery page "Self-heating of a
forward-biased diode".

Materials, layers and the results record
----------------------------------------

The material values of a 1D wafer can live in material definition files
instead of the conditions (``pykroger.d3rp.material_files``; MATLAB
``D3RP_material_*.m``).  A material file is plain JSON, format
``KROGER material 1``: the band fields at ``TRef`` (``EgRef``, ``EvRef``,
``NcRef``, ``NvRef``) and their temperature dependence
(``T_dep_bands_flag``, ``Eg0``, ``varshini_a``, ``varshini_b``,
``EcT_fraction``), ``electron_affinity_eV``, ``eps_r``, the carrier,
lattice and site fields, and ``name``, ``description``, ``sources``,
``defect_database`` and ``reaction_database``.  Run settings such as
``T_anneal`` and the statistics flags stay in the conditions.  Ga2O3 ships
as ``data/materials/Ga2O3.json`` (MATLAB ``materials/Ga2O3.json``).

Each layer then names its material and holds only its own name, thickness,
mesh and doping; a graded layer names two materials, ``material =
['front', 'back']`` with ``grading = 'linear'``:

.. code-block:: python

    from pykroger.d3rp.material_files import load_material, save_material
    from pykroger.d3rp.problem import problem_from_conditions, run_problem_results, load_results

    conditions.layers = [dict(name='p', thickness_um=1.0, acceptor_density_cm3=1e17, material='AB'),
                         dict(name='n', thickness_um=2.0, donor_density_cm3=1e16, material='AB-wide')]
    problem = problem_from_conditions(conditions, stages, 'defects.json', 'rxns.json', 'junction',
                                      material_files={'AB': 'AB.json', 'AB-wide': 'AB-wide.json'})

The band offset between two layers comes only from their materials: the
conduction band steps by the difference of the electron affinities and the
valence band by that plus the difference of the gaps, each material's
values taken at the run temperature.  There is no band-offset input, so an
offset cannot disagree with the materials.  Fixed interface dipoles, when an
interface defines them, add their potential step to this; their number per
area and their length are separate inputs, one dipole being one positive
and one negative charge, so the step is (number per area) x q x (length) /
(eps0 eps_r).  The same two materials with different orientations or
terminations are different interfaces, with their own dipoles.

The material at the back face of the last semiconductor layer is the
reference: its values fill the run conditions, and every other layer gets
band fields that make the existing layer-band machinery give the right
offsets.  A wafer whose layers all name one material runs bit for bit as
the same wafer without material files.  The carrier, lattice and site
fields are still taken from the reference material in every layer; the
problem checker warns when another layer's material differs in them.

Materials are ordinary structures in memory, keyed by name.  A sweep
changes a value in memory and runs again under the same name, with no files
written:

.. code-block:: python

    materials = {'AB': load_material('AB.json'), 'AB-wide': load_material('AB-wide.json')}
    for chi in (3.8, 3.9, 4.0):
        materials['AB-wide'].electron_affinity_eV = chi
        record = run_problem_results(problem, folder, materials=materials)
    save_material('AB-wider.json', materials['AB-wide'])   # refuses an existing file
                                                            # unless overwrite=True

``run_problem_results(problem, folder, save_file=None, ...)`` (MATLAB
``D3RP_problem_run_results.m``) runs the problem and returns one record,
format ``KROGER D3RP results 1``, holding complete copies of everything the
run used: ``problem``, ``materials`` (those the layers used, copied before
the run), ``defect_database``, ``reaction_database`` (as in its file,
before ``rxns_load``) and ``runs``, one entry per run with its ``result``
and ``conditions``.  With ``save_file`` the record is also saved as one
JSON file, never over an existing file unless ``overwrite=True``.  A later
change in memory does not change a record.  To repeat a calculation, or
start a new one from it, pass its parts back:

.. code-block:: python

    old = load_results('results.json')
    again = run_problem_results(old.problem, folder, materials=old.materials,
                                defects=old.defect_database, rxns=old.reaction_database)

``run_problem`` and ``run_problem_results`` also take ``defects`` and
``rxns`` in memory, so a database can be varied the same way.  See the
gallery page "Material files, a heterojunction and the results record".
