Quick start
===========

This tutorial walks through setting up and running KROGER problems, from
the simplest to the hardest, in six steps.

Each step adds one idea to the last, so that by the end you can build a
device from files and sweep its inputs.  Steps 1 to 3 are uniform crystals
(the 0D problems), steps 4 to 6 a device in depth (1D); the page "Problem
classes and solvers" explains those terms.  Each step shows the Python and
the MATLAB code, which give the same numbers.  Steps 1 to 3 use Ga\ :sub:`2`\ O\ :sub:`3`;
steps 4 to 6 use the made-up semiconductor AB (band gap 2 eV, one donor,
one acceptor), which runs in a second.

Install
-------

**Python** (3.9 or newer), from the ``pyKROGER`` folder of a clone of the
`pyKROGER repository <https://github.com/mikescarpulla/pyKROGER>`_::

    pip install -e .            # numpy, scipy, matplotlib
    pip install -e .[mat,test]  # also reads KROGER .mat files, and pytest

Run steps 1 to 3 from ``docs/gallery``, which holds the small helper
``docs_problems.py``.

**MATLAB** (or Octave), from a clone of the `KROGER repository
<https://github.com/mikescarpulla/KROGER>`_:

.. code-block:: matlab

    addpath('core')
    addpath('D3RP')
    addpath('Ga2O3')

**Thermochemistry.**  Chemical potentials of gases and condensed phases at
a temperature and pressure (Ga\ :sub:`2`\ O\ :sub:`3` in O\ :sub:`2` at
1 atm) come from Gibbs-energy functions such as ``G_O2_gv``.  They hold
copyrighted data and are not distributed: keep them in a folder
``G_thermo_local`` beside the repository (Python, or set
``PYKROGER_G_THERMO_DIR``) or on the MATLAB path.  The Python steps below
set the chemical potentials directly and do not need them.

1. Defect equilibrium
---------------------

The simplest problem: every defect and carrier in equilibrium at fixed
chemical potentials, at a list of temperatures.  It is what a crystal
holds after a long anneal in a given atmosphere.  Here O-rich Ga\ :sub:`2`\ O\ :sub:`3`:
:math:`\mu_\mathrm{O} = 0` and
:math:`2\mu_\mathrm{Ga} + 3\mu_\mathrm{O} = -10.22` eV.

.. code-block:: python

    import numpy as np
    from pykroger import EQ, FQ
    from docs_problems import ga2o3_problem, element_index

    T = np.arange(1500, 699, -100.0)                  # K, hottest first
    conditions, defects = ga2o3_problem(T, mu_O=0.0)   # O-rich Ga2O3
    eq = EQ(conditions, defects)
    print(eq.EFn)                     # Fermi level at each T (eV)
    print(np.shape(eq.defects))       # defect concentrations, T x defects (cm-3)

.. code-block:: matlab

    T = 1500:-100:700;
    [conditions, defects] = KROGER_Ga2O3_default_conditions(T);   % needs the G functions
    iGa = find(strcmp(cellstr(defects.element_names), 'Ga'));
    iO = find(strcmp(cellstr(defects.element_names), 'O'));
    conditions.muT_equilibrium(:, iO) = 0;
    conditions.muT_equilibrium(:, iGa) = -10.22/2;
    eq = KROGER.EQ(conditions, defects);
    disp(eq.EFn')

See the examples "Defect equilibrium" and "Chemical potential sweep".

2. Freeze it: the full quench
-----------------------------

A crystal measured at room temperature holds the defects it had at its
anneal temperature if it was cooled too fast for them to move.  The full
quench models that: each defect total stays at its anneal value and only
the charge states and carriers change.

.. code-block:: python

    fq = FQ(eq, conditions, defects)
    print(fq.EFn)                     # Fermi level at 300 K after quenching from each T

.. code-block:: matlab

    fq = KROGER.FQ(eq, conditions, defects);
    disp(fq.EFn')

3. Hold a total fixed
---------------------

Often you know a dopant's concentration, not its chemical potential.  Fix
the Sn content at 1e18 cm\ :sup:`-3` instead, and KROGER finds the
:math:`\mu_\mathrm{Sn}` that gives it.

.. code-block:: python

    iSn = element_index(defects, 'Sn')
    doped = conditions.copy()
    doped.fixed_conc_flag[iSn] = 1
    doped.fixed_conc_values[iSn] = 1e18
    doped.num_fixed_elements = 1
    doped.indices_of_fixed_elements = [iSn]
    sn = EQ(doped, defects)
    print(sn.mu[:, iSn])

.. code-block:: matlab

    iSn = find(strcmp(cellstr(defects.element_names), 'Sn'));
    doped = conditions;
    doped.fixed_conc_flag(iSn) = 1;
    doped.fixed_conc_values(iSn) = 1e18;
    doped.num_fixed_elements = 1;
    doped.indices_of_fixed_elements = iSn;
    sn = KROGER.EQ(doped, defects);
    disp(sn.mu(:, iSn)')

Defect totals are fixed the same way (``fixed_defects``); see "Fixed totals
and fixed defects".  For defects that keep moving while the crystal cools,
see the quenching examples.

4. A device in depth
--------------------

A device varies with depth, so its charges set an electric field through
Poisson's equation, and that field moves them.  This step runs a pn diode
of AB: 1 um p-type on 2 um n-type, ohmic contacts.  The run
starts from the steady state at 0 V, then steps to 1 V reverse bias.  Every
charge state, electron and hole drifts and diffuses in the field of
Poisson's equation.

.. code-block:: python

    from pykroger import D3RP1D_TD
    from pykroger.d3rp import hypothetical_ab

    conditions, defects, rxns = hypothetical_ab.setup()
    conditions.pop('thickness_um')
    conditions.layers = [dict(name='p', thickness_um=1.0, acceptor_density_cm3=1e17),
                         dict(name='n', thickness_um=2.0, donor_density_cm3=1e16)]
    conditions.EFs_ref = ['bulk', 'bulk']            # ohmic contacts
    conditions.bias_series_resistance_ohm = 0.0
    conditions.device_area_cm2 = 1.0
    conditions.steady_state = True                    # start from the steady state at t = 0
    conditions.bias_times_s = [0.0, 1e-9, 1e-6]
    conditions.bias_voltages_V = [0.0, -1.0, -1.0]    # step to 1 V reverse
    conditions.t_out = [1e-9, 1e-6]
    result = D3RP1D_TD(conditions, defects, rxns, accept_warnings=True)
    last = result.prof[-1]                            # the profile at the last output time
    print(last.x_um[0], last.psi[0], last.EC[0])

.. code-block:: matlab

    [conditions, defects, rxns] = D3RP_hypothetical_AB_setup();
    conditions = rmfield(conditions, 'thickness_um');
    conditions.layers = struct('name', {'p', 'n'}, 'thickness_um', {1, 2}, ...
                               'acceptor_density_cm3', {1e17, 0}, 'donor_density_cm3', {0, 1e16});
    conditions.EFs_ref = {'bulk', 'bulk'};
    conditions.bias_series_resistance_ohm = 0;
    conditions.device_area_cm2 = 1;
    conditions.steady_state = true;
    conditions.bias_times_s = [0, 1e-9, 1e-6];
    conditions.bias_voltages_V = [0, -1, -1];
    conditions.t_out = [1e-9, 1e-6];
    options.accept_warnings = true;
    result = KROGER.D3RP1D_TD(conditions, defects, rxns, [], [], options);
    last = result.prof(end);

The run prints its checks (Poisson residual, conservation, current
continuity and more); "Examining the results" explains them.

5. The same device from files
-----------------------------

Written as a script, a device is hard to share or repeat.  KROGER can
keep it as small files instead.  A problem file holds everything needed to
repeat a run: the layers, the
files of the material and databases, and the stages (the drive over time).
The material values move to a material file; the bias moves to a stage.

.. code-block:: python

    import os
    from pykroger import Struct
    from pykroger.io import save_defects, save_rxns
    from pykroger.d3rp.material_files import MATERIAL_FIELDS, material_from_conditions, save_material
    from pykroger.d3rp.problem import problem_from_conditions, save_problem, load_problem, run_problem_results

    folder = 'pn_diode'
    os.makedirs(folder)
    save_material(os.path.join(folder, 'AB.json'), material_from_conditions(conditions, 'AB', 'hypothetical AB'))
    save_defects(os.path.join(folder, 'defects.json'), defects)
    save_rxns(os.path.join(folder, 'rxns.json'), rxns)

    for field in MATERIAL_FIELDS:                     # now in AB.json
        conditions.pop(field, None)
    for field in ('t_out', 'bias_times_s', 'bias_voltages_V', 'steady_state', 'bias_series_resistance_ohm'):
        conditions.pop(field, None)                   # now in the stage
    for layer in conditions.layers:
        layer['material'] = 'AB'
    stage = Struct(name='reverse', output_times_s=[1e-9, 1e-6],
                   bias_times_s=[0.0, 1e-9, 1e-6], bias_voltages_V=[0.0, -1.0, -1.0],
                   steady_state=True, bias_series_resistance_ohm=0.0)
    problem = problem_from_conditions(conditions, [stage], 'defects.json', 'rxns.json', 'pn diode',
                                      material_files={'AB': 'AB.json'})
    save_problem(os.path.join(folder, 'problem.json'), problem)

    problem, folder = load_problem(os.path.join(folder, 'problem.json'))
    record = run_problem_results(problem, folder, os.path.join(folder, 'results.json'), accept_warnings=True)

.. code-block:: matlab

    folder = 'pn_diode';
    mkdir(folder);
    D3RP_material_save(fullfile(folder, 'AB.json'), D3RP_material_from_conditions(conditions, 'AB', 'hypothetical AB'));
    defects_db_save(fullfile(folder, 'defects.json'), defects, 'pn diode');
    rxns_save(fullfile(folder, 'rxns.json'), rxns, 'pn diode');

    fields = D3RP_material_fields();
    conditions = rmfield(conditions, intersect(fieldnames(conditions), fields.material));
    conditions = rmfield(conditions, {'t_out', 'bias_times_s', 'bias_voltages_V', 'steady_state', 'bias_series_resistance_ohm'});
    [conditions.layers.material] = deal('AB');
    stage = struct('name', 'reverse', 'output_times_s', [1e-9, 1e-6], 'bias_times_s', [0, 1e-9, 1e-6], ...
                   'bias_voltages_V', [0, -1, -1], 'steady_state', true, 'bias_series_resistance_ohm', 0);
    problem = D3RP_problem_from_conditions(conditions, stage, 'defects.json', 'rxns.json', 'pn diode', '', struct('AB', 'AB.json'));
    D3RP_problem_save(fullfile(folder, 'problem.json'), problem);

    [problem, folder] = D3RP_problem_load(fullfile(folder, 'problem.json'));
    options = struct('accept_warnings', true);
    record = D3RP_problem_run_results(problem, folder, fullfile(folder, 'results.json'), options);

``record`` holds complete copies of the problem, the materials, both
databases and every run; it is also saved as ``results.json``, never over
an existing file.

6. Change values in memory, and repeat a run
--------------------------------------------

Studies vary inputs to see what they change.  A sweep changes a value in
memory and runs again under the same name; no file is written.  A changed material is saved as a new file only when you
ask.  A saved record repeats its run with nothing else.

.. code-block:: python

    from pykroger.d3rp.material_files import load_material
    from pykroger.d3rp.problem import load_results

    materials = {'AB': load_material(os.path.join(folder, 'AB.json'))}
    runs = {}
    for eps_r in (8.0, 10.0, 12.0):
        materials['AB'].eps_r = eps_r
        runs[eps_r] = run_problem_results(problem, folder, accept_warnings=True, materials=materials)

    materials['AB'].name = 'AB, eps_r 12'
    save_material(os.path.join(folder, 'AB_eps12.json'), materials['AB'])

    old = load_results(os.path.join(folder, 'results.json'))
    again = run_problem_results(old.problem, folder, accept_warnings=True, materials=old.materials,
                                defects=old.defect_database, rxns=old.reaction_database)

.. code-block:: matlab

    options.materials = {D3RP_material_load(fullfile(folder, 'AB.json'))};
    eps_values = [8, 10, 12];
    for k = 1:numel(eps_values)
        options.materials{1}.eps_r = eps_values(k);
        run = D3RP_problem_run_results(problem, folder, '', options);
    end

    options.materials{1}.name = 'AB, eps_r 12';
    D3RP_material_save(fullfile(folder, 'AB_eps12.json'), options.materials{1});

    old = D3RP_results_load(fullfile(folder, 'results.json'));
    repeat = struct('accept_warnings', true, 'materials', {old.materials}, ...
                    'defects', old.defect_database, 'rxns', old.reaction_database);
    again = D3RP_problem_run_results(old.problem, folder, '', repeat);

Databases are varied the same way: pass ``defects`` and ``rxns`` in
memory, or let a layer name another database file
(``layers[k]['defect_database']``), so one material can be tried with two
databases.

Next
----

* A heterojunction of two materials, a database per layer and interface
  files: the 1D examples.
* What each file holds and how the files fit together: "Files and
  structures" and "Faces, contacts and interfaces".
* The kinds of problem and the solver for each: "Problem classes and
  solvers"; how the solvers work: "Under the hood".
