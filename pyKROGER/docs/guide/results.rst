Examining the results
=====================

This page describes what a KROGER run returns and how to examine it.

A run produces far more than one number: concentrations of every charge
state at every depth and time, currents, fields and checks on its own
accuracy.  The sections below say where each quantity is, how to plot it,
how to tell whether the run can be trusted, and how a run is saved so that
it can be repeated.

Equilibrium and quench results
------------------------------

Equilibrium and full-quench runs (0D.EQ) give one state per temperature,
so their results are tables.  ``EQ`` and ``FQ`` return one row per
temperature: ``EFn`` and ``EFp``,
``n`` and ``p``, ``defects`` (temperatures by defects, cm\ :sup:`-3`),
``cs`` (by charge states), ``mu``, ``element_totals``, the formation
energies ``dG_defects`` and ``dG_cs``, and the balance errors
(``charge_bal_err``, ``element_bal_err``).  Names are in
``defects.defect_names`` and ``defects.cs_names``.

.. code-block:: python

    j = list(defects.defect_names).index('V_{GaI}')
    plt.semilogy(1000 / T, np.asarray(eq.defects)[:, j])

.. code-block:: matlab

    j = find(strcmp(cellstr(defects.defect_names), 'V_{GaI}'));
    semilogy(1000 ./ T, eq.defects(:, j))

``save_equilibrium_outputs`` and ``plot_outputs`` (``pykroger.outputs``;
MATLAB ``KROGER_Save_Full_Equilibrium_Outputs``,
``KROGER_Save_Full_Quench_Outputs``) write the standard tables and plots.
Sweeps over any number of inputs are run and plotted with the loop
calculation and its viewer (``pykroger.loops``; MATLAB
``KROGER_loop_calculation``, ``KROGER_loop_viewer``).

1D results
----------

A wafer or device run (1D) gives profiles in depth at each output time,
plus the currents through it.  ``D3RP1D`` and ``D3RP1D_TD`` return one
structure:

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Field
     - What it holds
   * - ``t``, ``names``, ``fam_names``
     - output times (s), species names (the columns of ``C``), defect
       family names (the columns of ``Cfam``)
   * - ``prof[k]``
     - the profile at output time k: ``x_um``, ``depth_um``, ``C`` (nodes
       by species, cm\ :sup:`-3`), ``Cfam``, ``psi``, ``EC``, ``EV``,
       ``EFn``, ``EFp``, ``EF_carriers``, ``mu``, and at the cell faces
       ``x_face_um``, ``flux``, ``J_species``, ``J_displacement``,
       ``J_total``
   * - ``currents``
     - at every time step: ``t``, ``V_applied``, ``V_device``,
       ``J_total``, ``I_total_A``, the species currents at both faces,
       ``continuity_error``
   * - ``areal_fam``, ``element_totals``
     - depth-integrated family totals and element totals against time
   * - ``Q_bulk``, ``sigma_L``, ``sigma_R``, ``Q_total``
     - charge in the wafer and on the faces
   * - ``steady_state``
     - how the steady state was found (1D.SS)
   * - ``checks``
     - the pass/fail table (below)
   * - ``nsteps``, ``nrejected``, ``nfailed``, ``step_stats``, ``wall_time``
     - solver statistics

A band diagram and a species at the last output time, and the current
against time:

.. code-block:: python

    last = result.prof[-1]
    electrons = list(result.names).index('e^{-}')
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12, 3.5))
    ax1.plot(last.x_um, last.EC, last.x_um, last.EV, last.x_um, last.EFn, last.x_um, last.EFp)
    ax2.semilogy(last.x_um, last.C[:, electrons])
    ax3.plot(result.currents.t, result.currents.J_total)

.. code-block:: matlab

    last = result.prof(end);
    electrons = find(strcmp(result.names, 'e^{-}'));
    subplot(1, 3, 1)
    plot(last.x_um, [last.EC(:), last.EV(:), last.EFn(:), last.EFp(:)])
    subplot(1, 3, 2)
    semilogy(last.x_um, last.C(:, electrons))
    subplot(1, 3, 3)
    plot(result.currents.t, result.currents.J_total)

``pykroger.d3rp.plots.plot_results(result, defects, conditions)`` draws the
standard set (band diagram, families, carriers, totals against time, local
chemical potentials), and ``plot_interface_states(result)`` the charge of
interface states.  In MATLAB, ``D3RP_results_viewer(result, conditions,
defects, rxns)`` opens a window that plots every quantity against depth at
one or all output times, recomputes the reaction rates, and saves images
and videos.  Both versions also have a window for each solver
(``KROGER_gui``; ``python -m pykroger.gui``).

The checks
-----------

A run that converged can still be wrong, if an input was inconsistent or
a step was too long.  So every 1D run tests its own answer and prints and
stores a table of checks, each with a name, a
status (pass, fail, info, not checked), a value, its tolerance and a note:

.. code-block:: python

    for check in result.checks:
        print(check.name, check.status, check.value, check.tolerance)

.. code-block:: matlab

    for k = 1:numel(result.checks)
        disp({result.checks(k).name, result.checks(k).status, result.checks(k).value, result.checks(k).tolerance})
    end

What a failure means:

* **Poisson residual, charge balance, conservation, contact conditions**:
  the solution itself is wrong; look for a warning the checker gave
  before the run.
* **Current continuity, face current gap**: currents below about
  1e-10 A cm\ :sup:`-2` are not resolved (they are the small difference
  of large drift and diffusion fluxes).
* **Step rejections, Newton failures, positivity retries**: the run was
  hard for the time stepper; a smaller ``solver.dt_max`` usually helps.
  Where the time step collapses on Newton failures, the equations may jump
  at the solution: tunneled electrons are placed at the last exit from the
  barrier, and that exit jumps when a second hump of the barrier (a pile
  of mobile charge at the contact) touches their energy.  Newton then
  cycles about 1e-3 around the jump, far inside the time step's own
  tolerance but above ``solver.newton_tol`` (1e-8).  The smooth exit,
  ``schottky_tunneling_exit_spread = 1`` in the conditions (off by
  default), spreads each energy's electrons over the last part of the
  barrier so the exit moves continuously, and removes the jump.  Setting
  ``solver.newton_floor`` (default 1e-5: a stalled update below it is
  accepted) to about 1e-3 also lets such steps through, but an accepted
  step is then converged only to that floor, so look at the element
  conservation check of such a run.
* **Detailed balance** (info): how far the last state is from
  equilibrium, judged only when equilibrium is expected.

``check_solution(result, conditions, defects, rxns)`` (MATLAB
``D3RP_solution_check``) checks a saved result again.

The results record
------------------

A result is only useful later if you know exactly what produced it, even
after the input files change.  ``run_problem_results`` (MATLAB
``D3RP_problem_run_results``) therefore returns one record, format ``KROGER D3RP results 1``, with complete copies of
everything the run used: ``problem``, ``materials``, ``interfaces``,
``defect_database``, ``reaction_database`` and ``runs``, one per run, each
with its ``result`` and ``conditions``.  Given a file name it also saves
the record as one JSON file, never over an existing file unless asked.  A
later change in memory does not change a record, so it is the full account
of what was run.  ``load_results`` (MATLAB ``D3RP_results_load``) reads it
back, and its parts repeat the run (quick start, step 6).

Under self-heating, ``self_heating_history(results)`` gives the wafer
temperature and the power against time.
