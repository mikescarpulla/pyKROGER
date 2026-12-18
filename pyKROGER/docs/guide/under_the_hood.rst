Under the hood
==============

How KROGER solves each kind of problem: which solver runs, what its
unknowns are, and the strategies that keep it converging.  The MATLAB and
Python versions use the same algorithms and agree to round-off.

The eight solvers
-----------------

Every problem is a uniform crystal (0D) or a wafer in depth (1D), solved
for equilibrium (EQ), a steady state (SS), a transient under constant drive
(TR) or a drive that changes in time (TD).

.. list-table::
   :header-rows: 1
   :widths: 10 24 66

   * - Name
     - Engine
     - What it solves
   * - 0D.EQ
     - ``EQ`` (then ``FQ``)
     - defect equilibrium at each temperature; the full quench
   * - 0D.SS
     - ``qfl_steady_state``
     - charge states at fixed quasi-Fermi levels
   * - 0D.TR
     - ``DK``
     - kinetics at one temperature under constant generation
   * - 0D.TD
     - ``DK`` or ``SQ``
     - kinetics with a temperature history, timed generation or light;
       ``SQ`` for sequential quenching
   * - 1D.EQ
     - not built yet
     - the wafer in equilibrium
   * - 1D.SS
     - ``D3RP1D_TD``
     - the steady state under the drive at t = 0 (``steady_state``)
   * - 1D.TR
     - ``D3RP1D`` or ``D3RP1D_TD``
     - drift, diffusion, reaction and Poisson's equation under constant
       drive (an anneal, or constant bias and light)
   * - 1D.TD
     - ``D3RP1D_TD``
     - bias, light or generation that change in time

``solver_choice(conditions)`` names the solver that fits the conditions;
``solve(name, ...)`` checks that the conditions fit the name and runs the
engine, so its result is the engine's own (MATLAB ``KROGER.solve``).  See
the example "Choosing a solver, and chaining runs".

Equilibrium (EQ) and the full quench (FQ)
-----------------------------------------

**At fixed chemical potentials** the only unknown is the Fermi level.  The
charge balance Q(E\ :sub:`F`) is strictly decreasing, so it has one root.
KROGER solves ln(positive charge) - ln(negative charge) = 0, which is
nearly linear in E\ :sub:`F`, by Newton steps inside a bracket; a step that
leaves the bracket is replaced by bisection.  This converges from any start
in 3 to 10 evaluations per temperature (``EF_solver_flag =
'bracketed_newton'``, the default).

**At fixed totals** (an element total, a host composition such as
[O] - 1.5 [Ga], or a fixed defect) the unknowns are E\ :sub:`F` and the
chemical potentials along the constraint directions.  The residuals are
again log-balances.  They are the gradient of a convex potential, so the
solution is unique, and damped Newton with an Armijo line search on that
potential converges in 3 to 8 iterations (``search_method_flag =
'Newton'``, the default).  If Newton has not converged, a nested bisection
on E\ :sub:`F` takes over.  Before solving, a small linear program checks
that the targets can be reached at all, so an impossible target stops with
a message instead of a failed search.  Each temperature starts from the
solution at the one before.

**The full quench** keeps every defect total from the anneal temperature
and finds the charge states and E\ :sub:`F` at the quench temperature with
the same bracketed solver.

Kinetics in 0D (DK, SQ) and the 0D steady state
-----------------------------------------------

``DK`` integrates the reaction network of one uniform crystal in time:
capture and emission, complexes, Frenkel pairs, generation, light, and
diffusion to sinks written as reactions.  Every process conserves charge,
so neutrality holds without a separate equation.  Each step is backward
Euler in the logarithms of the concentrations, solved by Newton with
residuals scaled by each species' turnover and a backtracking line search.
The step adapts so that no relevant ln c changes by more than
``DK_dlnc_max`` and T by more than ``DK_dT_max``, and it stops at every
switch time of the sources.  ``SQ`` is the same problem for a crystal
cooling from equilibrium.

``qfl_steady_state`` holds the band carriers at given quasi-Fermi levels
and solves the charge states of every defect.  Each balance is written as
ln(inflow) - ln(outflow), so Newton converges in 4 to 8 iterations even
when charge states span hundreds of decades.

The 1D solver (D3RP1D, D3RP1D_TD)
---------------------------------

**Unknowns.**  At every node, the potential :math:`\psi/kT` and, for every
species, :math:`w = \ln(c + c_0)`.  The shifted logarithm keeps every
concentration positive across 40 decades and stays well behaved for trace
species (:math:`c_0` = ``solver.c_shift``, 1e3 cm\ :sup:`-3`).  Electrons,
holes, self-trapped holes and every defect charge state are species alike.

**Fluxes.**  Finite volumes with Scharfetter-Gummel fluxes: each species
moves down the gradient of its electrochemical potential, so drift and
diffusion are one term, and every element is conserved exactly by
construction.  Reverse reaction rates come from detailed balance, so
equilibrium is an exact solution of the discrete equations.

**Coupling.**  Poisson's equation and all continuity equations are solved
together by Newton's method with the analytic Jacobian.  The Jacobian is
badly conditioned (fast reactions beside slow transport), so its rows are
scaled before a banded LU factorization in node-major order.  Chord
iterations reuse the factorization while they contract; a step that would
need clipping gets a fresh Jacobian instead, and a chord iteration that
does not converge is retried once with full Newton before the time step
is cut.

**Time stepping.**  Variable-step BDF2 with a predictor-corrector estimate
of the local error on ln c and :math:`\psi/kT`, held under
``solver.rtol`` (default 1e-3).  BDF1 is used after mesh changes, after
repeated failures, and where BDF2 would make a concentration negative.
Output times are hit exactly.  ``solver.current_step_control`` adds the
total current to the error control.  The global error of a decay followed
over many time constants is about 2 % at the default rtol; 2e-4 brings it
under 1 %.

**Mesh.**  Geometric refinement toward each face and each layer boundary
(a first cell of 0.5 nm resolves the Debye length) up to ``mesh_hmax_um``
in the interior.

**Layers.**  Band offsets, and the differences between layers'
databases, enter as position-dependent shifts of each species' standard
energy, so every node keeps detailed balance with its own bands and
values.  An abrupt band step is taken over the first cell past the
boundary, or by thermionic emission over it when switched on.

The steady state (1D.SS)
------------------------

With ``steady_state`` the run first finds the steady state under the drive
at t = 0.  The conserved combinations of species (the left null space of
the stoichiometry: one law per node for immobile species, one over the
wafer for mobile species that cannot leave) are held at their start
values.  The solver tries, in order:

1. Newton at the full drive;
2. continuation in the drive, from zero to full;
3. a pseudo-transient: time integration with a 1 s bias ramp, out to
   1e12 s, then a Newton polish.

``result.steady_state`` says which one worked (``solver.steady_state_method``
forces one).  Electronic interface states are unknowns of the steady
equations, so Newton solves them directly.

Stages, temperature changes and self-heating
--------------------------------------------

A problem runs its stages in order, each from the end of the last.  A
stage whose temperature changes runs as consecutive pieces at one
temperature each, short enough that T moves by at most
``T_anneal_dT_max_K``, with the drive tables cut to each piece.

With self-heating the wafer temperature is updated between pieces, outside
the Newton iteration.  Each piece is long enough for :math:`T_w` to change
by about ``self_heating_dT_max_K``; it runs at the mean of :math:`T_w` at
its start and its predicted end, and the heat balance is then integrated
exactly over it.  A piece that changed :math:`T_w` by more than 1.5 times
that is run again at half the length.  The electrical power counts all
of :math:`AJV` as heat, which is exact in a steady state.

Checks before and after every run
---------------------------------

**Before**, the problem checker reads the conditions and returns errors
(the run stops, with every problem and its fix in one message), warnings
(printed; the run asks whether to go on, or goes on with
``accept_warnings``) and notes.  It catches missing or conflicting inputs,
wrong signs and orders, a barrier outside the gap, an unbalanced interface
reaction, interface files whose materials are not those of the layers, and
more.

**After**, every run stores a pass/fail table in ``result.checks``:
Poisson residual, charge balance, element and charge conservation, current
continuity, the external circuit, contact conditions, positive
concentrations, site occupancy, detailed balance, quasi-Fermi levels,
output times and the step statistics.  A failed check is a warning; the
run is never stopped.  "Examining the results" shows how to read it.
