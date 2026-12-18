Under the hood
==============

This page describes the numerical methods that KROGER uses to solve each
class of problem.

Defect problems are hard numerically for three reasons: concentrations
span 40 orders of magnitude, reactions can be far faster than transport,
and charge couples every species to every other.  A method that works for
one class of problem fails for another, so each class on the page
"Problem classes and solvers" has its own method.  The sections below
follow those classes: root finding for equilibrium and the 0D steady
state, stiff ODEs in time for a uniform crystal, and the discretized
equations in depth for wafers and devices.  The MATLAB and Python versions
use the same algorithms and agree to round-off.

Root finding: equilibrium (0D.EQ) and the full quench
------------------------------------------------------

Equilibrium in a uniform crystal is a set of nonlinear algebraic
equations: mass action for every defect, and charge neutrality.  The
methods below turn it into a search with one solution and guaranteed
convergence.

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

ODEs in time: kinetics of a uniform crystal (0D.TR, 0D.TD) and 0D.SS
--------------------------------------------------------------------

Out of equilibrium, a uniform crystal is described by one rate equation
per species.  The equations are stiff: capture of a carrier can take
nanoseconds while a defect anneals over hours, so an explicit integrator
would need impossibly small steps.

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

The 0D steady state is again root finding.  ``qfl_steady_state`` holds the band carriers at given quasi-Fermi levels
and solves the charge states of every defect.  Each balance is written as
ln(inflow) - ln(outflow), so Newton converges in 4 to 8 iterations even
when charge states span hundreds of decades.

PDEs in time and depth: the 1D solver (1D.TR, 1D.TD)
----------------------------------------------------

A wafer or device needs Poisson's equation and a continuity equation for
every species, with drift, diffusion and reactions.  These are discretized
in depth and integrated in time by one fully coupled method, described
here part by part.  The steady-state solver below uses the same
discretization.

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

ODEs in depth: the 1D steady state (1D.SS)
------------------------------------------

Without time, the 1D equations become a boundary-value problem in x.
Newton's method on the discretized equations solves it directly, but
needs a start close to the answer, so the solver falls back on more robust
routes when Newton fails.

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
forces one).  Electronic interface states and the sheet species of
interface reactions are unknowns of the steady equations, with the totals
they conserve held (each energy bin of states, the occupants of each site),
so Newton solves them directly.

Stages, temperature changes and self-heating
--------------------------------------------

A temperature that changes in time, either imposed or from the device's
own heating, enters the 1D solver from outside its Newton iteration, so
that each piece of the run is at one temperature.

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

A solver can converge to the wrong problem if the inputs are wrong, or to
an inaccurate answer if it took too long a step.  Every device run is
therefore checked twice.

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
