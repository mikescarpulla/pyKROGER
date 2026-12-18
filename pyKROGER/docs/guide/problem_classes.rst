Problem classes and solvers
===========================

This page sorts the defect problems that KROGER solves into classes and
names the solver that handles each class.

Why the problems are classed
----------------------------

A defect calculation can ask very different questions of the same crystal:
which defects form at 1000 °C, what survives a quench, how a trap empties
after a light pulse, or how ions drift in a biased diode.  These questions
differ in two ways that decide how they must be solved: whether time
matters, and whether the crystal varies in space.  Each combination leads
to a different kind of mathematics, and each kind needs its own numerical
method.  KROGER therefore has one solver for each class, under a common
name, so that you can say what kind of problem you have and let the
program check that your inputs describe it.

The four classes
----------------

The first question is how the problem involves time.

**Equilibrium.**  Nothing depends on time.  Every defect, dopant and
carrier is in full thermochemical equilibrium with the imposed conditions
(temperature and chemical potentials).  Constrained equilibria belong here
too: a *full quench*, where the total of every defect is frozen at the
anneal temperature and only charge states and the Fermi level adjust at a
lower temperature, and problems with a *fixed composition*, where element
totals, the host stoichiometry or a dopant concentration are held fixed
instead of a chemical potential.

**Non-equilibrium steady state.**  Nothing depends on time, but the system
is driven by a constant source of species or power (a bias, steady
illumination, a steady particle beam), so it settles into a state with
steady currents and reaction rates rather than equilibrium.

**Transient under constant conditions.**  The conditions are constant for
t > 0, but the initial concentrations are not in balance with them, for
example a crystal quenched from a high temperature and then held, or a
diode whose bias has just been switched.  The system approaches
equilibrium, or a steady state if a constant source drives it.

**Fully time-dependent conditions.**  The imposed conditions themselves
change in time: temperature, illumination, defect generation by
radiation, chemical potentials, or the voltage between the two faces.

How space enters
----------------

The second question is whether the crystal varies with position.

**0D** is a uniform crystal.  Charge neutrality holds everywhere; it is the
0D form of Poisson's equation.

**1D** is a wafer or device that varies with depth x.  Defects and carriers
are charged, so their distribution sets the electric field through
Poisson's equation, and the field in turn moves them.  Every 1D problem
therefore contains a differential equation in x.

The resulting mathematics
-------------------------

Crossing the two questions gives the kind of equation to solve:

* **0D without time** (equilibrium and steady state): a system of
  nonlinear algebraic equations (the charge balance and the mass-action
  or rate balances), solved by root finding with Newton's method.
* **0D with time**: a system of ordinary differential equations (ODEs) in
  t, one for each species, coupled by the reactions.
* **1D without time**: ODEs in x, from Poisson's equation and the steady
  continuity equations, with conditions at the two faces.
* **1D with time**: partial differential equations (PDEs) in t and x, in
  which species are transported by drift and diffusion while they react.

Root-finding problems are solved by iteration (Newton's method with
safeguards).  The ODEs and PDEs need integrators built for stiff systems,
because reactions can be many orders of magnitude faster than transport.
"Under the hood" describes each method.

The solvers on that grid
------------------------

Each solver is named by its dimension and class: ``0D`` or ``1D``, then
``EQ`` (equilibrium), ``SS`` (steady state), ``TR`` (transient under
constant conditions) or ``TD`` (time-dependent conditions).  The engine is
the function that does the work.

.. list-table::
   :header-rows: 1
   :stub-columns: 1
   :widths: 8 23 23 23 23

   * -
     - Equilibrium (incl. full quench, fixed composition)
     - Non-equilibrium steady state
     - Transient, constant conditions
     - Time-dependent conditions
   * - 0D
     - **0D.EQ**: ``EQ``, then ``FQ`` for the full quench.  Root finding.
     - **0D.SS**: ``qfl_steady_state``, charge states at fixed
       quasi-Fermi levels.  Root finding.
     - **0D.TR**: ``DK`` at one temperature with constant generation.
       ODEs in t.
     - **0D.TD**: ``DK`` with a temperature history or timed generation
       and light; ``SQ`` for sequential quenching on cooling.  ODEs in t.
   * - 1D
     - **1D.EQ**: not built yet.  A 1D.SS run with no bias, light or
       generation reaches the same state.  ODEs in x.
     - **1D.SS**: ``D3RP1D_TD`` with ``steady_state``.  ODEs in x.
     - **1D.TR**: ``D3RP1D`` (an anneal) or ``D3RP1D_TD`` (constant bias
       and light).  PDEs in t and x.
     - **1D.TD**: ``D3RP1D_TD`` with bias, light or generation tables, and
       temperature through stages.  PDEs in t and x.

D3RP, in the engine names, stands for drift, diffusion, defect reactions
and Poisson's equation, the four pieces of physics that the 1D engines
solve together.  The 0D engines solve the same reactions without
transport.

Choosing and running a solver
-----------------------------

You rarely need to pick the engine yourself.  ``solver_choice(conditions)``
reads which fields the conditions hold (an equilibrium temperature, a time
grid, a bias table, ``steady_state``) and returns the name, the engine and
the reason.  ``solve(name, conditions, defects, rxns)`` checks that the
conditions describe the class you named, stops with an explanation if they
do not, and runs the engine; ``name = 'auto'`` uses the choice.  The result
is the engine's own result.  In MATLAB the same functions are
``KROGER.solver_choice`` and ``KROGER.solve``.

Chaining problems
-----------------

Real histories mix classes: an anneal, then a quench, then a bias step.
Each run can start from the state that another one ended with, by passing
that result as ``start``; the new run reads its own conditions, so the
drive, times and temperature are set fresh for each step.  In 0D the same
is done with ``DK_init = 'user'`` and ``DK_init_c``.  The example
"Choosing a solver, and chaining runs" chains 1D.TR, 1D.TD and 1D.SS on one
device and shows that the transient ends where the steady state says it
should.
