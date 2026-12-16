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
