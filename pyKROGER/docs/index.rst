:html_theme.sidebar_secondary.remove:

KROGER
======

.. raw:: html

   <div class="kroger-hero">
     <p class="kroger-tagline">Point defects and carriers in semiconductors, from equilibrium to devices</p>
     <p>KROGER computes how many point defects, dopants, electrons and holes a
     semiconductor holds, starting from defect formation energies and
     thermochemistry, and follows them as they react, move and carry current.
     It is one program in two versions, MATLAB and Python, which read the
     same files and give the same results to round-off.</p>
     <div class="kroger-versions">
       <a class="kroger-pill solid" href="guide/tutorial.html">Quick start</a>
       <a class="kroger-pill" href="https://github.com/mikescarpulla/KROGER">MATLAB version</a>
       <a class="kroger-pill" href="https://github.com/mikescarpulla/pyKROGER">Python version</a>
     </div>
   </div>

   <div class="kroger-cards">
     <a class="kroger-card" href="examples/index.html">
       <span class="kroger-card-title">Examples</span>
       <span class="kroger-card-text">What KROGER can do, from one equilibrium to a heterostructure device.</span>
     </a>
     <a class="kroger-card" href="guide/tutorial.html">
       <span class="kroger-card-title">Quick start</span>
       <span class="kroger-card-text">Six steps from a first calculation to a device built from files.</span>
     </a>
     <a class="kroger-card" href="guide/files.html">
       <span class="kroger-card-title">Files and structures</span>
       <span class="kroger-card-text">The inputs, the file of each, and how they make a problem.</span>
     </a>
     <a class="kroger-card" href="guide/problem_classes.html">
       <span class="kroger-card-title">Problem classes and solvers</span>
       <span class="kroger-card-text">The kinds of problem KROGER solves, and the numerical method for each.</span>
     </a>
     <a class="kroger-card" href="guide/results.html">
       <span class="kroger-card-title">Examining the results</span>
       <span class="kroger-card-text">What a run returns, the checks, and the results record.</span>
     </a>
     <a class="kroger-card" href="benchmarks/index.html">
       <span class="kroger-card-title">Benchmarks</span>
       <span class="kroger-card-text">Against closed-form answers and published results.</span>
     </a>
   </div>

What KROGER does
----------------

.. rst-class:: kroger-path

1. **Equilibrium.**  Every defect charge state and carrier at fixed
   chemical potentials, or with fixed element totals, fixed defects or a
   fixed host composition, over a range of temperatures.
2. **Quenching.**  What survives cooling: frozen totals (the full quench),
   or defects that keep reacting and diffusing to sinks as the crystal
   cools.
3. **Kinetics in a uniform crystal.**  Capture and emission, complexes,
   Frenkel pairs, light and particle generation, followed in time or held
   at fixed quasi-Fermi levels.
4. **Wafers and devices in depth.**  Drift, diffusion, reactions and
   Poisson's equation for every species at once: anneals, pn and Schottky
   diodes, MOS capacitors, heterostructures of several materials, with
   their own defect databases, interface states and dipoles, and contacts
   with thermionic emission and tunneling.
5. **Benchmarks.**  Each solver checked against closed-form answers and
   published results.

Each calculation is a few structures (the defect database, the reactions
and the conditions), and a device can be kept as small files: materials,
interfaces, databases and a problem file that names them.  Values can be
changed in memory and run again without writing files, and every device
run can be saved with complete copies of what it used.

KROGER is developed by Mike Scarpulla's group at the University of Utah.

.. toctree::
   :maxdepth: 2
   :caption: Examples
   :hidden:

   examples/index

.. toctree::
   :maxdepth: 2
   :caption: Using KROGER
   :hidden:

   guide/tutorial
   guide/files
   guide/doped_import
   guide/defect_program_import
   guide/dasp_import
   guide/neb_import
   guide/interfaces
   guide/problem_classes
   guide/under_the_hood
   guide/results

.. toctree::
   :maxdepth: 2
   :caption: Benchmarks
   :hidden:

   benchmarks/index

.. toctree::
   :maxdepth: 1
   :caption: Reference
   :hidden:

   guide/matlab
   guide/references
