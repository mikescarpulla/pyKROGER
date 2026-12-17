:html_theme.sidebar_secondary.remove:

KROGER
======

.. raw:: html

   <div class="kroger-hero">
     <p class="kroger-tagline">Point defects and carriers in semiconductors, from equilibrium to devices</p>
     <p>KROGER computes the concentrations of point defects, dopants and
     carriers from defect formation energies and thermochemistry: full and
     constrained equilibrium, what survives quenching, defect reactions in
     time, and drift, diffusion and reaction in wafers and devices.</p>
     <p>It is one program in two versions. The MATLAB version and the Python
     version (the <code>pykroger</code> package) take the same inputs and give
     the same results to round-off. The examples on this site are in Python,
     and the MATLAB page lists the matching MATLAB names.</p>
     <div class="kroger-versions">
       <a class="kroger-pill solid" href="guide/getting_started.html">Get started</a>
       <a class="kroger-pill" href="https://github.com/mikescarpulla/KROGER">MATLAB version</a>
       <a class="kroger-pill" href="https://github.com/mikescarpulla/pyKROGER">Python version</a>
     </div>
   </div>

   <div class="kroger-cards">
     <a class="kroger-card" href="guide/getting_started.html">
       <span class="kroger-card-title">Getting started</span>
       <span class="kroger-card-text">Install the Python version and run a first calculation.</span>
     </a>
     <a class="kroger-card" href="guide/problem.html">
       <span class="kroger-card-title">How a problem is set up</span>
       <span class="kroger-card-text">The defect database, the reactions and the conditions that every solver reads.</span>
     </a>
     <a class="kroger-card" href="examples/index.html">
       <span class="kroger-card-title">Examples</span>
       <span class="kroger-card-text">Runnable examples with plots, from equilibrium to device benchmarks.</span>
     </a>
     <a class="kroger-card" href="guide/matlab.html">
       <span class="kroger-card-title">KROGER in MATLAB</span>
       <span class="kroger-card-text">The MATLAB names of the same functions, fields and examples.</span>
     </a>
     <a class="kroger-card" href="guide/interfaces.html">
       <span class="kroger-card-title">Interfaces and contacts</span>
       <span class="kroger-card-text">How carriers and defects cross faces, contacts and layer boundaries.</span>
     </a>
     <a class="kroger-card" href="guide/references.html">
       <span class="kroger-card-title">References</span>
       <span class="kroger-card-text">The sources of the data and the published benchmarks.</span>
     </a>
   </div>

What the documentation covers
-----------------------------

The pages follow the order in which the calculations build on each other:

.. rst-class:: kroger-path

1. **Equilibrium**: defects and carriers at fixed chemical potentials; fixed
   dopant or defect totals; a fixed host composition and the uniqueness of
   its solution.
2. **Quenching and kinetics**: what survives cooling; diffusion to sinks
   and sources; reactions that make mobile complexes; Frenkel, Schottky and
   antisite pairs.
3. **D3RP in 0D**: defect reactions with carriers out of equilibrium, at
   fixed quasi-Fermi levels and in time.
4. **D3RP in 1D**: drift, diffusion, reaction and Poisson's equation in
   depth.
5. **Device benchmarks**: pn junctions and Schottky barriers against
   published results (MOS capacitors need insulator layers, which are not
   built yet).
6. **Defect reaction and migration benchmarks** from the literature.
7. **The eight solvers**, alone and chained.
8. **Interfaces and contacts**: how carriers and defects cross them.
9. **Generation**: photons and particles making electron-hole pairs and
   defect pairs.

KROGER is developed by Mike Scarpulla's group at the University of Utah.

.. toctree::
   :maxdepth: 2
   :caption: Using KROGER
   :hidden:

   guide/getting_started
   guide/problem
   guide/interfaces
   guide/matlab

.. toctree::
   :maxdepth: 2
   :caption: Examples
   :hidden:

   examples/index

.. toctree::
   :maxdepth: 1
   :caption: Reference
   :hidden:

   guide/references
