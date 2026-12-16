pyKROGER
========

pyKROGER computes point-defect and carrier concentrations in semiconductors,
from full thermodynamic equilibrium to time-dependent drift, diffusion and
reaction in devices.  It is the Python version of `KROGER
<https://github.com/mikescarpulla/KROGER>`_, the MATLAB program of Mike
Scarpulla's group at the University of Utah, and gives the same results to
round-off on the same inputs.

The documentation follows the order in which the calculations build on each
other:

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

.. toctree::
   :maxdepth: 2
   :caption: Using pyKROGER

   guide/getting_started
   guide/problem
   guide/interfaces
   guide/matlab

.. toctree::
   :maxdepth: 2
   :caption: Examples

   examples/index

.. toctree::
   :maxdepth: 1
   :caption: Reference

   guide/references
