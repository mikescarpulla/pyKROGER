MATLAB and Python
=================

This page lists how the MATLAB and Python versions of KROGER correspond,
so that code and examples written for one can be read in the other.

KROGER has a MATLAB version (the `KROGER repository
<https://github.com/mikescarpulla/KROGER>`_, which also runs in Octave) and a
Python version (the ``pykroger`` package in the `pyKROGER repository
<https://github.com/mikescarpulla/pyKROGER>`_).  The two take the same
inputs and give the same results to round-off: the Python tests compare
against the MATLAB functions run in MATLAB or Octave.  The names map one to
one:

.. list-table::
   :header-rows: 1

   * - Python (``pykroger``)
     - MATLAB
   * - ``pykroger.EQ(conditions, defects)``
     - ``KROGER.EQ(conditions, defects)``
   * - ``pykroger.FQ(equilibrium, conditions, defects)``
     - ``KROGER.FQ(equilibrium, conditions, defects)``
   * - ``pykroger.solve(name, ...)``
     - ``KROGER.solve(name, ...)``
   * - ``pykroger.D3RP1D_TD(...)``
     - ``KROGER.D3RP1D_TD(...)``
   * - ``pykroger.materials.ga2o3.default_conditions(T)``
     - ``KROGER_Ga2O3_default_conditions(T)``
   * - ``pykroger.load_defects('file.json')``
     - ``defects_db_load('file.json')`` (also .mat and .xlsx)

Two differences to keep in mind when moving an example across:

* **Indexing.**  Python arrays count from 0, MATLAB from 1.  Index fields
  stored in the JSON databases and reaction files (``cs_indices_lo``,
  ``cs_ID``, reaction reactants) are 1-based in both codes, because both
  read the same files; arrays you index in your own script follow the
  language.
* **Structures.**  ``conditions`` and ``defects`` are MATLAB structs and
  Python ``pykroger.Struct`` objects, which take both ``c.field`` and
  ``c['field']``.  Copy with ``c.copy()`` in Python (MATLAB copies on
  assignment).

The first example on this site, in MATLAB::

    T = (2100:-100:500)';
    [conditions, defects] = KROGER_Ga2O3_default_conditions(T);   % needs the G functions
    eq = KROGER.EQ(conditions, defects);
    semilogy(1000 ./ T, eq.defects)

Every regression example in the KROGER repository (``examples/E01 ...``)
has a Python twin with the same number in ``pyKROGER/examples``.

Building this site
------------------

This site is built from the ``docs`` folder of pyKROGER, and its examples
are run while it is built, so every plot comes from the current code.

::

    pip install -r docs/requirements.txt
    cd docs
    sphinx-build -b html . _build/html

The examples and benchmarks run during the build.  GitHub builds and
publishes the site from the ``main`` branch of pyKROGER.
