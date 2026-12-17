Getting started
===============

Install
-------

The Python version: from the ``pyKROGER_v2.0`` folder of a clone of the
`pyKROGER repository <https://github.com/mikescarpulla/pyKROGER>`_::

    pip install -e .            # numpy, scipy, matplotlib
    pip install -e .[mat,test]  # also mat-io (reads KROGER .mat files) and pytest

Python 3.9 or newer.  The tests run with ``pytest`` from the same folder.

The MATLAB version: clone the `KROGER repository
<https://github.com/mikescarpulla/KROGER>`_ and put its ``core`` folder
(with subfolders) and its ``D3RP`` folder on the MATLAB path; the examples
in its ``examples`` folder run from there.  It also runs in Octave.

Thermochemistry (the G functions)
---------------------------------

Calculations that need the chemical potentials of gases, liquids and solids
at a given temperature and pressure (for example Ga2O3 in O2 at 1 atm) use
Gibbs-energy functions such as ``G_O2_gv``.  They hold copyrighted
thermochemical data, so they are not distributed with pyKROGER: keep them in
a local folder named ``G_thermo_local`` beside the repository, or point the
``PYKROGER_G_THERMO_DIR`` environment variable at them (see the README).

The examples on this site do not need them: they set the chemical
potentials directly, between the limits where the host is stable.

Running the examples
--------------------

Every example page ends with a link to download its script.  Run it from
``docs/gallery`` (which holds the small helper ``docs_problems.py``)::

    cd docs/gallery
    python 01_equilibrium/plot_01_defect_equilibrium.py

The longer regression examples ``examples/E01 ...`` to ``E37`` in the
repository repeat KROGER's own checks; several of them need the G functions.

Building this site
------------------

::

    pip install -r docs/requirements.txt
    cd docs
    sphinx-build -b html . _build/html

The examples run during the build.  GitHub builds and publishes the site
from the ``main`` branch.
