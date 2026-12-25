"""Converting DASP output (Defect and Dopant ab-initio Simulation Package, Shiyou Chen's group) into KROGER files.

    read = read_dasp('CdTe_run')                   # the DASP run folder (or its ddc/DefectParams.txt)
    recipe = default_recipe(read)                  # every automatic choice
    recipe['defects']['V_{Cd}']['D0_cm2_s'] = 1e-3 # ... the user's inputs
    defects, material, log, extract = build(read, recipe)

The window pykroger.gui.dasp_window (python -m pykroger.gui.dasp) asks for
every input DASP does not give.  ``python -m pykroger.dasp_import recipe.json
[folder]`` rebuilds the files of a saved recipe.  The read module says what
DASP gives; the convert module says how it maps onto KROGER (through the
doped converter's machinery, pykroger.doped_import.convert).
"""

from .convert import (build, check_against_dasp, check_summary, consistency, default_recipe,  # noqa: F401
                      fit_point_pairs, interpret_name, load_recipe, save_recipe, set_interpretation, to_extract,
                      update)
from .read import load_dasp_read, read_any, read_dasp, save_dasp_read  # noqa: F401
