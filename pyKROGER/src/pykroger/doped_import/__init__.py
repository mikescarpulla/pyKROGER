"""Converting doped output (Kavanagh et al., https://github.com/SMTG-Bham/doped) into KROGER files.

    extract = read_doped('CdTe_thermo.json.gz')    # needs doped; plain dict
    recipe = default_recipe(extract)               # every automatic choice
    recipe['defects']['V_{Cd}']['D0_cm2_s'] = 1e-3 # ... the user's inputs
    defects, material, log = build(extract, recipe)

The window pykroger.gui.doped_window (python -m pykroger.gui.doped) asks for
every input doped does not give.  ``python -m pykroger.doped_import recipe.json
[folder]`` rebuilds the files of a saved recipe.  The extract module says what
doped gives; the convert module says how it maps onto KROGER.
"""

from .convert import (build, check_against_doped, check_summary, complex_binding_energies,  # noqa: F401
                      complex_candidates, default_recipe, load_recipe, lowest_constituent_pairs, save_recipe,
                      sync_recipe)
from .extract import load_extract, read_any, read_doped, save_extract  # noqa: F401
