"""python -m pykroger.defect_import recipe.json [folder]: rebuilds the KROGER files of a saved recipe.

The recipe (format "KROGER defect import recipe 1", saved by the converter window) names its extract, which is
read from the recipe's folder; neither needs the program that made the original files.
"""

import os
import sys

from ..d3rp.material_files import save_material
from ..io import save_defects
from . import common


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    recipe_path = argv[0]
    folder = argv[1] if len(argv) > 1 else os.path.dirname(os.path.abspath(recipe_path))
    recipe = common.load_recipe(recipe_path)
    extract_file = recipe['extract_file']
    if not os.path.isabs(extract_file):
        extract_file = os.path.join(os.path.dirname(os.path.abspath(recipe_path)), extract_file)
    extract = common.load_extract(extract_file)
    defects, material, log = common.build(extract, recipe)
    base = os.path.basename(recipe_path).replace('_recipe.json', '').replace('.json', '')
    os.makedirs(folder, exist_ok=True)
    save_defects(os.path.join(folder, f'{base}_defects.json'), defects,
                 f"from {extract['source_program']} with {recipe_path}")
    if material is not None:
        save_material(os.path.join(folder, f"{material['name']}.json"), material, overwrite=True)
    for line in log:
        print(line)
    print(common.check_summary(common.check_against_program(extract, recipe, defects), extract['source_program']))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
