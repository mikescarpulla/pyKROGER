"""python -m pykroger.dasp_import recipe.json [folder]: rebuilds the KROGER files of a saved DASP recipe."""

import os
import sys

from ..d3rp.material_files import save_material
from ..io import save_defects
from .convert import build, check_against_dasp, check_summary, load_recipe
from .read import read_any


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    recipe_path = argv[0]
    folder = argv[1] if len(argv) > 1 else os.path.dirname(os.path.abspath(recipe_path))
    recipe = load_recipe(recipe_path)
    read_file = recipe['read_file']
    if not os.path.isabs(read_file):
        read_file = os.path.join(os.path.dirname(os.path.abspath(recipe_path)), read_file)
    read = read_any(read_file)
    defects, material, log, extract = build(read, recipe)
    base = os.path.basename(recipe_path).replace('_dasp_recipe.json', '').replace('.json', '')
    os.makedirs(folder, exist_ok=True)
    save_defects(os.path.join(folder, f'{base}_defects.json'), defects, f'from DASP with {recipe_path}')
    if material is not None:
        save_material(os.path.join(folder, f"{material['name']}.json"), material, overwrite=True)
    for line in log:
        print(line)
    print(check_summary(check_against_dasp(extract, recipe, defects)))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
