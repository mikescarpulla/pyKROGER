"""python -m pykroger.doped_import recipe.json [folder]: rebuilds the KROGER files of a saved recipe."""

import os
import sys

from ..d3rp.material_files import save_material
from ..io import save_defects
from .convert import build, check_against_doped, check_summary, load_recipe
from .extract import read_any


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    recipe_path = argv[0]
    folder = argv[1] if len(argv) > 1 else os.path.dirname(os.path.abspath(recipe_path))
    recipe = load_recipe(recipe_path)
    extract_file = recipe['extract_file']
    if not os.path.isabs(extract_file):
        extract_file = os.path.join(os.path.dirname(os.path.abspath(recipe_path)), extract_file)
    extract = read_any(extract_file)
    defects, material, log = build(extract, recipe)
    base = os.path.basename(recipe_path).replace('_doped_recipe.json', '').replace('.json', '')
    os.makedirs(folder, exist_ok=True)
    save_defects(os.path.join(folder, f'{base}_defects.json'), defects, f'from doped with {recipe_path}')
    if material is not None:
        save_material(os.path.join(folder, f"{material['name']}.json"), material, overwrite=True)
    for line in log:
        print(line)
    print(check_summary(check_against_doped(extract, recipe, defects)))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
