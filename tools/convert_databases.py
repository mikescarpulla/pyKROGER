"""Convert the KROGER (MATLAB) databases to the pyKROGER JSON copies in src/pykroger/data.

    python tools/convert_databases.py <path to a KROGER checkout>

Reads every defect database, reaction database and grouping file (.mat; needs
mat-io for files with MATLAB string arrays) and writes the 0-based JSON
version next to the same relative folder in src/pykroger/data.
"""

import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
from pykroger.io import load_defects, load_rxns, save_defects, save_json, save_rxns  # noqa: E402
from pykroger.loops import load_grouping  # noqa: E402

SKIP = ('archives', 'SQ diffusion', 'examples')


def main(kroger):
    for path in sorted(glob.glob(os.path.join(kroger, '**', '*.mat'), recursive=True)):
        relative = os.path.relpath(path, kroger)
        if relative.startswith(SKIP):
            continue
        folder = os.path.dirname(relative)
        name = os.path.splitext(os.path.basename(relative))[0]
        out_folder = os.path.join(HERE, '..', 'src', 'pykroger', 'data', folder)
        os.makedirs(out_folder, exist_ok=True)
        out = os.path.join(out_folder, name + '.json')
        description = f'converted from KROGER {relative.replace(os.sep, "/")} (indices 0-based)'
        if 'grouping' in name:
            save_json(out, load_grouping(path), description)
        elif 'rxns' in name:
            save_rxns(out, load_rxns(path), description)
        else:
            save_defects(out, load_defects(path), description)
        print(relative, '->', os.path.relpath(out, os.path.join(HERE, '..')))


if __name__ == '__main__':
    main(sys.argv[1])
