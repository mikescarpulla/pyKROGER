"""Produce the MATLAB/Octave reference results used by the tests (tests/reference/*.json).

Runs each script in tools/reference_scripts with Octave (or MATLAB, --matlab)
on a KROGER (MATLAB) checkout and stores what it saves as pyKROGER JSON.
The scripts may call DATABASE('<name>') to get an Octave-readable copy of a
pyKROGER database (cell arrays instead of MATLAB string arrays, 1-based).

    python tools/make_reference.py --kroger ../KROGER --gthermo <folder of G_*.m> [names...]

The G thermochemistry functions are copyrighted: the folder given with
--gthermo is only added to the Octave path, nothing from it is stored.
"""

import argparse
import glob
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import scipy.io

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
sys.path.insert(0, HERE)
from pykroger.io import save_json  # noqa: E402
from pykroger.struct import Struct  # noqa: E402
from write_octave_database import to_matlab  # noqa: E402
from pykroger.io import load_defects  # noqa: E402


def octave_copy(kroger, workdir):
    """A copy of the KROGER code whose defect databases Octave can read (no MATLAB string arrays)."""
    target = os.path.join(workdir, 'kroger')
    if os.path.isdir(target):
        return target
    shutil.copytree(kroger, target, ignore=shutil.ignore_patterns('.git', 'archives', 'SQ diffusion', '*.png', '*.pptx', '*.xlsx'))
    data = os.path.join(HERE, '..', 'src', 'pykroger', 'data')
    for json_path in glob.glob(os.path.join(data, '**', '*.json'), recursive=True):
        relative = os.path.relpath(json_path, data)
        mat_path = os.path.join(target, os.path.splitext(relative)[0] + '.mat')
        name = os.path.basename(json_path)
        if os.path.exists(mat_path) and 'rxns' not in name and 'grouping' not in name:
            scipy.io.savemat(mat_path, {'defects': to_matlab(load_defects(json_path))}, long_field_names=True)
    return target


def run(name, kroger, gthermo, use_matlab, workdir):
    script = os.path.join(HERE, 'reference_scripts', name + '.m')
    outfile = os.path.join(workdir, name + '_out.mat')
    database_function = os.path.join(workdir, 'DATABASE.m')
    with open(database_function, 'w') as handle:
        handle.write("function path = DATABASE(name)\n"
                     f"path = fullfile('{workdir}', [name '_octave.mat']);\n"
                     "end\n")
    with open(script) as handle:
        body = handle.read()
    for database in set(part.split("'")[1] for part in body.split('DATABASE(')[1:]):
        target = os.path.join(workdir, database + '_octave.mat')
        if not os.path.exists(target):
            scipy.io.savemat(target, {'defects': to_matlab(load_defects(database + '.json'))}, long_field_names=True)
    if not use_matlab:
        kroger = octave_copy(kroger, workdir)
    paths = [workdir, os.path.join(kroger, 'core')] + [os.path.join(kroger, d) for d in ('Ga2O3', 'CdTe', 'GaN', 'D3RP', 'examples')]
    if gthermo:
        paths.append(gthermo)
    preamble = ''.join(f"addpath('{p}');\n" for p in paths) + f"OUTFILE = '{outfile}';\n"
    runner = os.path.join(workdir, 'run_' + name + '.m')
    with open(runner, 'w') as handle:
        handle.write(preamble + body)
    command = ['matlab', '-batch', f"run('{runner}')"] if use_matlab else ['octave-cli', '-q', runner]
    subprocess.run(command, check=True, cwd=workdir)
    raw = scipy.io.loadmat(outfile, squeeze_me=True)
    out = Struct()
    for key, value in raw.items():
        if key.startswith('__'):
            continue
        if isinstance(value, np.ndarray) and value.dtype.kind == 'U':
            out[key] = [str(v).rstrip() for v in np.atleast_1d(value)]
        elif isinstance(value, np.ndarray) and value.dtype != object:
            out[key] = np.asarray(value, dtype=float)
        else:
            out[key] = value
    save_json(os.path.join(HERE, '..', 'tests', 'reference', name + '.json'), out,
              f'reference results of tools/reference_scripts/{name}.m ({"MATLAB" if use_matlab else "Octave"})')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--kroger', required=True)
    parser.add_argument('--gthermo', default='')
    parser.add_argument('--matlab', action='store_true')
    parser.add_argument('names', nargs='*')
    args = parser.parse_args()
    names = args.names or [os.path.splitext(os.path.basename(p))[0]
                           for p in sorted(glob.glob(os.path.join(HERE, 'reference_scripts', '*.m')))]
    with tempfile.TemporaryDirectory() as workdir:
        for name in names:
            print('reference:', name)
            run(name, os.path.abspath(args.kroger), os.path.abspath(args.gthermo) if args.gthermo else '', args.matlab, workdir)


if __name__ == '__main__':
    main()
