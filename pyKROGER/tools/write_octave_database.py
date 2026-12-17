"""Write a pyKROGER defect database as a .mat file Octave can read (cell arrays of char, 1-based indices).

Used to produce MATLAB/Octave reference results for the tests:
    python tools/write_octave_database.py <database.json or .mat> <out.mat>
"""

import sys

import numpy as np
import scipy.io

sys.path.insert(0, 'src')
from pykroger.io import load_defects  # noqa: E402

INDEX_FIELDS = ('cs_ID', 'cs_indices_lo', 'cs_indices_hi')


def to_matlab(defects):
    out = {}
    for key, value in defects.items():
        if key in INDEX_FIELDS:
            out[key] = (np.asarray(value) + 1).astype(float).reshape(-1, 1)
        elif isinstance(value, list) and all(isinstance(v, str) for v in value):
            cell = np.empty((len(value), 1), dtype=object)
            for i, v in enumerate(value):
                cell[i, 0] = v
            if key in ('element_names', 'mu_names', 'mu_names_with_units'):
                cell = cell.T
            out[key] = cell
        elif isinstance(value, list) and value and all(isinstance(v, list) and all(isinstance(x, str) for x in v) for v in value):
            cell = np.empty((len(value), len(value[0])), dtype=object)
            for i, row in enumerate(value):
                for j, x in enumerate(row):
                    cell[i, j] = x
            out[key] = cell
        elif isinstance(value, list):
            cell = np.empty((len(value), 1), dtype=object)
            for i, v in enumerate(value):
                cell[i, 0] = np.zeros((0, 0)) if v is None else np.asarray(v, dtype=float)
            out[key] = cell
        elif isinstance(value, np.ndarray) and value.ndim == 1:
            out[key] = value.reshape(-1, 1).astype(float)
        else:
            out[key] = value
    return out


if __name__ == '__main__':
    defects = load_defects(sys.argv[1])
    scipy.io.savemat(sys.argv[2], {'defects': to_matlab(defects)})
