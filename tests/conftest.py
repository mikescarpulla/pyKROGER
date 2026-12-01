"""Shared fixtures.  Tests that need the (copyrighted, not distributed) G
thermochemistry functions are skipped when no G-function folder is found
(see pykroger.thermo and the README)."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from pykroger.io import load_json  # noqa: E402
from pykroger.thermo import G_thermo_folders  # noqa: E402

REFERENCE = os.path.join(os.path.dirname(__file__), 'reference')


def have_G(*species):
    for folder in G_thermo_folders():
        if all(os.path.exists(os.path.join(folder, f'G0_{s}.py')) or os.path.exists(os.path.join(folder, f'G_{s}.py'))
               for s in species):
            return True
    return False


needs_G_Ga2O3 = pytest.mark.skipif(not have_G('Ga2O3_ls', 'O2_gv'), reason='G functions for Ga2O3 not found')
needs_G_CdTe = pytest.mark.skipif(not have_G('CdTe_ls', 'Cd_gv', 'Te2_gv'), reason='G functions for CdTe not found')


def reference(name):
    """MATLAB/Octave reference results (tests/reference/<name>.json, made by tools/make_reference.py)."""
    path = os.path.join(REFERENCE, name + '.json')
    if not os.path.exists(path):
        pytest.skip(f'reference file {name}.json not found')
    return load_json(path)


def max_rel(a, b, floor=0.0):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float).reshape(a.shape)
    scale = np.maximum(np.abs(b), floor)
    with np.errstate(divide='ignore', invalid='ignore'):
        rel = np.where(scale > 0, np.abs(a - b) / scale, np.abs(a - b))
    return float(np.nanmax(rel)) if rel.size else 0.0


def pytest_addoption(parser):
    parser.addoption('--runslow', action='store_true', default=False, help='also run the slow tests')
    parser.addoption('--rungui', action='store_true', default=False,
                     help='also run the tests that open the KROGER windows (needs tkinter and a display)')


def pytest_configure(config):
    config.addinivalue_line('markers', 'slow: long kinetic runs (run with --runslow)')
    config.addinivalue_line('markers', 'gui: opens the KROGER windows (run with --rungui)')


def pytest_collection_modifyitems(config, items):
    skip_slow = pytest.mark.skip(reason='slow test: run with --runslow')
    skip_gui = pytest.mark.skip(reason='opens windows: run with --rungui')
    for item in items:
        if 'slow' in item.keywords and not config.getoption('--runslow'):
            item.add_marker(skip_slow)
        if 'gui' in item.keywords and not config.getoption('--rungui'):
            item.add_marker(skip_gui)


@pytest.fixture(scope='session')
def ga2o3_default():
    from pykroger.materials import ga2o3
    if not have_G('Ga2O3_ls', 'O2_gv'):
        pytest.skip('G functions for Ga2O3 not found')
    return ga2o3.default_conditions()
