"""Gibbs energies of pure substances (the G thermochemistry functions).

The G functions hold copyrighted thermochemical data and are NOT part of
pyKROGER.  Keep them in a local folder that is never committed (the
repository's .gitignore excludes ``G_thermo_local/`` and ``G_thermo_files/``)
and pyKROGER finds them there.

Each substance has one Python file defining one function of the same name,
in either naming convention::

    G0_O2_gv.py  ->  def G0_O2_gv(T, P_tot, X_i, P_units): ...
    G_O2_gv.py   ->  def G_O2_gv(T, P_tot, X_i, P_units): ...

returning G in eV per formula unit (``_ls`` condensed phases, ``_gv``
gas/vapor), as the MATLAB files G_<substance>.m of KROGER.  When a folder
holds both, the G_ file (the form tools/convert_matlab_G_functions.py
writes from the MATLAB originals) is used.

Search order for the folder:
  1. the ``folder`` argument of :func:`G_function`, or folders added with
     :func:`set_G_thermo_folder`
  2. the environment variable ``PYKROGER_G_THERMO_DIR`` (several folders
     separated by os.pathsep)
  3. ``G_thermo_local`` or ``G_thermo_files`` in the current directory or
     any parent directory (e.g. the root of a pyKROGER clone)
  4. ``~/.pykroger/G_thermo``
"""

import importlib.util
import os

import numpy as np

_extra_folders = []
_cache = {}


def set_G_thermo_folder(*folders):
    """Add folders that hold G functions (searched first)."""
    for folder in folders:
        folder = os.path.abspath(os.path.expanduser(folder))
        if folder not in _extra_folders:
            _extra_folders.insert(0, folder)
    _cache.clear()


def G_thermo_folders(folder=None):
    """Folders searched for G functions, in order."""
    folders = []
    if folder is not None:
        folders.append(os.path.abspath(os.path.expanduser(folder)))
    folders.extend(_extra_folders)
    env = os.environ.get('PYKROGER_G_THERMO_DIR', '')
    folders.extend(os.path.abspath(os.path.expanduser(f)) for f in env.split(os.pathsep) if f)
    here = os.getcwd()
    while True:
        for name in ('G_thermo_local', 'G_thermo_files'):
            candidate = os.path.join(here, name)
            if os.path.isdir(candidate):
                folders.append(candidate)
        parent = os.path.dirname(here)
        if parent == here:
            break
        here = parent
    folders.append(os.path.join(os.path.expanduser('~'), '.pykroger', 'G_thermo'))
    unique = []
    for f in folders:
        if f not in unique and os.path.isdir(f):
            unique.append(f)
    return unique


def _species(name):
    for prefix in ('G0_', 'G_'):
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def G_function(name, folder=None):
    """The G function of a substance, e.g. ``G_function('G_O2_gv')`` or ``G_function('O2_gv')``.

    Returns a callable ``G(T, P_tot, X_i, P_units)``.
    """
    species = _species(name)
    key = (species, folder)
    if key in _cache:
        return _cache[key]
    folders = G_thermo_folders(folder)
    for directory in folders:
        for function_name in ('G_' + species, 'G0_' + species):
            path = os.path.join(directory, function_name + '.py')
            if os.path.isfile(path):
                spec = importlib.util.spec_from_file_location('pykroger_G_' + species, path)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                if not hasattr(module, function_name):
                    raise ImportError(f'{path} does not define a function {function_name}')
                function = getattr(module, function_name)
                _cache[key] = function
                return function
    searched = '\n  '.join(folders) if folders else '(no folder found)'
    raise FileNotFoundError(
        f'G function for {species} not found (looked for G_{species}.py and G0_{species}.py in:\n  {searched}\n'
        'The G thermochemistry functions are copyrighted and not distributed with pyKROGER: put them in a '
        'local folder named G_thermo_local (see the README), or set PYKROGER_G_THERMO_DIR.')


def G(name, T, P_tot=1, X_i=1, P_units='atm'):
    """Evaluate the G function of a substance; returns an array with one entry per T.

    T and P_tot as in the KROGER G functions; the result is
    flattened to 1-D when P_tot is a scalar.
    """
    value = np.asarray(G_function(name)(np.asarray(T, dtype=float), P_tot, X_i, P_units), dtype=float)
    if np.ndim(P_tot) == 0 and value.ndim == 2 and value.shape[1] == 1:
        value = value[:, 0]
    return value
