"""Reading and writing KROGER databases and results.

KROGER (MATLAB) keeps its defect and reaction databases in .mat files.
pyKROGER reads them directly (:func:`load_mat`) and also stores them in a
portable JSON form (:func:`save_json`, :func:`load_json`) so that no MATLAB
installation is needed.  The JSON copies of the KROGER databases are in
``pykroger/data``.

Reading .mat files: files saved with MATLAB string arrays (most KROGER
databases) need the ``mat-io`` package (``pip install mat-io``); other .mat
files are read with scipy.

Indices are 0-based in pyKROGER.  :func:`load_defects` and
:func:`load_rxns` convert the 1-based index fields of a MATLAB database
(``cs_ID``, ``cs_indices_lo``, ``cs_indices_hi``, ...) to 0-based ones; the
JSON files store the 0-based form.
"""

import json
import os

import numpy as np

from .struct import Struct

# fields that stay two-dimensional even when they have one row or column
_MATRIX_FIELDS = {
    'cs_dm', 'cs_num_each_site', 'cs_D_axes_prefactor', 'cs_D_axes_Eact',
    'defect_constituents', 'reactants', 'products', 'r_stoich', 'p_stoich',
    'reactant_names', 'product_names', 'muT_equilibrium', 'cs', 'defects',
    'dG_cs', 'dG_defects', 'mu', 'carrier_conc', 'element_totals', 'stoich',
    'group_together_columns', 'Ef_fixed_mu_guesses', 'fixed_elements_mu_ranges',
}

# 1-based index fields of KROGER databases: name -> value meaning "none" in MATLAB
_DEFECT_INDEX_FIELDS = {'cs_ID': None, 'cs_indices_lo': None, 'cs_indices_hi': None,
                        'cs_diffusion_mediator_index': 0,
                        # aliases in older kinetic databases
                        'cs_defect_ID': None, 'defects_cs_lo': None, 'defects_cs_hi': None,
                        'defect_cs_lo': None, 'defect_cs_hi': None}
# species codes of a MATLAB rxns database: chargestate k (1-based) -> k - 1,
# carrier -k unchanged, 0 (empty slot) -> EMPTY_CODE (pykroger.kinetics.rxns)
_RXN_CODE_FIELDS = ('reactants', 'products')
EMPTY_CODE = -(10 ** 9)

FORMAT_TAG = 'pyKROGER JSON 1'


# --------------------------------------------------------------------------
# .mat files
# --------------------------------------------------------------------------

def load_mat(path, variable=None):
    """Load a .mat file into Structs.

    Returns the variable ``variable`` if given, else a Struct of all
    variables.  MATLAB structs become :class:`Struct`, numeric arrays become
    numpy arrays (vectors 1-D, scalars Python numbers), char and string
    arrays and cell arrays of text become lists of str, other cell arrays
    become lists.  No index conversion is done here.
    """
    try:
        import matio  # the mat-io package
        raw = matio.load_from_mat(str(path))
        converter = _from_matio
    except ImportError:
        import scipy.io
        try:
            raw = scipy.io.loadmat(str(path), squeeze_me=False, struct_as_record=False, mat_dtype=True)
        except NotImplementedError as error:
            raise ImportError(f'{path} is a MATLAB v7.3 file: install mat-io to read it') from error
        converter = _from_scipy
    out = Struct()
    for key, value in raw.items():
        if key.startswith('__'):
            continue
        out[key] = converter(value, key)
    if variable is not None:
        if variable not in out:
            raise KeyError(f'{path} does not contain a variable named {variable}')
        return out[variable]
    return out


def _is_text_array(value):
    if not isinstance(value, np.ndarray):
        return False
    return value.dtype.kind in ('U', 'S') or value.dtype.kind == 'T' or 'StringDType' in str(value.dtype)


def _text_list(value, name):
    """MATLAB text (char row, string array, cell of char) -> str or list."""
    value = np.asarray(value)
    if value.dtype.kind == 'U' and value.ndim <= 1 and value.size == 1 and name not in _MATRIX_FIELDS:
        return str(value.ravel()[0]) if value.size else ''
    strings = [str(v) for v in value.ravel(order='F')]
    if name in _MATRIX_FIELDS and value.ndim == 2 and min(value.shape) > 1:
        rows, cols = value.shape
        return [[strings[r + rows * c] for c in range(cols)] for r in range(rows)]
    return strings


def _numeric(value, name):
    value = np.asarray(value)
    if value.dtype == bool:
        array = value
    else:
        array = value.astype(float)
    if name in _MATRIX_FIELDS:
        return np.atleast_2d(array).copy()
    if array.size == 1 and array.ndim <= 2:
        scalar = array.ravel()[0]
        if array.dtype == bool:
            return bool(scalar)
        return float(scalar)
    if array.ndim == 2 and (array.shape[0] == 1 or array.shape[1] == 1):
        return array.ravel().copy()
    if array.size == 0:
        return np.zeros(0)
    return array.copy()


def _from_matio(value, name=''):
    if isinstance(value, np.ndarray) and value.dtype.names is not None:
        if value.size == 1:
            record = value.ravel()[0]
            return Struct({field: _from_matio(record[field], field) for field in value.dtype.names})
        return [Struct({field: _from_matio(rec[field], field) for field in value.dtype.names})
                for rec in value.ravel(order='F')]
    if _is_text_array(value):
        return _text_list(value, name)
    if isinstance(value, np.ndarray) and value.dtype == object:
        return _cell(value, name, _from_matio)
    if isinstance(value, (str, np.str_)):
        return str(value)
    if isinstance(value, np.ndarray):
        return _numeric(value, name)
    return value


def _cell(value, name, convert):
    elements = [convert(v, '') for v in value.ravel(order='F')]
    all_text = all(isinstance(e, str) or (isinstance(e, list) and len(e) == 0) or
                   (isinstance(e, np.ndarray) and e.size == 0) for e in elements) and len(elements) > 0
    if all_text:
        elements = [e if isinstance(e, str) else '' for e in elements]
    else:
        elements = [None if (isinstance(e, np.ndarray) and e.size == 0) else e for e in elements]
        elements = [e if not (isinstance(e, float)) else np.array([e]) if name == 'cs_formation_vibrational_entropy' else e
                    for e in elements]
    if value.ndim == 2 and min(value.shape) > 1:
        rows, cols = value.shape
        return [[elements[r + rows * c] for c in range(cols)] for r in range(rows)]
    return elements


def _from_scipy(value, name=''):
    import scipy.io.matlab as matlab
    if isinstance(value, matlab.mat_struct):
        return Struct({field: _from_scipy(getattr(value, field), field) for field in value._fieldnames})
    if isinstance(value, np.ndarray) and value.dtype == object:
        if value.size == 1 and isinstance(value.ravel()[0], matlab.mat_struct):
            return _from_scipy(value.ravel()[0], name)
        if any(type(v).__name__ == 'MatlabOpaque' for v in value.ravel()):
            raise ImportError('this .mat file holds MATLAB string arrays: install mat-io (pip install mat-io) to read it')
        return _cell(value, name, _from_scipy)
    if type(value).__name__ == 'MatlabOpaque':
        raise ImportError('this .mat file holds MATLAB string arrays: install mat-io (pip install mat-io) to read it')
    if isinstance(value, np.ndarray) and value.dtype.kind == 'U':
        return _text_list(value, name) if value.size != 1 or value.ndim > 1 else str(value.ravel()[0])
    if isinstance(value, np.ndarray):
        return _numeric(value, name)
    return value


# --------------------------------------------------------------------------
# JSON files
# --------------------------------------------------------------------------

def _encode(value):
    if isinstance(value, Struct):
        return {'__struct__': {k: _encode(v) for k, v in dict.items(value)}}
    if isinstance(value, dict):
        return {'__dict__': {k: _encode(v) for k, v in dict.items(value)}}
    if isinstance(value, np.ndarray):
        kind = 'bool' if value.dtype == bool else ('int' if value.dtype.kind in 'iu' else 'float')
        return {'__array__': value.tolist(), 'dtype': kind, 'shape': list(value.shape)}
    if isinstance(value, (list, tuple)):
        return [_encode(v) for v in value]
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.str_):
        return str(value)
    if callable(value):
        return getattr(value, 'kroger_name', getattr(value, '__name__', repr(value)))
    return value


def _decode(value):
    if isinstance(value, dict):
        if '__struct__' in value:
            return Struct({k: _decode(v) for k, v in value['__struct__'].items()})
        if '__dict__' in value:
            return {k: _decode(v) for k, v in value['__dict__'].items()}
        if '__array__' in value:
            dtype = {'bool': bool, 'int': np.int64, 'float': float}[value['dtype']]
            return np.array(value['__array__'], dtype=dtype).reshape(value['shape'])
        return {k: _decode(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_decode(v) for v in value]
    return value


def save_json(path, data, description=''):
    """Save a Struct (or dict of Structs) to a pyKROGER JSON file."""
    payload = {'format': FORMAT_TAG, 'description': description, 'data': _encode(data)}
    with open(path, 'w', encoding='utf-8') as handle:
        json.dump(payload, handle, indent=None, separators=(',', ':'))
        handle.write('\n')


def load_json(path):
    """Load a pyKROGER JSON file written by :func:`save_json`."""
    with open(path, encoding='utf-8') as handle:
        payload = json.load(handle)
    if payload.get('format') != FORMAT_TAG:
        raise ValueError(f'{path} is not a pyKROGER JSON file')
    return _decode(payload['data'])


# --------------------------------------------------------------------------
# KROGER databases
# --------------------------------------------------------------------------

def data_path(*parts):
    """Path of a file in the pyKROGER data folder (``pykroger/data``)."""
    return os.path.join(os.path.dirname(__file__), 'data', *parts)


def _resolve(path):
    if os.path.exists(path):
        return path
    candidate = data_path(path)
    if os.path.exists(candidate):
        return candidate
    base = os.path.basename(path)
    for root, _dirs, files in os.walk(data_path()):
        if base in files:
            return os.path.join(root, base)
        stem = os.path.splitext(base)[0]
        if stem + '.json' in files:
            return os.path.join(root, stem + '.json')
    raise FileNotFoundError(path)


def _shift_indices(struct, fields, to_zero_based):
    shift = -1 if to_zero_based else 1
    for field, none_value in fields.items():
        if field not in struct:
            continue
        values = np.asarray(struct[field], dtype=float)
        is_scalar = values.ndim == 0
        values = np.atleast_1d(values).copy()
        if none_value is None:
            shifted = values + shift
        else:
            none_python = none_value - 1 if to_zero_based else none_value
            none_matlab = none_value if to_zero_based else none_value - 1
            is_none = values == none_matlab
            shifted = values + shift
            shifted[is_none] = none_python
        shifted = shifted.astype(np.int64)
        struct[field] = int(shifted[0]) if is_scalar else shifted
    return struct


def _database_from_file(path, variable):
    path = _resolve(path)
    if path.lower().endswith('.json'):
        data = load_json(path)
        if isinstance(data, Struct) and variable in data and not ('num_cs' in data or 'num_rxns' in data):
            data = data[variable]
        return data, True
    return load_mat(path, variable), False


def load_defects(path):
    """Load a KROGER defect database (.mat with the struct ``defects`` or pyKROGER JSON).

    A bare file name is also looked up in the pyKROGER data folder (a .mat
    name finds its JSON copy).  Index fields are 0-based in the result.
    """
    defects, zero_based = _database_from_file(path, 'defects')
    if not zero_based:
        defects = _normalize_defects(defects)
        _shift_indices(defects, _DEFECT_INDEX_FIELDS, True)
    return defects


# older KROGER field names -> current names (as workflow_helpers/convert_defects_db_to_current_names.m)
_OLD_DEFECT_FIELD_NAMES = {'chargestate_names': 'cs_names', 'num_chargestates': 'num_cs', 'cs_charge': 'cs_q',
                           'cs_dHo': 'cs_Eform', 'defect_num_chargestates_per': 'defect_num_cs_per',
                           'elementnames': 'element_names', 'numelements': 'num_elements',
                           'cs_prefactor': 'cs_tot_prefactor'}


def _normalize_defects(defects):
    """Current field names, shapes and counts of a raw MATLAB defect database."""
    for old, new in _OLD_DEFECT_FIELD_NAMES.items():
        if old in defects and new not in defects:
            defects[new] = defects.pop(old)
    for field in ('num_cs', 'num_defects', 'num_elements'):
        if field in defects:
            defects[field] = int(defects[field])
    for field in ('cs_names', 'defect_names', 'element_names', 'mu_names', 'mu_names_with_units', 'site_names'):
        if field in defects and isinstance(defects[field], str):
            defects[field] = [defects[field]]
    if 'cs_formation_vibrational_entropy' in defects:
        tables = defects['cs_formation_vibrational_entropy']
        defects['cs_formation_vibrational_entropy'] = [None if t is None or (isinstance(t, str) and t == '') or
                                                       (isinstance(t, np.ndarray) and t.size == 0)
                                                       else np.atleast_2d(np.asarray(t, dtype=float)) for t in tables]
    if 'cs_Do' in defects and 'cs_ID' in defects and 'num_defects' in defects:
        for field in ('cs_Do', 'cs_Emigration'):
            values = np.atleast_1d(np.asarray(defects.get(field, []), dtype=float))
            if values.size == defects['num_defects'] and values.size != np.size(defects['cs_ID']):
                defects[field] = values[np.asarray(defects['cs_ID'], dtype=int) - 1]
    return defects


def save_defects(path, defects, description=''):
    """Save a (0-based) defect database to a pyKROGER JSON file."""
    save_json(path, Struct(defects=defects), description)


def load_rxns(path):
    """Load a KROGER reaction database (.mat with the struct ``rxns`` or JSON); 0-based indices."""
    rxns, zero_based = _database_from_file(path, 'rxns')
    if not zero_based:
        if 'num_rxns' in rxns:
            rxns['num_rxns'] = int(rxns['num_rxns'])
        for field in _RXN_CODE_FIELDS:
            if field in rxns:
                codes = np.atleast_2d(np.asarray(rxns[field], dtype=float)).astype(np.int64)
                rxns[field] = np.where(codes > 0, codes - 1, np.where(codes == 0, EMPTY_CODE, codes))
        for field in ('reactant_names', 'product_names'):
            if field in rxns and rxns[field] and not isinstance(rxns[field][0], list):
                rxns[field] = [[name] for name in rxns[field]]
    return rxns


def save_rxns(path, rxns, description=''):
    """Save a (0-based) reaction database to a pyKROGER JSON file."""
    save_json(path, Struct(rxns=rxns), description)


def _to_savemat(value):
    if isinstance(value, dict):
        return {str(k): _to_savemat(v) for k, v in dict.items(value) if not str(k).startswith('_')}
    if isinstance(value, (list, tuple)):
        cell = np.empty((len(value), 1), dtype=object)
        for i, v in enumerate(value):
            cell[i, 0] = _to_savemat(v)
        return cell
    if value is None:
        return np.zeros((0, 0))
    if callable(value):
        return getattr(value, '__qualname__', repr(value))
    if isinstance(value, np.ndarray) and value.dtype == object:
        out = np.empty(value.shape, dtype=object)
        for index in np.ndindex(value.shape):
            out[index] = _to_savemat(value[index])
        return out
    return value


def save_mat(path, variables):
    """Save Structs to a MATLAB .mat file (lists become cell arrays; indices are not changed)."""
    import scipy.io
    scipy.io.savemat(str(path), {k: _to_savemat(v) for k, v in dict.items(variables)}, long_field_names=True,
                     do_compression=True)
