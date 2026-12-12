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
# plain-text JSON shared with KROGER (MATLAB): core/kroger_json_write.m, kroger_json_read.m
KROGER_JSON_TAG = 'KROGER JSON 1'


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
# KROGER JSON (plain text, shared with KROGER: core/kroger_json_write.m,
# kroger_json_read.m, defects_db_save.m, rxns_save.m)
# --------------------------------------------------------------------------

# fields of the databases written as matrices (rows) even with one row or column
DATABASE_MATRIX_FIELDS = ('cs_dm', 'cs_num_each_site', 'cs_D_axes_prefactor', 'cs_D_axes_Eact', 'defect_constituents',
                          'reactants', 'products', 'r_stoich', 'p_stoich', 'reactant_names', 'product_names')


def _json_number(value):
    """Fewest significant digits (15 to 17) that give back the same double;
    NaN, Inf and -Inf as the strings "NaN", "Inf" and "-Inf"."""
    if isinstance(value, (bool, np.bool_)):
        return 'true' if value else 'false'
    value = float(value)
    if np.isnan(value):
        return '"NaN"'
    if np.isinf(value):
        return '"Inf"' if value > 0 else '"-Inf"'
    for digits in (15, 16, 17):
        text = '%.*g' % (digits, value)
        if float(text) == value:
            return text
    return text


def _json_string(text):
    return json.dumps(str(text), ensure_ascii=False)


def _is_number(value):
    return isinstance(value, (bool, int, float, np.bool_, np.integer, np.floating))


def _json_numeric_array(array, indent, as_matrix):
    array = np.asarray(array)
    if array.dtype != bool:
        array = array.astype(float)
    if array.ndim > 2:
        raise ValueError('write_kroger_json: arrays with more than two dimensions are not supported')
    if array.size == 0:
        return '[]'
    inner = indent + '  '
    if as_matrix or (array.ndim == 2 and array.shape[0] > 1 and array.shape[1] > 1):
        rows = np.atleast_2d(array)
        lines = [inner + '[' + ', '.join(_json_number(v) for v in row) + ']' for row in rows]
        return '[\n' + ',\n'.join(lines) + '\n' + indent + ']'
    values = array.ravel()
    if values.size == 1:
        # a single number, as MATLAB writes it (MATLAB has no 1-element vectors)
        return _json_number(values[0])
    items = [_json_number(v) for v in values]
    if len(items) <= 10:
        return '[' + ', '.join(items) + ']'
    lines = [inner + ', '.join(items[k:k + 10]) for k in range(0, len(items), 10)]
    return '[\n' + ',\n'.join(lines) + '\n' + indent + ']'


def _json_value(value, indent, matrix_fields, as_matrix):
    inner = indent + '  '
    if isinstance(value, dict):
        if not value:
            return '{}'
        lines = [inner + _json_string(k) + ': ' + _json_value(v, inner, matrix_fields, k in matrix_fields)
                 for k, v in dict.items(value) if not str(k).startswith('_')]
        return '{\n' + ',\n'.join(lines) + '\n' + indent + '}'
    if value is None:
        # MATLAB's empty value (an empty table, a missing result)
        return '[]'
    if isinstance(value, (str, np.str_)):
        return _json_string(value)
    if callable(value):
        return _json_string(getattr(value, 'kroger_name', getattr(value, '__name__', repr(value))))
    if _is_number(value):
        return _json_number(value)
    if isinstance(value, np.ndarray) and value.dtype != object:
        return _json_numeric_array(value, indent, as_matrix)
    if isinstance(value, np.ndarray):
        value = list(value)
    if isinstance(value, (list, tuple)):
        items = list(value)
        if not items:
            return '[]'
        if all(isinstance(v, (str, np.str_)) for v in items):
            if as_matrix:
                return '[\n' + inner + '[' + ', '.join(_json_string(v) for v in items) + ']\n' + indent + ']'
            line = '[' + ', '.join(_json_string(v) for v in items) + ']'
            if len(line) <= 100:
                return line
            return '[\n' + inner + (',\n' + inner).join(_json_string(v) for v in items) + '\n' + indent + ']'
        if all(isinstance(v, (list, tuple)) and all(isinstance(e, (str, np.str_)) for e in v) for v in items):
            rows = [inner + '[' + ', '.join(_json_string(e) for e in row) + ']' for row in items]
            return '[\n' + ',\n'.join(rows) + '\n' + indent + ']'
        if all(_is_number(v) for v in items):
            return _json_numeric_array(np.asarray(items), indent, as_matrix)
        lines = [inner + _json_value(v, inner, matrix_fields, False) for v in items]
        return '[\n' + ',\n'.join(lines) + '\n' + indent + ']'
    raise TypeError(f'write_kroger_json: cannot write a value of type {type(value).__name__}')


def kroger_json_text(value, matrix_fields=DATABASE_MATRIX_FIELDS):
    """The KROGER JSON text of value (the layout of KROGER's kroger_json_write.m)."""
    return _json_value(value, '', set(matrix_fields), False)


def write_kroger_json(path, value, matrix_fields=DATABASE_MATRIX_FIELDS):
    """Write value as plain-text, human-editable JSON in the layout shared with
    KROGER (core/kroger_json_write.m): two-space indentation, one field per
    line, numeric vectors on one line (ten numbers per line when longer),
    matrices one row per line, NaN/Inf as the strings "NaN"/"Inf"/"-Inf".
    matrix_fields: names of fields always written as matrices (rows)."""
    with open(path, 'w', encoding='utf-8') as handle:
        handle.write(kroger_json_text(value, matrix_fields) + '\n')


_SPECIAL_NUMBERS = {'NaN': np.nan, 'Inf': np.inf, '-Inf': -np.inf}


def _from_kroger_json(value):
    """KROGER JSON values -> pyKROGER values, with the conventions of
    :func:`load_mat`: objects -> Struct, numbers -> float, lists of numbers ->
    1-D arrays, lists of equal-length numeric rows -> 2-D arrays, lists of
    text -> lists of str (rows of text -> lists of lists), lists of objects ->
    lists of Structs; "NaN"/"Inf"/"-Inf" -> numbers; [] inside a mixed list
    -> None (an empty table)."""
    if isinstance(value, dict):
        return Struct({k: _from_kroger_json(v) for k, v in value.items()})
    if isinstance(value, str):
        return _SPECIAL_NUMBERS.get(value, value)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value)
    if not isinstance(value, list):
        return value
    if not value:
        return np.zeros(0)
    items = [_from_kroger_json(v) for v in value]
    if all(isinstance(v, bool) for v in items):
        return np.array(items, dtype=bool)
    if all(isinstance(v, (bool, float)) for v in items):
        return np.array(items, dtype=float)
    if all(isinstance(v, Struct) for v in items):
        return items
    if all(isinstance(v, str) for v in items):
        return items
    if all(isinstance(v, np.ndarray) and v.ndim == 1 and v.size > 0 for v in items):
        lengths = {v.size for v in items}
        if len(lengths) == 1:
            return np.vstack(items)
    if all(isinstance(v, list) and all(isinstance(e, str) for e in v) for v in items):
        if len({len(v) for v in items}) == 1:
            return items
    return [None if isinstance(v, np.ndarray) and v.size == 0 else v for v in items]


def read_kroger_json(path):
    """Read a KROGER JSON file (KROGER's kroger_json_write.m, :func:`write_kroger_json`)."""
    with open(path, encoding='utf-8') as handle:
        return _from_kroger_json(json.load(handle))


# --------------------------------------------------------------------------
# Defect database spreadsheets (KROGER Defect Database Template.xlsx)
# --------------------------------------------------------------------------

def _blank(value):
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, float):
        return np.isnan(value)
    return False


def _cell_number(value, default):
    if _blank(value):
        return default
    if isinstance(value, (int, float, bool)):
        return float(value)
    try:
        return float(str(value))
    except ValueError:
        return default


def _header_row(rows, first_header, sheet):
    for r, row in enumerate(rows):
        names = [str(v).strip().lower() if isinstance(v, str) else '' for v in row]
        if first_header in names:
            return r, list(row), names
    raise ValueError(f"defects_from_xlsx: no header row with '{first_header}' in the {sheet} sheet")


def _column(names, header, exact):
    for k, name in enumerate(names):
        if (name == header) if exact else name.startswith(header):
            return k
    return None


def defects_from_sheets(chargestate_rows, defect_rows):
    """Defect database source (0-based, for defects_db_load) from the rows of the
    Chargestates and Defects sheets of the KROGER Defect Database Template.

    Same rules as KROGER's core/defects_db_from_sheets.m: header rows found by
    'Chargestate Name' and 'Defect Names'; the Charge, dHo, degeneracy and
    optional prefactor columns by their headers; one column per element (dm)
    after them up to the first blank header, then one column per site type;
    cs_degen_factor_elec = electronic x spin degeneracy; complexes from the
    'Defect / Complex Class' and 'Defect A/B' columns.
    """
    row0, header, names = _header_row(chargestate_rows, 'chargestate name', 'Chargestates')
    col = Struct(name=_column(names, 'chargestate name', True), id=_column(names, 'defect id', False),
                 q=_column(names, 'charge', True), E=_column(names, 'dho', False),
                 elec=_column(names, 'electronic degeneracy', False), spin=_column(names, 'spin degeneracy', False),
                 config=_column(names, 'configurational degeneracy', False),
                 site_prefactor=_column(names, 'site prefactor', True), prefactor=_column(names, 'prefactor', True))
    if None in (col.name, col.id, col.q, col.E):
        raise ValueError('defects_from_xlsx: the Chargestates sheet needs the columns Chargestate Name, Defect ID, '
                         'Charge and dHo')
    known = [c for c in col.values() if c is not None]
    nxt = max(known) + 1
    element_columns = []
    while nxt < len(header) and not _blank(header[nxt]):
        element_columns.append(nxt)
        nxt += 1
    while nxt < len(header) and _blank(header[nxt]):
        nxt += 1
    site_columns = []
    while nxt < len(header) and not _blank(header[nxt]):
        site_columns.append(nxt)
        nxt += 1
    if not element_columns:
        raise ValueError('defects_from_xlsx: no element columns after the degeneracy columns of the Chargestates sheet')

    def cell(row, k, default=None):
        return row[k] if k is not None and k < len(row) else default

    data = [row for row in chargestate_rows[row0 + 1:]
            if not _blank(cell(row, col.name)) and isinstance(cell(row, col.q), (int, float)) and not _blank(cell(row, col.q))]
    source = Struct()
    source.element_names = [str(header[k]).strip() for k in element_columns]
    source.site_names = [str(header[k]).strip() for k in site_columns]
    source.cs_names = [str(cell(row, col.name)).strip() for row in data]
    source.cs_q = np.array([_cell_number(cell(row, col.q), np.nan) for row in data])
    source.cs_Eform = np.array([_cell_number(cell(row, col.E), np.nan) for row in data])
    defect_id = np.array([_cell_number(cell(row, col.id), np.nan) for row in data])
    source.cs_dm = np.array([[_cell_number(cell(row, k), 0.0) for k in element_columns] for row in data])
    source.cs_num_each_site = np.array([[_cell_number(cell(row, k), 0.0) for k in site_columns] for row in data])
    incomplete = np.isnan(source.cs_q) | np.isnan(source.cs_Eform) | np.isnan(defect_id)
    if np.any(incomplete):
        names = [source.cs_names[k] for k in np.flatnonzero(incomplete)]
        raise ValueError(f'defects_from_xlsx: {len(names)} chargestates have no charge, dHo or defect ID '
                         f'(first: {names[0]}); fill them in or delete their rows')
    elec = np.array([_cell_number(cell(row, col.elec), 1.0) if col.elec is not None else 1.0 for row in data])
    spin = np.array([_cell_number(cell(row, col.spin), 1.0) if col.spin is not None else 1.0 for row in data])
    config = np.array([_cell_number(cell(row, col.config), 1.0) if col.config is not None else 1.0 for row in data])
    source.cs_degen_factor_elec = elec * spin
    source.cs_degen_factor_config = config
    for key, field in (('site_prefactor', 'cs_site_prefactor'), ('prefactor', 'cs_tot_prefactor')):
        if col[key] is not None:
            values = np.array([_cell_number(cell(row, col[key]), np.nan) for row in data])
            if np.all(values > 0):
                source[field] = values

    drow0, dheader, dnames = _header_row(defect_rows, 'defect names', 'Defects')
    dcol = Struct(name=_column(dnames, 'defect names', True), lo=_column(dnames, 'cs index lo', False),
                  hi=_column(dnames, 'cs index hi', False), klass=_column(dnames, 'defect / complex class', False),
                  A=_column(dnames, 'defect a', True), B=_column(dnames, 'defect b', True))
    drows = [row for row in defect_rows[drow0 + 1:] if not _blank(cell(row, dcol.name))]
    source.defect_names = [str(cell(row, dcol.name)).strip() for row in drows]
    lo, hi, is_complex, constituents = [], [], [], []
    for k, row in enumerate(drows):
        members = np.flatnonzero(defect_id == k + 1)
        first = _cell_number(cell(row, dcol.lo), np.nan) if dcol.lo is not None else np.nan
        last = _cell_number(cell(row, dcol.hi), np.nan) if dcol.hi is not None else np.nan
        if np.isnan(first) and members.size:
            first = members.min() + 1
        if np.isnan(last) and members.size:
            last = members.max() + 1
        if np.isnan(first) or np.isnan(last):
            raise ValueError('defects_from_xlsx: a defect has no chargestates (cs index lo/hi or Defect ID)')
        lo.append(int(first) - 1)
        hi.append(int(last) - 1)
        klass = cell(row, dcol.klass)
        complex_ = isinstance(klass, str) and 'complex' in klass.lower()
        is_complex.append(complex_)
        constituents.append([int(_cell_number(cell(row, dcol.A), 0)), int(_cell_number(cell(row, dcol.B), 0))])
    source.cs_indices_lo = np.array(lo)
    source.cs_indices_hi = np.array(hi)
    source.defect_is_complex = np.array(is_complex, dtype=bool)
    ndef = len(drows)
    source.defect_constituents = [[source.defect_names[i - 1] if is_complex[k] and 1 <= i <= ndef else ''
                                   for i in constituents[k]] for k in range(ndef)]
    return source


def defects_from_xlsx(path):
    """Defect database source (0-based) from a spreadsheet in the layout of KROGER's
    workflow_helpers/KROGER Defect Database Template.xlsx (needs openpyxl);
    :func:`load_defects` normalizes it.  MATLAB: core/defects_db_from_xlsx.m."""
    try:
        import openpyxl
    except ImportError as error:
        raise ImportError('reading a defect database spreadsheet needs openpyxl (pip install openpyxl)') from error
    book = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
    chargestate_rows = [list(row) for row in book['Chargestates'].iter_rows(values_only=True)]
    defect_rows = [list(row) for row in book['Defects'].iter_rows(values_only=True)]
    return defects_from_sheets(chargestate_rows, defect_rows)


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
    lower = path.lower()
    if lower.endswith('.json'):
        with open(path, encoding='utf-8') as handle:
            payload = json.load(handle)
        if payload.get('format') == KROGER_JSON_TAG:
            # the KROGER (MATLAB) layout: 1-based indices, as in a .mat database
            data = _from_kroger_json(payload)
            if variable not in data:
                raise KeyError(f'{path} does not contain a database named {variable}')
            return data[variable], False
        data = load_json(path)
        if isinstance(data, Struct) and variable in data and not ('num_cs' in data or 'num_rxns' in data):
            data = data[variable]
        return data, True
    return load_mat(path, variable), False


def load_defects(path):
    """Load a KROGER defect database.

    Formats: a .mat file with the struct ``defects``, a KROGER JSON file
    (.json, :func:`save_defects`, shared with KROGER's defects_db_save.m), an
    older pyKROGER JSON file, or a spreadsheet in the layout of KROGER's
    workflow_helpers/KROGER Defect Database Template.xlsx (:func:`defects_from_xlsx`).
    A bare file name is also looked up in the pyKROGER data folder (a .mat
    name finds its JSON copy).  Index fields are 0-based in the result.
    """
    if str(path).lower().endswith(('.xlsx', '.xlsm')):
        from .defects_db import defects_db_load
        return defects_db_load(defects_from_xlsx(path))
    defects, zero_based = _database_from_file(path, 'defects')
    if not zero_based:
        defects = _normalize_defects(defects)
        _shift_indices(defects, _DEFECT_INDEX_FIELDS, True)
        # a database with one defect or one chargestate: its per-defect and
        # per-chargestate fields are still vectors (MATLAB stores them as scalars)
        for field in _VECTOR_FIELDS:
            if field in defects and np.ndim(defects[field]) == 0:
                defects[field] = np.atleast_1d(defects[field])
    return defects


_VECTOR_FIELDS = ('cs_q', 'cs_Eform', 'cs_ID', 'cs_indices_lo', 'cs_indices_hi', 'cs_degen_factor_elec',
                  'cs_degen_factor_config', 'cs_site_prefactor', 'cs_tot_prefactor', 'cs_Do', 'cs_Emigration',
                  'cs_is_placeholder', 'defect_is_complex', 'defect_num_cs_per', 'cs_diffusion_mediator_index')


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
    """Save a (0-based) defect database.

    .json: KROGER JSON (the plain-text format shared with KROGER's
    defects_db_save.m: the fields and 1-based indices of the .mat database);
    .mat: the struct ``defects`` with 1-based indices, for KROGER.
    """
    matlab = _shift_indices(Struct(defects), _DEFECT_INDEX_FIELDS, False)
    if str(path).lower().endswith('.mat'):
        save_mat(path, Struct(defects=matlab))
        return
    write_kroger_json(path, Struct(format=KROGER_JSON_TAG, description=description, defects=matlab))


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
    """Save a (0-based) reaction database.

    .json: KROGER JSON (the plain-text format shared with KROGER's
    rxns_save.m: the fields and 1-based species codes of the .mat database);
    .mat: the struct ``rxns`` with 1-based codes, for KROGER.
    """
    matlab = Struct(rxns)
    for field in _RXN_CODE_FIELDS:
        if field in matlab:
            codes = np.atleast_2d(np.asarray(matlab[field], dtype=np.int64))
            matlab[field] = np.where(codes == EMPTY_CODE, 0, np.where(codes >= 0, codes + 1, codes))
    if str(path).lower().endswith('.mat'):
        save_mat(path, Struct(rxns=matlab))
        return
    write_kroger_json(path, Struct(format=KROGER_JSON_TAG, description=description, rxns=matlab))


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
