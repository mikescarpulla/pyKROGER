"""Loops of 0D KROGER calculations over input variables, and helpers for setting up problems.

MATLAB: core/KROGER_loop_calculation.m, KROGER_loop_solve_point.m,
KROGER_loop_apply_values.m, KROGER_loop_extract.m, KROGER_loop_export.m,
KROGER_results_file.m, group_defects.m, defect_groups_from_patterns.m,
KROGER_set_fixed_defect_concentration.m, KROGER_set_fixed_element_total.m,
KROGER_elements_in_defects.m, contains_element.m, report_check.m.

Indices are 0-based (defect numbers in a grouping, items, fixed indices).
"""

import itertools
import os
import re
import tempfile
import warnings

import numpy as np

from .equilibrium import EQ
from .fullquench import FQ
from .io import load_json, load_mat, save_json
from .struct import Struct


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

def report_check(label, error_value, tolerance):
    """Prints one PASS/FAIL line of a verification; returns True when it passes."""
    passed = bool(error_value <= tolerance)
    tag = 'PASS' if passed else 'FAIL'
    print(f'  [{tag}] {label:<62s} {error_value:10.3e}  (tolerance {tolerance:.1e})')
    return passed


def _names(value):
    if isinstance(value, str):
        return [value]
    return [str(v) for v in value]


def set_fixed_defect_concentration(conditions, defects, defect_names, concentrations):
    """Fixes the total concentration of one or more defects (summed over chargestates, cm^-3).

    concentrations: one per defect (a scalar is used for all); 0 removes the
    defect from the calculation; NaN releases it again.  Works with
    T-independent fixed concentrations (one entry per defect) and with
    T-dependent ones (one row per temperature).  Returns conditions (changed
    in place).  Usable as the apply function of a loop variable.
    """
    defect_names = _names(defect_names)
    concentrations = np.atleast_1d(np.asarray(concentrations, dtype=float))
    if concentrations.size == 1:
        concentrations = np.full(len(defect_names), concentrations[0])
    all_names = list(defects.defect_names)
    num_defects = int(defects.num_defects)
    fixed = np.atleast_1d(np.asarray(conditions.get('fixed_defects', []), dtype=float)).ravel()
    if fixed.size != num_defects:
        fixed = np.zeros(num_defects)
    conditions.fixed_defects = fixed.copy()
    values = np.asarray(conditions.get('fixed_defects_concentrations', 0), dtype=float)
    has_column = values.ndim == 1 and values.size == num_defects
    has_rows = values.ndim == 2 and values.shape == (int(conditions.num_T_equilibrium), num_defects)
    if not has_column and not has_rows:
        values = np.zeros(num_defects)
        has_column = True
    values = values.copy()
    for name, value in zip(defect_names, concentrations):
        if name not in all_names:
            raise ValueError(f'set_fixed_defect_concentration: defect {name} is not in the database')
        column = all_names.index(name)
        released = np.isnan(value)
        conditions.fixed_defects[column] = 0 if released else 1
        if released:
            value = 0.0
        if has_column:
            values[column] = value
        else:
            values[:, column] = value
    conditions.fixed_defects_concentrations = values
    conditions.num_fixed_defects = int(np.sum(conditions.fixed_defects))
    return conditions


def set_fixed_element_total(conditions, defects, element_names, totals):
    """Fixes the total concentration of one or more elements (cm^-3), solved by Newton.

    totals: one per element; NaN releases the element again (its chemical
    potential is then the one in muT_equilibrium).  Returns conditions.
    Usable as the apply function of a loop variable::

        apply = lambda c, d, value: set_fixed_element_total(c, d, 'Sn', value)
    """
    element_names = _names(element_names)
    totals = np.atleast_1d(np.asarray(totals, dtype=float))
    all_names = list(defects.element_names)
    num_elements = int(defects.num_elements)
    flag = np.atleast_1d(np.asarray(conditions.get('fixed_conc_flag', []), dtype=float)).ravel()
    if flag.size != num_elements:
        flag = np.zeros(num_elements)
    values = np.atleast_1d(np.asarray(conditions.get('fixed_conc_values', []), dtype=float)).ravel()
    if values.size != num_elements:
        values = np.zeros(num_elements)
    flag = flag.copy()
    values = values.copy()
    for name, total in zip(element_names, totals):
        if name not in all_names:
            raise ValueError(f'set_fixed_element_total: element {name} is not in the database')
        column = all_names.index(name)
        if np.isnan(total):
            flag[column] = 0
            values[column] = 0
        else:
            flag[column] = 1
            values[column] = total
    conditions.fixed_conc_flag = flag
    conditions.fixed_conc_values = values
    conditions.indices_of_fixed_elements = [int(i) for i in np.flatnonzero(flag == 1)]
    conditions.num_fixed_elements = len(conditions.indices_of_fixed_elements)
    if conditions.num_fixed_elements > 0:
        conditions.search_method_flag = 'Newton'
    return conditions


def elements_in_defects(defects, excluded_defect_names=()):
    """Boolean array (one per element): the element occurs in a defect that is not excluded."""
    excluded = set(_names(excluded_defect_names)) if excluded_defect_names else set()
    present = np.zeros(int(defects.num_elements), dtype=bool)
    cs_dm = np.asarray(defects.cs_dm)
    for k, name in enumerate(defects.defect_names):
        if name in excluded:
            continue
        idx = np.arange(int(defects.cs_indices_lo[k]), int(defects.cs_indices_hi[k]) + 1)
        present = present | np.any(cs_dm[idx, :] != 0, axis=0)
    return present


def contains_element(solution, defects, element_index):
    """Fraction of an element's total held by each chargestate and each defect.

    Returns (defects_with_element_fraction, cs_with_element_fraction,
    defects_with_element_names, cs_with_element_names); element_index 0-based.
    """
    cs_dm = np.asarray(defects.cs_dm, dtype=float)
    cs_index = np.flatnonzero(cs_dm[:, element_index] != 0)
    defect_index = np.unique(np.asarray(defects.cs_ID)[cs_index])
    cs_conc = np.atleast_2d(solution.cs)
    weights = cs_dm[cs_index, element_index]
    element_sum = (cs_conc[:, cs_index] * weights[None, :]).sum(axis=1)
    cs_fraction = cs_conc[:, cs_index] / element_sum[:, None]
    defect_fraction = np.zeros((cs_conc.shape[0], defect_index.size))
    for i, k in enumerate(defect_index):
        idx = np.arange(int(defects.cs_indices_lo[k]), int(defects.cs_indices_hi[k]) + 1)
        atoms = (cs_conc[:, idx] * cs_dm[idx, element_index][None, :]).sum(axis=1)
        defect_fraction[:, i] = atoms / element_sum
    defect_names = [defects.defect_names[k] for k in defect_index]
    cs_names = [defects.cs_names[k] for k in cs_index]
    return defect_fraction, cs_fraction, defect_names, cs_names


# --------------------------------------------------------------------------
# defect groups
# --------------------------------------------------------------------------

def group_defects(defect_concentrations, grouping):
    """Sums defect concentrations into groups.

    grouping.group_together_columns: num_groups x max_members, 0-based
    defect numbers of each group, padded with -1; grouping.group_names.
    defect_concentrations: rows x num_defects.  Returns rows x num_groups.
    """
    defect_concentrations = np.atleast_2d(defect_concentrations)
    columns = np.atleast_2d(np.asarray(grouping.group_together_columns, dtype=int))
    grouped = np.zeros((defect_concentrations.shape[0], columns.shape[0]))
    for g in range(columns.shape[0]):
        members = columns[g, columns[g, :] >= 0]
        grouped[:, g] = defect_concentrations[:, members].sum(axis=1)
    return grouped


def defect_groups_from_patterns(defects, group_names, name_patterns):
    """Defect grouping from regular expressions on the defect names.

    Example (Ga2O3): ``defect_groups_from_patterns(defects, ['V_Ga', 'V_Ga-V_O'],
    [r'^V_\\{Ga[^-]*$', r'^V_\\{Ga.*-.*V_\\{O'])``.
    """
    names = list(defects.defect_names)
    members = []
    for group_name, pattern in zip(group_names, name_patterns):
        found = [i for i, name in enumerate(names) if re.search(pattern, name)]
        if not found:
            warnings.warn(f'defect_groups_from_patterns: no defect matches the pattern for group {group_name}')
        members.append(found)
    max_members = max([len(m) for m in members] + [1])
    columns = -np.ones((len(group_names), max_members), dtype=int)
    for g, found in enumerate(members):
        columns[g, :len(found)] = found
    grouping = Struct()
    grouping.group_together_columns = columns
    grouping.group_names = list(group_names)
    grouping.num_groups = len(group_names)
    return grouping


def load_grouping(path):
    """Load a KROGER grouping file (.mat, 1-based, zero-padded) or pyKROGER JSON (0-based)."""
    if str(path).lower().endswith('.json'):
        return load_json(path)
    raw = load_mat(path)
    grouping = Struct()
    columns = np.atleast_2d(np.asarray(raw.group_together_columns, dtype=float)).astype(int)
    grouping.group_together_columns = np.where(columns > 0, columns - 1, -1)
    grouping.group_names = _names(raw.group_names)
    grouping.num_groups = int(raw.get('num_groups', columns.shape[0]))
    return grouping


# --------------------------------------------------------------------------
# results files
# --------------------------------------------------------------------------

def results_file(action, file_name):
    """Results files of the KROGER calculations.

    ``results_file('default', base_name)``: base_name in the current folder
    when it can be written to and is not inside the pyKROGER package, else in
    the user's home folder or the temporary folder.
    ``results_file('check', file_name)``: raises, before a calculation starts,
    when the file cannot be written.
    """
    if action == 'default':
        package_root = os.path.dirname(os.path.abspath(__file__))
        candidates = [os.getcwd(), os.path.expanduser('~'), tempfile.gettempdir()]
        if os.path.abspath(os.getcwd()).lower().startswith(package_root.lower()):
            candidates = candidates[1:]
        for folder in candidates:
            if folder and _is_writable(folder):
                return os.path.join(folder, file_name)
        return os.path.join(tempfile.gettempdir(), file_name)
    if action == 'check':
        if not file_name:
            raise ValueError('Give a results file.')
        folder = os.path.dirname(file_name) or os.getcwd()
        if not os.path.isdir(folder):
            raise OSError(f'Cannot save the results to {file_name}: the folder {folder} does not exist. Choose another results file.')
        if not _is_writable(folder):
            raise OSError(f'Cannot save the results to {file_name}: the folder {folder} cannot be written to. Choose another results file.')
        if os.path.exists(file_name):
            try:
                with open(file_name, 'a'):
                    pass
            except OSError as error:
                raise OSError(f'Cannot save the results to {file_name}: the file exists and cannot be overwritten.') from error
        return file_name
    raise ValueError(f'results_file: unknown action {action}')


def _is_writable(folder):
    try:
        with tempfile.NamedTemporaryFile(dir=folder, prefix='KROGER_write_test_', delete=True):
            pass
        return True
    except OSError:
        return False


def save_results(file_name, results):
    """Save results to .json (pyKROGER JSON) or .mat (MATLAB; struct ``results``)."""
    if str(file_name).lower().endswith('.mat'):
        from .io import save_mat
        save_mat(file_name, {'results': results})
    else:
        save_json(file_name, results, 'pyKROGER loop results')


# --------------------------------------------------------------------------
# loops
# --------------------------------------------------------------------------

def _default_options(options):
    options = Struct(options or {})
    options.setdefault('fullquench_flag', 'On')
    options.setdefault('save_file', '')
    options.setdefault('quiet_flag', 'Off')
    grouping = options.get('grouping')
    options.hasGrouping = grouping is not None and not (isinstance(grouping, (str, list)) and len(grouping) == 0)
    if options.hasGrouping and isinstance(grouping, str):
        options.grouping = load_grouping(grouping)
    return options


def _table_names(stage, options):
    tables = ['cs', 'defects', 'carriers']
    if options.hasGrouping:
        tables.append('groups')
    if stage == 'equilibrium':
        tables.append('elements')
    return tables


def loop_apply_values(conditions, defects, loop_variables, loop_index):
    """Applies one combination of loop-variable values (loop_index[k] selects
    loop_variables[k]['values'][loop_index[k]]) to a copy of conditions.

    Each loop variable has either ``apply`` (a function
    ``conditions = apply(conditions, defects, value)``) or ``field`` (a
    conditions field set to the value) with an optional ``index`` (the
    element(s) of that field to set).
    """
    point_conditions = conditions.copy()
    for variable, index in zip(loop_variables, loop_index):
        value = np.asarray(variable['values'])[index]
        apply = variable.get('apply')
        field_index = variable.get('index')
        if apply is not None and not (isinstance(apply, str) and apply == ''):
            result = apply(point_conditions, defects, value)
            if result is not None:
                point_conditions = result
        elif field_index is not None and not (np.size(field_index) == 0):
            field_value = np.array(point_conditions[variable['field']], dtype=float, copy=True)
            field_value[field_index] = value
            point_conditions[variable['field']] = field_value
        else:
            point_conditions[variable['field']] = value
    return point_conditions


def _tables(solution, options, is_equilibrium):
    tables = Struct()
    tables.cs = solution.cs
    tables.defects = solution.defects
    tables.carriers = np.column_stack([solution.EFn, solution.n, solution.p, solution.sth1, solution.sth2])
    if options.hasGrouping:
        tables.groups = group_defects(solution.defects, options.grouping)
    if is_equilibrium:
        tables.elements = solution.element_totals
    return tables


def _nan_tables(num_T, defects, options, is_equilibrium):
    tables = Struct()
    tables.cs = np.full((num_T, int(defects.num_cs)), np.nan)
    tables.defects = np.full((num_T, int(defects.num_defects)), np.nan)
    tables.carriers = np.full((num_T, 5), np.nan)
    if options.hasGrouping:
        tables.groups = np.full((num_T, np.atleast_2d(options.grouping.group_together_columns).shape[0]), np.nan)
    if is_equilibrium:
        tables.elements = np.full((num_T, int(defects.num_elements)), np.nan)
    return tables


def loop_solve_point(conditions, defects, loop_variables, loop_index, options):
    """Solves one point of a loop (EQ and, if fullquench_flag is 'On', FQ).

    A point whose solve fails gets NaN tables, ok = False and the error
    message.
    """
    options = _default_options(options) if 'hasGrouping' not in options else options
    num_T = np.atleast_1d(conditions.T_equilibrium).size
    point = Struct(ok=True, message='')
    point_conditions = loop_apply_values(conditions, defects, loop_variables, loop_index)
    try:
        equilibrium = EQ(point_conditions, defects)
        point.equilibrium = _tables(equilibrium, options, True)
        if options.fullquench_flag == 'On':
            point.fullquench = _tables(FQ(equilibrium, point_conditions, defects), options, False)
    except Exception as error:  # a failed point is recorded, not fatal
        point.ok = False
        point.message = str(error)
        point.equilibrium = _nan_tables(num_T, defects, options, True)
        if options.fullquench_flag == 'On':
            point.fullquench = _nan_tables(num_T, defects, options, False)
    return point


def loop_calculation(conditions, defects, loop_variables=None, options=None):
    """Series of 0D KROGER calculations looped over one or more input variables.

    loop_variables: list of dicts (outermost first) with ``name``,
    ``values``, optional ``units``, and either ``apply`` (function
    ``conditions = apply(conditions, defects, value)``) or ``field`` (with
    optional ``index``).  None or [] runs the single problem.
    options: ``fullquench_flag`` ('On'), ``grouping`` (a grouping Struct or
    file name), ``save_file`` ('' = do not save; .json or .mat),
    ``quiet_flag`` ('Off').

    Returns a Struct: T, loop_names, loop_units, loop_values,
    dimension_names (['T', X, Y, ...]), equilibrium and fullquench tables
    of shape (num_T, num_items, num_X, num_Y, ...) for cs, defects, groups,
    carriers ([EF n p sth1 sth2]) and elements (equilibrium only),
    item_names, item_units, ok (num_X, num_Y, ...), messages, and the inputs.
    """
    loop_variables = list(loop_variables or [])
    options = _default_options(options)
    T = np.atleast_1d(np.asarray(conditions.T_equilibrium, dtype=float))
    if T.size == 0:
        raise ValueError('loop_calculation: conditions.T_equilibrium holds no temperatures')
    if options.save_file:
        results_file('check', options.save_file)
    num_T = T.size
    loop_sizes = tuple(len(np.atleast_1d(v['values'])) for v in loop_variables)
    stages = ['equilibrium'] + (['fullquench'] if options.fullquench_flag == 'On' else [])
    num_items = {'cs': int(defects.num_cs), 'defects': int(defects.num_defects), 'carriers': 5,
                 'elements': int(defects.num_elements)}
    if options.hasGrouping:
        num_items['groups'] = np.atleast_2d(options.grouping.group_together_columns).shape[0]
    holder = Struct()
    for stage in stages:
        holder[stage] = Struct()
        for table in _table_names(stage, options):
            holder[stage][table] = np.zeros((num_T, num_items[table]) + loop_sizes)
    ok = np.ones(loop_sizes, dtype=bool)
    messages = np.empty(loop_sizes, dtype=object)
    num_points = int(np.prod(loop_sizes)) if loop_sizes else 1
    for point_number, loop_index in enumerate(itertools.product(*[range(n) for n in loop_sizes]), start=1):
        if options.quiet_flag != 'On':
            print(f'KROGER loop: point {point_number} of {num_points}')
        point = loop_solve_point(conditions, defects, loop_variables, loop_index, options)
        ok[loop_index] = point.ok
        messages[loop_index] = point.message
        for stage in stages:
            for table in _table_names(stage, options):
                holder[stage][table][(slice(None), slice(None)) + tuple(loop_index)] = point[stage][table]

    results = Struct()
    results.T = T
    results.loop_names = [v['name'] for v in loop_variables]
    results.loop_units = [v.get('units', '') or '' for v in loop_variables]
    results.loop_values = [np.atleast_1d(np.asarray(v['values'], dtype=float)) for v in loop_variables]
    results.dimension_names = ['T'] + results.loop_names
    for stage in stages:
        results[stage] = holder[stage]
    results.item_names = Struct(cs=list(defects.cs_names), defects=list(defects.defect_names),
                                carriers=['EF', 'n', 'p', 'sth1', 'sth2'], elements=list(defects.element_names))
    if options.hasGrouping:
        results.item_names.groups = list(options.grouping.group_names)
    results.item_units = Struct(cs='cm^-3', defects='cm^-3', groups='cm^-3', carriers='eV (EF), cm^-3',
                                elements='cm^-3')
    results.ok = ok
    results.messages = messages.ravel().tolist() if loop_sizes else [point.message]
    results.conditions = conditions
    stored_variables = []
    for v in loop_variables:
        entry = Struct(v)
        if callable(entry.get('apply')):
            entry.apply = getattr(entry.apply, '__qualname__', repr(entry.apply))
        stored_variables.append(entry)
    results.loop_variables = stored_variables
    results.options = options
    if not np.all(ok):
        warnings.warn(f'loop_calculation: {int(np.sum(~ok))} of {num_points} points failed; their results are NaN '
                      '(see results.messages)')
    if options.save_file:
        save_results(options.save_file, results)
        print(f'KROGER loop results saved to {options.save_file}')
    return results


def loop_extract(results, stage, table, items, axis_dimensions, fixed_indices=None, combine='sum'):
    """Reduces loop results to a 1D, 2D or higher-dimensional data set.

    items: item number(s) (0-based) or name(s).  axis_dimensions: kept
    dimensions numbered as results.dimension_names (0 = T, 1 = first loop
    variable, ...).  fixed_indices: index at which every other dimension is
    held (default 0 each).  combine: 'sum' or 'separate'.
    Returns a Struct with data, separate_items, axis_names, axis_units,
    axis_values, fixed_names, fixed_values, items, label, units.
    """
    table_data = results[stage][table]
    item_names = list(results.item_names[table])
    if isinstance(items, str) or (isinstance(items, (list, tuple)) and items and isinstance(items[0], str)):
        item_numbers = []
        for name in _names(items):
            if name not in item_names:
                raise ValueError(f'loop_extract: no item {name} in table {table}')
            item_numbers.append(item_names.index(name))
    else:
        item_numbers = [int(i) for i in np.atleast_1d(items)]
    axis_dimensions = [int(a) for a in np.atleast_1d(axis_dimensions)]
    dimension_names = list(results.dimension_names)
    num_dimensions = len(dimension_names)
    dimension_values = [results.T] + list(results.loop_values)
    dimension_units = ['K'] + list(results.loop_units)
    if fixed_indices is None or len(fixed_indices) == 0:
        fixed_indices = [0] * num_dimensions
    separate = combine == 'separate'
    groups = [[i] for i in item_numbers] if separate else [item_numbers]
    kept_sizes = [dimension_values[a].size for a in axis_dimensions]
    data = np.zeros(tuple(kept_sizes) + (len(groups),)) if kept_sizes else np.zeros((1, len(groups)))
    for g, selected in enumerate(groups):
        summed = table_data[:, selected, ...].sum(axis=1)
        index = [fixed_indices[d] for d in range(num_dimensions)]
        for a in axis_dimensions:
            index[a] = slice(None)
        reduced = summed[tuple(index)]
        # the remaining axes are in increasing dimension order: put them in the requested order
        remaining = sorted(axis_dimensions)
        reduced = np.transpose(reduced, [remaining.index(a) for a in axis_dimensions]) if len(remaining) > 1 else reduced
        if kept_sizes:
            data[..., g] = reduced
        else:
            data[0, g] = reduced
    extracted = Struct()
    extracted.data = data
    extracted.separate_items = separate
    extracted.axis_names = [dimension_names[a] for a in axis_dimensions]
    extracted.axis_units = [dimension_units[a] for a in axis_dimensions]
    extracted.axis_values = [dimension_values[a] for a in axis_dimensions]
    held = [d for d in range(num_dimensions) if d not in axis_dimensions]
    extracted.fixed_names = [dimension_names[d] for d in held]
    extracted.fixed_values = [dimension_values[d][fixed_indices[d]] for d in held]
    extracted['items'] = [item_names[i] for i in item_numbers]
    if separate:
        extracted.label = f'{stage} {table}'
    else:
        extracted.label = f'{stage} {table} ' + ' + '.join(item_names[i] for i in item_numbers)
    extracted.units = results.item_units[table]
    return extracted


def loop_export(extracted, file_name):
    """Saves a data set from :func:`loop_extract` (.json, .mat, or ASCII .txt/.dat/.csv)."""
    extension = os.path.splitext(file_name)[1].lower()
    if extension == '.json':
        save_json(file_name, extracted, 'pyKROGER extracted loop data')
        return
    if extension == '.mat':
        from .io import save_mat
        save_mat(file_name, {'extracted': extracted})
        return
    separator = ',' if extension == '.csv' else '\t'
    lines = [f'% {extracted.label} ({extracted.units})']
    for name, value in zip(extracted.fixed_names, extracted.fixed_values):
        lines.append(f'% held: {name} = {value}' if isinstance(value, str) else f'% held: {name} = {value:.6g}')
    num_axes = len(extracted.axis_names)
    item_labels = list(extracted['items']) if extracted.get('separate_items') else [extracted.label]
    num_items = len(item_labels)

    def table_lines(table):
        return [separator.join(f'{v:.8g}' for v in row) for row in np.atleast_2d(table)]

    if 'bin_lower' in extracted and num_axes == 1:
        lines.append(f'% columns: {extracted.axis_names[0]} ({extracted.axis_units[0]}) of the bin centre, lower and upper '
                     f'bin edges{separator}{separator.join(item_labels)}')
        table = np.column_stack([extracted.axis_values[0], extracted.bin_lower, extracted.bin_upper,
                                 np.reshape(extracted.data, (-1, num_items))])
        lines.extend(table_lines(table))
    elif num_axes == 1:
        lines.append(f'% columns: {extracted.axis_names[0]} ({extracted.axis_units[0]}){separator}{separator.join(item_labels)}')
        lines.extend(table_lines(np.column_stack([extracted.axis_values[0], np.reshape(extracted.data, (-1, num_items))])))
    elif num_axes == 2:
        lines.append(f'% rows: {extracted.axis_names[0]} ({extracted.axis_units[0]}); columns: {extracted.axis_names[1]} '
                     f'({extracted.axis_units[1]}); first row = {extracted.axis_names[1]} values, first column = '
                     f'{extracted.axis_names[0]} values')
        for item in range(num_items):
            if extracted.get('separate_items'):
                lines.append(f'% item: {item_labels[item]}')
            top = np.concatenate(([np.nan], extracted.axis_values[1]))
            body = np.column_stack([extracted.axis_values[0], extracted.data[:, :, item]])
            lines.extend(table_lines(np.vstack([top, body])))
    else:
        raise ValueError('loop_export: ASCII export needs one or two axes; save higher-dimensional data as .json or .mat')
    with open(file_name, 'w', newline='') as handle:
        handle.write('\r\n'.join(lines) + '\r\n')
