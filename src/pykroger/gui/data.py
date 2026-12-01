"""Data of the KROGER windows without the windows (usable from scripts and
testable without a display): the item lists and data sets that the windows
plot (in the format of loops.loop_extract, drawn by plot_extracted), the
precipitate seeds and size grids, generation sources, and the problem helpers.
"""

import glob
import os
import re

import numpy as np

from ..kinetics import DK_generation_source, kinetic_network
from ..kinetics.precipitates import precips_setup, precips_size_distribution
from ..struct import Struct
from .values import gui_values

# Stand-in for the MATLAB base workspace: "To workspace" puts the problem or
# the plotted data here (pykroger.gui.workspace), "From workspace" reads it.
workspace = {}

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
KINETIC_QUANTITIES = ['Defect families', 'Chargestates and carriers', 'Fermi level', 'Element totals in defects',
                      'Precipitate number density', 'Precipitate mean radius', 'Atoms (units) in precipitates',
                      'Precipitate size distribution', 'Generation rates', 'Light intensity']
D3RP_QUANTITIES = ['Defect families vs depth', 'Chargestates and carriers vs depth', 'Bands and Fermi levels vs depth',
                   'Element chemical potentials vs depth', 'Precipitate number density vs depth',
                   'Precipitate mean radius vs depth', 'Atoms (units) in precipitates vs depth',
                   'Precipitate size distribution at a depth', 'Depth-integrated family totals vs time',
                   'Element totals vs time', 'Precipitate number density vs time at a depth']


# ---------------------------------------------------------------- the problem

def database_files(folder):
    """The defect databases of a data folder (JSON files holding a defect database)."""
    files = []
    for path in sorted(glob.glob(os.path.join(DATA, folder, '*.json'))):
        name = os.path.basename(path)
        if 'rxns' in name or 'grouping' in name:
            continue
        files.append(name)
    return files


def zero_fixed_defects(conditions, defects):
    """The defects that a problem fixes at zero concentration (= leaves out)."""
    num_defects = int(defects.num_defects)
    fixed = np.ravel(conditions.get('fixed_defects', []))
    if fixed.size != num_defects or 'fixed_defects_concentrations' not in conditions:
        return []
    concentrations = np.asarray(conditions.fixed_defects_concentrations, dtype=float)
    if concentrations.size == num_defects:
        is_zero = np.ravel(concentrations) == 0
    elif concentrations.ndim == 2 and concentrations.shape[1] == num_defects:
        is_zero = np.all(concentrations == 0, axis=0)
    else:
        return []
    names = list(defects.defect_names)
    return [names[k] for k in range(num_defects) if fixed[k] == 1 and is_zero[k]]


# ---------------------------------------------------------------- loop results

def listed_items(values):
    """The items (dimension 1 of a results table) that are not zero everywhere, and
    among them the positions of the largest ones (within 1e-3 of the largest, at most 8)."""
    values = np.asarray(values, dtype=float)
    num_items = values.shape[1]
    by_item = np.moveaxis(values, 1, 0).reshape(num_items, -1)
    by_item = np.where(np.isnan(by_item), 0, by_item)
    listed = np.flatnonzero(np.any(by_item != 0, axis=1))
    if listed.size == 0:
        listed = np.arange(num_items)
    biggest = np.max(np.abs(by_item[listed]), axis=1)
    order = np.argsort(-biggest, kind='stable')
    largest = order[biggest[order] >= 1e-3 * biggest[order[0]]] if biggest.size else order
    return listed, np.sort(largest[:8])


def dimension_labels(results):
    units = ['K'] + list(results.loop_units)
    return [f'{name} ({unit})' if unit else name for name, unit in zip(results.dimension_names, units)]


# ---------------------------------------------------------------- KROGER.SQ, KROGER.DK

def kinetic_element_rows(sol):
    """The elements that occur in the simulated defects."""
    return np.flatnonzero(np.any(np.asarray(sol.element_totals_defects) != 0, axis=1))


def kinetic_quantity_items(sol, quantity):
    """The items of a quantity (0-based quantity number as in QUANTITIES)."""
    if quantity == 0:
        return list(sol.fam_names)
    if quantity == 1:
        return list(sol.names)
    if quantity == 2:
        return ['EF']
    if quantity == 3:
        return [sol.element_names[k] for k in kinetic_element_rows(sol)]
    if quantity == 8:
        return list(sol.get('generation_names', []))
    if quantity == 9:
        return ['light intensity']
    return list(sol.get('precips_names', []))


def curves(sol, quantity, selected, x_choice, with_equilibrium):
    """The selected items of one quantity vs temperature (x_choice 0) or time (1)."""
    items = kinetic_quantity_items(sol, quantity)
    if 4 <= quantity <= 7 and 'precips_names' not in sol:
        raise ValueError('This run has no precipitates.')
    selected = list(selected)
    units = 'cm^-3'
    if quantity == 0:
        data = np.asarray(sol.Cfam)[selected].T
        label = 'defect families'
    elif quantity == 1:
        data = np.asarray(sol.c)[selected].T
        label = 'chargestates and carriers'
    elif quantity == 2:
        data = np.asarray(sol.EF, dtype=float).reshape(-1, 1)
        label = 'Fermi level'
        units = 'eV'
    elif quantity == 3:
        rows = kinetic_element_rows(sol)
        data = np.asarray(sol.element_totals_defects)[rows[selected]].T
        label = 'element totals in defects'
    elif quantity == 4:
        data = np.asarray(sol.precips_number)[selected].T
        label = 'precipitate number density'
    elif quantity == 5:
        data = np.asarray(sol.precips_mean_radius_nm)[selected].T
        label = 'precipitate mean radius'
        units = 'nm'
    elif quantity == 8:
        data = np.asarray(sol.generation_rates)[selected].T
        label = 'generation rates'
        units = 'cm^-3 s^-1'
    elif quantity == 9:
        data = np.asarray(sol.light_intensity, dtype=float).reshape(-1, 1)
        label = 'light intensity'
        units = 'relative'
    else:
        data = np.asarray(sol.precips_units)[selected].T
        label = 'atoms (units) in precipitates'
    names = [items[k] for k in selected]
    if with_equilibrium and 'c_equilibrium' in sol and quantity <= 2:
        if quantity == 0:
            equilibrium = np.column_stack([np.asarray(sol.c_equilibrium)[sol.fam_members[k]].sum(axis=0) for k in selected])
        elif quantity == 1:
            equilibrium = np.asarray(sol.c_equilibrium)[selected].T
        else:
            equilibrium = np.asarray(sol.EF_equilibrium, dtype=float).reshape(-1, 1)
        data = np.hstack([data, equilibrium])
        names = names + [name + ' (ambient equilibrium)' for name in names]
    extracted = Struct(data=data, fixed_names=[], fixed_values=[], separate_items=True, label=label, units=units)
    extracted['items'] = names
    if x_choice == 0:
        extracted.axis_names, extracted.axis_units, extracted.axis_values = ['T'], ['K'], [np.ravel(sol.T)]
    else:
        extracted.axis_names, extracted.axis_units, extracted.axis_values = ['t'], ['s'], [np.ravel(sol.t)]
    return extracted


def histogram(grid, cell_concentrations, type_index, x_choice, y_choice, fixed_names, fixed_values):
    """Size distribution of one precipitate type as a data set with bin edges."""
    distribution = precips_size_distribution(grid, cell_concentrations, type_index)
    extracted = Struct()
    if x_choice == 0:
        extracted.axis_names, extracted.axis_units = ['radius'], ['nm']
        extracted.axis_values = [distribution.radius_center_nm]
        extracted.bin_lower = distribution.radius_lower_nm
        extracted.bin_upper = distribution.radius_upper_nm
    else:
        extracted.axis_names, extracted.axis_units = ['size'], ['units']
        extracted.axis_values = [distribution.size_center]
        extracted.bin_lower = distribution.size_lower - 0.5
        extracted.bin_upper = distribution.size_upper + 0.5
    if y_choice == 0:
        extracted.data, extracted.units = distribution.number_per_cell, 'cm^-3 per size cell'
    elif y_choice == 1:
        extracted.data, extracted.units = distribution.number_per_unit_size, 'cm^-3 per unit of size'
    else:
        extracted.data, extracted.units = distribution.number_per_nm, 'cm^-3 nm^-1'
    extracted.fixed_names = list(fixed_names) + ['total', 'mean radius (nm)']
    extracted.fixed_values = list(fixed_values) + [distribution.number_total, distribution.mean_radius_nm]
    extracted['items'] = [distribution.name]
    extracted.separate_items = False
    extracted.label = f'size distribution of {distribution.name}'
    return extracted


def precips_list(precips):
    if precips is None:
        return []
    return [p.copy() for p in precips] if isinstance(precips, (list, tuple)) else [precips.copy()]


def size_grid(precips, grid_values):
    """Size grid of the first precipitate type: [explicit sizes, max size, bin ratio]."""
    if np.size(grid_values) != 3:
        raise ValueError('Give the size grid as three numbers: explicit sizes, max size, bin ratio.')
    precips = precips_list(precips)
    precips[0].N_explicit = int(round(grid_values[0]))
    precips[0].N_max = float(grid_values[1])
    precips[0].bin_ratio = float(grid_values[2])
    return precips


def seed_cells(defects, conditions, rxns, precips, T, seed_density, seed_size):
    """Initial cell populations with seed_density precipitates of seed_size units (first type)."""
    model = kinetic_network(defects, conditions, T, rxns)
    cells = precips_setup(precips, model, defects)
    seed = np.zeros(sum(c.nz for c in cells))
    matches = np.flatnonzero((cells[0].cell_a <= seed_size) & (cells[0].cell_b >= seed_size))
    if matches.size == 0:
        raise ValueError(f'The seed size is outside the size grid of {cells[0].name}.')
    seed[cells[0].off + matches[0]] = seed_density
    return seed


def generation_sources(rows):
    """Generation sources from the table rows that have a name."""
    sources = []
    for name, species, coefficients, rate, time_on, time_off in rows:
        name = str(name).strip()
        if not name:
            continue
        # species separated by ' + ' (with spaces: names can hold + in their charge)
        species = [s.strip() for s in re.split(r'\s+\+\s+', str(species).strip())]
        coefficients = gui_values(str(coefficients), f'Coefficients of {name}', 'optional')
        if coefficients.size == 0:
            coefficients = np.ones(len(species))
        rate, time_on, time_off = (_cell_number(v) for v in (rate, time_on, time_off))
        if time_off > time_on:
            sources.append(DK_generation_source(name, species, coefficients, [time_on, time_off], [rate, rate]))
        else:
            sources.append(DK_generation_source(name, species, coefficients, [], rate))
    return sources


def optical_transitions(rows):
    return [Struct(occupied=str(a).strip(), empty=str(b).strip()) for a, b in rows if str(a).strip() and str(b).strip()]


def _cell_number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return 0.0 if np.isnan(number) else number


# ---------------------------------------------------------------- KROGER.D3RP1D

def d3rp_element_rows(result, element_names):
    """The elements that occur in the simulated defects."""
    totals = np.asarray(result.get('element_totals', np.zeros((0, 0))))
    if totals.ndim == 2 and totals.shape[0] == len(element_names):
        return np.flatnonzero(np.any(totals != 0, axis=1))
    return np.arange(len(element_names))


def d3rp_quantity_items(result, element_names, quantity):
    if quantity in (0, 8):
        return list(result.fam_names)
    if quantity == 1:
        return list(result.names)
    if quantity == 2:
        return ['EC', 'EV', 'EFn', 'EFp']
    if quantity in (3, 9):
        return [element_names[k] for k in d3rp_element_rows(result, element_names)]
    return [grid.name for grid in result.get('precips_size_grid', [])]


def _extracted(data, axis_name, axis_units, axis_values, items, label, units, fixed_names=(), fixed_values=()):
    extracted = Struct(data=np.asarray(data, dtype=float), axis_names=[axis_name], axis_units=[axis_units],
                       axis_values=[np.ravel(axis_values)], fixed_names=list(fixed_names), fixed_values=list(fixed_values),
                       separate_items=True, label='KROGER.D3RP1D: ' + label, units=units)
    extracted['items'] = list(items)
    return extracted


def profiles(result, element_names, quantity, selected, output):
    """Profiles vs depth at one output time, one curve per selected item."""
    profile = result.prof[output]
    items = d3rp_quantity_items(result, element_names, quantity)
    selected = list(selected)
    units = 'cm^-3'
    if quantity == 0:
        data, label = np.asarray(profile.Cfam)[:, selected], 'defect families'
    elif quantity == 1:
        data, label = np.asarray(profile.C)[:, selected], 'chargestates and carriers'
    elif quantity == 2:
        bands = np.column_stack([profile.EC, profile.EV, profile.EFn, profile.EFp])
        data, label, units = bands[:, selected], 'bands and Fermi levels', 'eV'
    elif quantity == 3:
        rows = d3rp_element_rows(result, element_names)
        data, label, units = np.asarray(profile.mu)[:, rows[selected]], 'element chemical potentials', 'eV'
    elif 'precips_number' not in profile:
        raise ValueError('This run has no precipitates.')
    elif quantity == 4:
        data, label = np.asarray(profile.precips_number)[:, selected], 'precipitate number density'
    elif quantity == 5:
        data, label, units = np.asarray(profile.precips_mean_radius_nm)[:, selected], 'precipitate mean radius', 'nm'
    else:
        data, label = np.asarray(profile.precips_units)[:, selected], 'atoms (units) in precipitates'
    return _extracted(data, 'depth', 'um', profile.depth_um, [items[k] for k in selected], label, units, ['t'],
                      [np.ravel(result.t)[output]])


def time_series(result, element_names, quantity, selected, depth_um):
    """Depth-integrated totals, or precipitates at one depth, vs time."""
    items = d3rp_quantity_items(result, element_names, quantity)
    selected = list(selected)
    fixed_names, fixed_values = [], []
    if quantity == 8:
        data, label, units = np.asarray(result.areal_fam)[selected].T, 'depth-integrated family totals', 'cm^-2'
    elif quantity == 9:
        rows = d3rp_element_rows(result, element_names)
        data = np.asarray(result.element_totals)[rows[selected]].T
        label, units = 'element totals relative to the perfect crystal', 'cm^-2'
    else:
        if 'precips_number' not in result.prof[0]:
            raise ValueError('This run has no precipitates.')
        data = np.zeros((len(result.prof), len(selected)))
        for output, profile in enumerate(result.prof):
            node = int(np.argmin(np.abs(np.asarray(profile.depth_um) - depth_um)))
            data[output] = np.asarray(profile.precips_number)[node, selected]
        label, units = 'precipitate number density', 'cm^-3'
        fixed_names, fixed_values = ['depth (um)'], [depth_um]
    return _extracted(data, 't', 's', result.t, [items[k] for k in selected], label, units, fixed_names, fixed_values)


def size_distribution(result, type_index, output, depth_um, x_choice, y_choice):
    """Size distribution of one precipitate type at the node nearest a depth."""
    if 'precips_size_grid' not in result:
        raise ValueError('This run has no precipitates.')
    profile = result.prof[output]
    node = int(np.argmin(np.abs(np.asarray(profile.depth_um) - depth_um)))
    grid = result.precips_size_grid[type_index]
    cells = np.asarray(profile.C)[node, np.asarray(result.precips_index)[np.asarray(grid.variable_index, dtype=int)]]
    return histogram(result.precips_size_grid, cells, type_index, x_choice, y_choice, ['t', 'depth (um)'],
                     [np.ravel(result.t)[output], np.asarray(profile.depth_um)[node]])
