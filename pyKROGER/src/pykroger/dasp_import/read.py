"""Reading the output of DASP (Defect and Dopant ab-initio Simulation Package, Shiyou Chen's group;
Huang et al., J. Semicond. 43, 042101 (2022); Hongzhiwei Technology).

DASP is a commercial code with no public source, so this reader follows the
formats its manual documents (DASP documentation, Hongzhiwei Technology,
2023-11-29: chapters 3 Input and 4 Output).  Every DASP output it reads is
plain text, so it needs nothing beyond pyKROGER.

:func:`read_dasp` takes a DASP run folder (the one holding ``dasp.in``, with
``ddc/``, ``tsc/`` and ``dec/`` under it) or the ``DefectParams.txt`` file
itself, and returns a plain dict (format "KROGER DASP read 1"), which
:func:`save_dasp_read` writes as JSON and :func:`load_dasp_read` reads back.

What DASP writes and what the read holds
----------------------------------------
``ddc/DefectParams.txt`` (DDC module input, made by DEC; the core of the read)
  line 1: growth and working temperatures (K); line 2: electron and hole
  effective masses (m0, geometric means over x, y, z); line 3: band gap
  (eV, of the DEC calculation); then one line per defect with 21 strings:
  name, Nsites (sites per volume, cm^-3), the degeneracy factor of q = 0,
  then for q = +1 ... +4 and -1 ... -4 the transition level (0/q) (eV above
  the VBM) followed by the degeneracy factor of q, and last the formation
  energies of the neutral defect at the chemical potential points p1 and
  p2.  A charge state DASP did not compute has x for its level and factor.
  From these, the formation energy of charge q at EF (above the VBM) is
  Eform(q) = Eform(0) - q * level(0/q) + q * EF.
``dasp.in``
  epsilon (static dielectric constant), Eg_real, impurity, correction,
  level, ddc_temperature, ddc_mass and ddc_path (the numbers of the two
  chemical potential points of the TSC module that DDC runs between).
``tsc/``
  chemical potentials (eV, relative to the elemental phases, as in KROGER)
  of the points of the stable region: ``3d-figures/stable_recalc.out``,
  ``3d-figures/stable.out``, ``2d-figures/stable_recalc_2d.out``,
  ``2d-figures/stable_2d.out`` (element names, a line of dashes, one row per
  point) and the hull points of ``materials_info_recalc.yaml`` /
  ``materials_info.yaml`` (read when PyYAML is installed).  The manual does
  not say which file numbers the points of ddc_path, so every point set is
  kept and the converter picks the one that fits the formation energies.
``POSCAR`` (the input structure, in the run folder)
  lattice, cell volume and composition.

What DASP does not give (asked for in the converter window): migration
barriers and diffusion prefactors (DASP has no migration, NEB or diffusion
module), the constituents of complexes (DASP neither generates complexes
nor names their parts: a complex is a calculation the user sets up and
names), the composition of a defect (DASP stores none; it is read from the
defect name, and asked for where the name cannot be read), and the
temperature dependence of the band gap, carrier masses and mobilities.
"""

import json
import math
import os
import re
from functools import reduce

READ_FORMAT = 'KROGER DASP read 1'

CHARGE_ORDER = (1, 2, 3, 4, -1, -2, -3, -4)

TSC_POINT_FILES = (
    os.path.join('tsc', '3d-figures', 'stable_recalc.out'),
    os.path.join('tsc', '3d-figures', 'stable.out'),
    os.path.join('tsc', '2d-figures', 'stable_recalc_2d.out'),
    os.path.join('tsc', '2d-figures', 'stable_2d.out'),
)
TSC_YAML_FILES = (
    os.path.join('tsc', 'materials_info_recalc.yaml'),
    os.path.join('tsc', 'materials_info.yaml'),
)


def _number(token, what):
    try:
        return float(token)
    except ValueError:
        raise ValueError(f'{what}: "{token}" is not a number') from None


def _absent(token):
    return token.strip().lower() in ('x', 'nan', '-', 'none')


def parse_defect_line(line, line_number=0):
    """One defect line of DefectParams.txt -> {name, sites_cm3, charge_states, Eform_neutral_p1_eV, ...}.

    charge_states: list of {charge, degeneracy, level_eV (the (0/q) level,
    None for q = 0), Eform_p1_eV, Eform_p2_eV (at EF = VBM)}.  A neutral
    state with x for its degeneracy factor is kept only as the reference of
    the levels (reference_only).  The DASP manual's line has 21 strings
    (charges -4 ... +4); a line with 2n more or fewer level / factor pairs is
    read the same way (charges +1 ... +n/2, then -1 ... -n/2).
    """
    tokens = line.split()
    where = f'DefectParams.txt line {line_number}' if line_number else 'DefectParams.txt'
    if len(tokens) < 5:
        raise ValueError(f'{where}: a defect line needs at least name, Nsites, g0 and two formation energies '
                         f'("{line.strip()}")')
    name = tokens[0]
    sites = _number(tokens[1], f'{where} ({name}) Nsites')
    middle = tokens[2:-2]
    pairs = len(middle) - 1
    if pairs < 0 or pairs % 4:
        raise ValueError(f'{where} ({name}): expected name, Nsites, g0, pairs of level and degeneracy for '
                         f'q = +1, +2, ... and -1, -2, ..., and two formation energies (21 strings for '
                         f'charges -4 ... +4), not {len(tokens)} strings')
    n_each = pairs // 4
    charges = list(range(1, n_each + 1)) + list(range(-1, -n_each - 1, -1))
    E1 = _number(tokens[-2], f'{where} ({name}) formation energy at p1')
    E2 = _number(tokens[-1], f'{where} ({name}) formation energy at p2')
    states = [{'charge': 0, 'degeneracy': None if _absent(middle[0]) else _number(middle[0], f'{where} ({name}) g0'),
               'level_eV': None, 'Eform_p1_eV': E1, 'Eform_p2_eV': E2}]
    states[0]['reference_only'] = states[0]['degeneracy'] is None
    for k, q in enumerate(charges):
        level_token, g_token = middle[1 + 2 * k], middle[2 + 2 * k]
        if _absent(level_token) or _absent(g_token):
            continue
        level = _number(level_token, f'{where} ({name}) level (0/{q:+d})')
        g = _number(g_token, f'{where} ({name}) degeneracy of q = {q:+d}')
        states.append({'charge': q, 'degeneracy': g, 'level_eV': level, 'Eform_p1_eV': E1 - q * level,
                       'Eform_p2_eV': E2 - q * level, 'reference_only': False})
    return {'name': name, 'sites_cm3': sites, 'charge_states': states, 'Eform_neutral_p1_eV': E1,
            'Eform_neutral_p2_eV': E2}


def read_defect_params(path):
    """DefectParams.txt -> {growth_T_K, working_T_K, electron_mass, hole_mass, band_gap_eV, defects}."""
    with open(path, encoding='utf-8', errors='replace') as handle:
        lines = [(k + 1, line) for k, line in enumerate(handle) if line.strip() and not line.lstrip().startswith('#')]
    if len(lines) < 4:
        raise ValueError(f'{path}: a DefectParams.txt has three header lines (temperatures, masses, band gap) and '
                         'one line per defect')
    temperatures = lines[0][1].split()
    masses = lines[1][1].split()
    gap = lines[2][1].split()
    if len(temperatures) < 2 or len(masses) < 2 or not gap:
        raise ValueError(f'{path}: line 1 should hold the growth and working temperatures (K), line 2 the electron '
                         'and hole masses (m0), line 3 the band gap (eV)')
    defects = [parse_defect_line(line, number) for number, line in lines[3:]]
    names = [d['name'] for d in defects]
    repeated = sorted({n for n in names if names.count(n) > 1})
    if repeated:
        raise ValueError(f'{path}: defect names appear twice: {", ".join(repeated)}')
    return {'growth_T_K': _number(temperatures[0], 'growth temperature'),
            'working_T_K': _number(temperatures[1], 'working temperature'),
            'electron_mass': _number(masses[0], 'electron mass'), 'hole_mass': _number(masses[1], 'hole mass'),
            'band_gap_eV': _number(gap[0], 'band gap'), 'defects': defects}


def read_dasp_in(path):
    """dasp.in -> {keyword: text} and the values the converter uses (epsilon, Eg_real, impurity, ...)."""
    raw = {}
    with open(path, encoding='utf-8', errors='replace') as handle:
        for line in handle:
            line = line.split('#', 1)[0].strip()
            if '=' not in line:
                continue
            key, value = line.split('=', 1)
            raw[key.strip()] = value.strip()
    out = {'keywords': raw}

    def floats(key):
        try:
            return [float(v) for v in raw[key].replace(',', ' ').split()]
        except (KeyError, ValueError):
            return None
    for key in ('epsilon', 'Eg_real', 'level'):
        values = floats(key)
        out[key] = values[0] if values else None
    out['ddc_temperature'] = floats('ddc_temperature')
    out['ddc_mass'] = floats('ddc_mass')
    path_values = floats('ddc_path')
    out['ddc_path'] = [int(v) for v in path_values] if path_values else [1, 2]
    impurity = raw.get('impurity', '')
    out['impurity'] = [e for e in re.split(r'[\s,]+', impurity) if e]
    out['impurity_used'] = raw.get('doping', 'F').strip().upper().startswith('T')
    out['correction'] = raw.get('correction', '')
    return out


def read_stable_out(path):
    """A TSC stable*.out file -> {elements, points: [[mu ...] ...]} (eV)."""
    with open(path, encoding='utf-8', errors='replace') as handle:
        lines = [line.strip() for line in handle if line.strip()]
    if not lines:
        raise ValueError(f'{path} is empty')
    elements = lines[0].split()
    if not all(re.fullmatch(r'[A-Z][a-z]?', e) for e in elements):
        raise ValueError(f'{path}: the first line should name the elements, not "{lines[0]}"')
    points = []
    for line in lines[1:]:
        if set(line.replace(' ', '')) <= set('-='):
            continue
        values = line.split()
        if len(values) != len(elements):
            continue
        try:
            points.append([float(v) for v in values])
        except ValueError:
            continue
    return {'elements': elements, 'points': points}


def read_materials_info(path):
    """Hull points and host values of a TSC materials_info*.yaml (needs PyYAML); None without PyYAML."""
    try:
        import yaml
    except ImportError:
        return None
    with open(path, encoding='utf-8', errors='replace') as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        return None
    if len(data) == 1 and isinstance(next(iter(data.values())), dict):
        data = next(iter(data.values()))
    out = {'formation_energy_eV_per_atom': data.get('FE'), 'gap_eV': data.get('gap'),
           'chemical_potential_ranges': data.get('chemical_potentials'), 'points': None}
    hull = data.get('hull_points')
    if isinstance(hull, dict):
        elements = list(hull)
        columns = [list(map(float, hull[e])) for e in elements]
        if columns and len({len(c) for c in columns}) == 1:
            out['points'] = {'elements': elements, 'points': [list(row) for row in zip(*columns)]}
    elif isinstance(hull, list) and hull and isinstance(hull[0], dict):
        elements = list(hull[0])
        out['points'] = {'elements': elements, 'points': [[float(p[e]) for e in elements] for p in hull]}
    return out


def read_poscar(path):
    """VASP 5 POSCAR -> {formula, elements, counts, lattice_constants_A, lattice_angles_deg, volume_A3}."""
    with open(path, encoding='utf-8', errors='replace') as handle:
        lines = [line.strip() for line in handle]
    scale = float(lines[1].split()[0])
    vectors = [[float(v) for v in lines[2 + k].split()[:3]] for k in range(3)]
    elements = lines[5].split()
    if not all(re.fullmatch(r'[A-Z][a-z]?', e) for e in elements):
        raise ValueError(f'{path}: line 6 should name the elements (VASP 5 POSCAR)')
    counts = [int(v) for v in lines[6].split()[:len(elements)]]

    def dot(a, b):
        return sum(x * y for x, y in zip(a, b))

    def cross(a, b):
        return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    if scale < 0:
        volume = -scale
        raw_volume = abs(dot(vectors[0], cross(vectors[1], vectors[2])))
        scale = (volume / raw_volume) ** (1.0 / 3.0)
    vectors = [[scale * v for v in row] for row in vectors]
    lengths = [math.sqrt(dot(v, v)) for v in vectors]
    angles = [math.degrees(math.acos(dot(vectors[1], vectors[2]) / (lengths[1] * lengths[2]))),
              math.degrees(math.acos(dot(vectors[0], vectors[2]) / (lengths[0] * lengths[2]))),
              math.degrees(math.acos(dot(vectors[0], vectors[1]) / (lengths[0] * lengths[1])))]
    volume = abs(dot(vectors[0], cross(vectors[1], vectors[2])))
    divisor = reduce(math.gcd, counts)
    formula = ''.join(f'{e}{c // divisor if c // divisor > 1 else ""}' for e, c in zip(elements, counts))
    return {'formula': formula, 'elements': elements, 'counts': counts, 'lattice_constants_A': lengths,
            'lattice_angles_deg': angles, 'volume_A3': volume}


def _find(folder, *names):
    for name in names:
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            return path
    return ''


def read_dasp(path):
    """The read (a plain dict) of a DASP run folder, or of a DefectParams.txt and the run folder around it."""
    path = os.path.abspath(path)
    if os.path.isdir(path):
        folder = path
        params_path = _find(folder, os.path.join('ddc', 'DefectParams.txt'), 'DefectParams.txt')
    else:
        params_path = path
        parent = os.path.dirname(path)
        folder = os.path.dirname(parent) if os.path.basename(parent) == 'ddc' else parent
    if not params_path:
        raise ValueError(f'{path}: no ddc/DefectParams.txt (the DASP DDC input that DEC writes; run "dasp 4", or '
                         'write it by hand as the DASP manual describes)')
    files = {'DefectParams.txt': params_path, 'dasp.in': _find(folder, 'dasp.in'),
             'POSCAR': _find(folder, 'POSCAR', os.path.join('dec', 'POSCAR'))}
    read = {'format': READ_FORMAT, 'source_folder': folder, 'files': files, 'notes': [],
            'defect_params': read_defect_params(params_path), 'dasp_in': None, 'poscar': None, 'point_sets': []}
    if files['dasp.in']:
        read['dasp_in'] = read_dasp_in(files['dasp.in'])
    else:
        read['notes'].append('no dasp.in: give the static dielectric constant on the Host material tab')
    if files['POSCAR']:
        try:
            read['poscar'] = read_poscar(files['POSCAR'])
        except (ValueError, IndexError) as error:
            read['notes'].append(f'POSCAR not read ({error})')
    for relative in TSC_POINT_FILES:
        candidate = os.path.join(folder, relative)
        if os.path.isfile(candidate):
            try:
                points = read_stable_out(candidate)
            except ValueError as error:
                read['notes'].append(str(error))
                continue
            if points['points']:
                read['point_sets'].append({'label': relative.replace(os.sep, '/'), **points})
    yaml_seen = False
    for relative in TSC_YAML_FILES:
        candidate = os.path.join(folder, relative)
        if not os.path.isfile(candidate):
            continue
        yaml_seen = True
        try:
            info = read_materials_info(candidate)
        except Exception as error:  # an unexpected YAML layout: reported, the rest goes on
            read['notes'].append(f'{relative} not read ({error})')
            continue
        if info is None:
            read['notes'].append(f'{relative} not read: reading it needs PyYAML (pip install pyyaml)')
            continue
        read.setdefault('materials_info', info)
        if info.get('points'):
            read['point_sets'].append({'label': relative.replace(os.sep, '/') + ' hull_points', **info['points']})
    if not read['point_sets']:
        read['notes'].append('no chemical potential points from the TSC module' +
                             (' (the materials_info files need PyYAML)' if yaml_seen else '') +
                             ': give the chemical potentials of p1 and p2 on the Chemical potentials tab')
    return read


def save_dasp_read(path, read):
    with open(path, 'w', encoding='utf-8') as handle:
        json.dump(read, handle, indent=1)
        handle.write('\n')


def load_dasp_read(path):
    with open(path, encoding='utf-8') as handle:
        read = json.load(handle)
    if read.get('format') != READ_FORMAT:
        raise ValueError(f'{path} is not a {READ_FORMAT} file')
    return read


def read_any(path):
    """A read from a saved read (JSON) or from DASP output (a run folder or DefectParams.txt)."""
    if os.path.isfile(path) and path.lower().endswith('.json'):
        return load_dasp_read(path)
    return read_dasp(path)
