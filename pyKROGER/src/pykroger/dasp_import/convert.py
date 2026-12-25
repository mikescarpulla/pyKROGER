"""DASP read + recipe -> KROGER defect database and material file.

The DASP converter shares the doped converter's machinery
(pykroger.doped_import.convert): :func:`to_extract` turns a DASP read and
the user's choices into an *extract* in the doped converter's format
("KROGER doped extract 1" fields), and from there the same functions name
the defects, merge them, place them on site types, form complexes from
chosen constituents with binding energies against them, and build the
KROGER files.  What is DASP's own lives here:

  names     DASP stores no composition, so each defect's type, site and
            element changes are read from its name (V_Cd1, Cl_Te1, Te_i-3,
            and complexes written as parts joined by +, &, -, _ ...); a
            name that cannot be read, or reads two ways, is flagged and its
            composition asked for (recipe "dasp_defects");
  chemical potentials  DASP gives each neutral formation energy at the two
            chemical potential points p1 and p2 of its DDC run; KROGER wants
            it at every chemical potential zero (the elemental phases), so
            cs_Eform = Eform(p1) + dm . mu(p1).  The points come from the
            TSC output (recipe "chemical_potentials": which point set and
            which two points, or typed values); the p2 energies check them:
            Eform(p2) - Eform(p1) = -dm . (mu(p2) - mu(p1)) for every defect;
  sites     one site type per host site DASP numbers in its names (Cd1, Te1
            -> Cd, Te; N1, N2), with DASP's Nsites as its density, and one
            per interstitial label (i_Te_3 for Te_i-3);
  degeneracies  cs_degen_factor_elec = DASP's degeneracy factor g_q;
            cs_degen_factor_config = DASP Nsites / density of the site type
            (1 unless the site type is shared), so
            cs_tot_prefactor = g_q * Nsites, DASP's own prefactor.

KROGER: dG = cs_Eform + q*EF - dm*mu (EF from the VBM, mu relative to the
elemental phases); DASP: dE = E(0, p) - q*level(0/q) + q*EF with the same
mu convention, so the two agree at both points (checked by
:func:`check_against_dasp`).
"""

import copy
import json
import math
import re

import numpy as np

from ..doped_import import convert as shared

RECIPE_FORMAT = 'KROGER DASP recipe 1'
KB_EV = 8.617333262e-5
ELEMENT = r'[A-Z][a-z]?'
KINDS = ('Vacancy', 'Substitution', 'Interstitial', 'Complex')
SEPARATOR = re.compile(r'\s*(?:\+|&|,|~|:|--|__|-|_|\s)\s*')


# --------------------------------------------------------------------------
# names -> composition
# --------------------------------------------------------------------------

def parse_point(token, known_elements=()):
    """Readings of one point-defect name: list of {kind, added, site_element, site_number, label, element_changes}.

    V_Cd1 (vacancy; also vanadium on Cd when V is an element of the
    calculation), Cl_Te1 / Cd_Te (substitution or antisite), Te_i-3 / H_i
    (interstitial, label 3 / none).
    """
    out = []
    match = re.fullmatch(rf'(?:V|Va|Vac|v|vac)_({ELEMENT})(\d*)', token)
    if match:
        out.append({'kind': 'Vacancy', 'added': '', 'site_element': match.group(1), 'site_number': match.group(2),
                    'label': '', 'element_changes': {match.group(1): -1}})
    match = re.fullmatch(rf'({ELEMENT})_i(?:[-_]?([A-Za-z0-9.]+))?', token)
    if match:
        out.append({'kind': 'Interstitial', 'added': match.group(1), 'site_element': '', 'site_number': '',
                    'label': match.group(2) or '', 'element_changes': {match.group(1): 1}})
    match = re.fullmatch(rf'({ELEMENT})_({ELEMENT})(\d*)', token)
    if match and match.group(1) != match.group(2) and (not out or match.group(1) in known_elements):
        out.append({'kind': 'Substitution', 'added': match.group(1), 'site_element': match.group(2),
                    'site_number': match.group(3), 'label': '',
                    'element_changes': {match.group(1): 1, match.group(2): -1}})
    return out


def _splits(name, known):
    """Every way of reading name as point-defect names joined by separators: list of token lists."""
    results = []

    def walk(start, tokens):
        for end in range(len(name), start, -1):
            token = name[start:end]
            if not parse_point(token, known):
                continue
            if end == len(name):
                results.append(tokens + [token])
                continue
            separator = SEPARATOR.match(name, end)
            if separator and separator.end() > end:
                walk(separator.end(), tokens + [token])
    walk(0, [])
    unique = []
    for item in results:
        if item not in unique:
            unique.append(item)
    return unique


def _sum_changes(parts):
    total = {}
    for part in parts:
        for element, n in part['element_changes'].items():
            total[element] = total.get(element, 0) + n
    return {k: v for k, v in total.items() if v}


def site_key(element, number):
    return f'{element}{number or 1}'


def interpret_name(name, known_elements=()):
    """{kind, site, element_changes, parts, status, note, alternatives} of a DASP defect name.

    status: 'read' (one reading), 'ambiguous' (several: the first is used
    until the user chooses) or 'unread' (none: the user gives the
    composition).  site: host site key (Te1) of a vacancy or substitution,
    label of an interstitial.  parts: the point-defect names of a complex.
    """
    known = tuple(known_elements)
    splits = _splits(name, known)
    readings = []
    for tokens in splits:
        options = [parse_point(t, known) for t in tokens]
        for combo in _combinations(options):
            readings.append((tokens, combo))
    if not readings:
        return {'kind': 'Complex', 'site': '', 'element_changes': {}, 'parts': [], 'status': 'unread',
                'note': f'"{name}" is not a DASP point-defect name (V_X1, A_X1, A_i-1) or parts joined by + & - _: '
                        'give its element changes', 'alternatives': []}
    singles = [r for r in readings if len(r[0]) == 1]
    chosen = singles if singles else sorted(readings, key=lambda r: len(r[0]))
    shortest = len(chosen[0][0])
    chosen = [r for r in chosen if len(r[0]) == shortest]
    alternatives = [_reading_record(tokens, combo) for tokens, combo in chosen]
    record = dict(alternatives[0])
    record['alternatives'] = alternatives if len(alternatives) > 1 else []
    if len(alternatives) > 1:
        record['status'] = 'ambiguous'
        record['note'] = (f'"{name}" reads {len(alternatives)} ways (' +
                          '; '.join(a['description'] for a in alternatives) + '): choose one')
    else:
        record['status'] = 'read'
        record['note'] = ''
    return record


def _combinations(options):
    if not options:
        return [[]]
    rest = _combinations(options[1:])
    return [[o] + r for o in options[0] for r in rest]


def _describe(part):
    if part['kind'] == 'Vacancy':
        return f"vacancy on {site_key(part['site_element'], part['site_number'])}"
    if part['kind'] == 'Substitution':
        return f"{part['added']} on {site_key(part['site_element'], part['site_number'])}"
    return f"{part['added']} interstitial{' ' + part['label'] if part['label'] else ''}"


def _reading_record(tokens, parts):
    if len(parts) == 1:
        part = parts[0]
        site = part['label'] if part['kind'] == 'Interstitial' else site_key(part['site_element'], part['site_number'])
        return {'kind': part['kind'], 'site': site, 'element_changes': dict(part['element_changes']), 'parts': [],
                'description': _describe(part)}
    return {'kind': 'Complex', 'site': '', 'element_changes': _sum_changes(parts), 'parts': list(tokens),
            'description': ' + '.join(_describe(p) for p in parts)}


def known_elements(read):
    """Elements of the calculation: the POSCAR's and dasp.in's impurities."""
    elements = list((read.get('poscar') or {}).get('elements') or [])
    for element in (read.get('dasp_in') or {}).get('impurity') or []:
        if element not in elements:
            elements.append(element)
    return elements


def default_interpretations(read):
    """{DASP name: {kind, site, element_changes, parts, status, note, alternatives}} read from the names."""
    known = known_elements(read)
    return {d['name']: interpret_name(d['name'], known) for d in read['defect_params']['defects']}


# --------------------------------------------------------------------------
# elements and sites
# --------------------------------------------------------------------------

def host_elements(read, interpretations):
    poscar = read.get('poscar') or {}
    if poscar.get('elements'):
        return list(poscar['elements'])
    elements = []
    for item in interpretations.values():
        if item['kind'] in ('Vacancy', 'Substitution'):
            element = re.match(ELEMENT, item['site']).group(0)
            if element not in elements:
                elements.append(element)
    return elements


def all_elements(read, interpretations):
    elements = host_elements(read, interpretations)
    extra = sorted({e for item in interpretations.values() for e in item['element_changes'] if e not in elements})
    return elements + extra


def host_sites(read, interpretations):
    """[{key, element, density_cm3, name}] of the host sites DASP numbers in its names (Nsites as density)."""
    sites = {}
    for defect in read['defect_params']['defects']:
        item = interpretations[defect['name']]
        if item['kind'] not in ('Vacancy', 'Substitution'):
            continue
        sites.setdefault(item['site'], defect['sites_cm3'])
    for item in interpretations.values():
        if item['kind'] == 'Complex':
            for token in item['parts']:
                for part in parse_point(token)[:1]:
                    if part['kind'] in ('Vacancy', 'Substitution'):
                        sites.setdefault(site_key(part['site_element'], part['site_number']), None)
    out = []
    for key, density in sites.items():
        element = re.match(ELEMENT, key).group(0)
        out.append({'key': key, 'element': element, 'density_cm3': density})
    for item in out:
        same = [s for s in out if s['element'] == item['element']]
        item['name'] = item['element'] if len(same) == 1 else item['key']
    for item in out:
        if item['density_cm3'] is None:
            same = [s['density_cm3'] for s in out if s['element'] == item['element'] and s['density_cm3']]
            item['density_cm3'] = same[0] if same else None
    return out


def cell_volume_A3(read, sites):
    """Volume (A^3) that per-cell site numbers refer to: the POSCAR cell, else one site of the sparsest host site."""
    poscar = read.get('poscar') or {}
    if poscar.get('volume_A3'):
        return float(poscar['volume_A3'])
    densities = [s['density_cm3'] for s in sites if s['density_cm3']] or \
        [d['sites_cm3'] for d in read['defect_params']['defects']]
    return 1e24 / min(densities)


# --------------------------------------------------------------------------
# chemical potentials of p1 and p2
# --------------------------------------------------------------------------

def default_chemical_potentials(read, interpretations):
    """Which TSC point set and which two points are p1 and p2: dasp.in's ddc_path where it fits, else the best fit."""
    choice = {'point_set': '', 'p1_point': 1, 'p2_point': 2, 'typed_p1_eV': {}, 'typed_p2_eV': {}}
    ddc_path = ((read.get('dasp_in') or {}).get('ddc_path') or [1, 2])[:2]
    fits = fit_point_pairs(read, interpretations)
    if not fits:
        return choice
    preferred = [f for f in fits if [f['p1_point'], f['p2_point']] == list(ddc_path)]
    best = fits[0]
    if preferred and preferred[0]['residual_eV'] <= best['residual_eV'] + 1e-3:
        best = preferred[0]
    choice.update(point_set=best['point_set'], p1_point=best['p1_point'], p2_point=best['p2_point'])
    return choice


def _point_set(read, label):
    for item in read.get('point_sets') or []:
        if item['label'] == label:
            return item
    return None


def _complete_point(read, point_set, values):
    """Fills the one host element a 2D point set leaves out from the host formation energy (materials_info FE)."""
    poscar = read.get('poscar') or {}
    info = read.get('materials_info') or {}
    elements = poscar.get('elements') or []
    missing = [e for e in elements if e not in values]
    FE = info.get('formation_energy_eV_per_atom')
    if len(missing) != 1 or FE is None or not poscar.get('counts'):
        return values
    counts = dict(zip(elements, poscar['counts']))
    divisor = math.gcd(*poscar['counts'])
    per_formula = {e: c / divisor for e, c in counts.items()}
    dH = float(FE) * sum(per_formula.values())
    element = missing[0]
    values = dict(values)
    values[element] = (dH - sum(per_formula[e] * values[e] for e in elements if e != element)) / per_formula[element]
    return values


def point_values(read, label, number):
    """{element: mu (eV)} of point number (from 1) of a TSC point set."""
    item = _point_set(read, label)
    if item is None or not 1 <= int(number) <= len(item['points']):
        return {}
    values = dict(zip(item['elements'], item['points'][int(number) - 1]))
    return _complete_point(read, item, values)


def chemical_potentials(read, recipe, elements):
    """(mu_p1, mu_p2, missing): {element: eV} at p1 and p2 (typed values over the TSC point), elements without one."""
    choice = recipe['chemical_potentials']
    mu1, mu2 = {}, {}
    if choice.get('point_set'):
        mu1.update(point_values(read, choice['point_set'], choice['p1_point']))
        mu2.update(point_values(read, choice['point_set'], choice['p2_point']))
    mu1.update({k: float(v) for k, v in (choice.get('typed_p1_eV') or {}).items() if v is not None})
    mu2.update({k: float(v) for k, v in (choice.get('typed_p2_eV') or {}).items() if v is not None})
    missing = [e for e in elements if e not in mu1 or e not in mu2]
    return mu1, mu2, missing


def _residual(defect, changes, delta):
    """Eform(p2) - Eform(p1) + dm . (mu2 - mu1): zero when the composition and the points are right."""
    shift = sum(n * delta[e] for e, n in changes.items())
    return defect['Eform_neutral_p2_eV'] - defect['Eform_neutral_p1_eV'] + shift


def fit_point_pairs(read, interpretations):
    """Every (point set, p1, p2) ranked by how well it explains the p1 -> p2 change of every read defect.

    Rows {point_set, p1_point, p2_point, residual_eV (largest |residual|),
    used (number of defects compared)}; defects with an element the point
    set lacks are left out.
    """
    rows = []
    defects = [d for d in read['defect_params']['defects'] if interpretations[d['name']]['status'] == 'read']
    for item in read.get('point_sets') or []:
        n = len(item['points'])
        for i in range(1, n + 1):
            mu_i = point_values(read, item['label'], i)
            for j in range(1, n + 1):
                if i == j:
                    continue
                mu_j = point_values(read, item['label'], j)
                delta = {e: mu_j[e] - mu_i[e] for e in mu_i if e in mu_j}
                residuals = []
                for defect in defects:
                    changes = interpretations[defect['name']]['element_changes']
                    if all(e in delta for e in changes):
                        residuals.append(abs(_residual(defect, changes, delta)))
                if residuals:
                    rows.append({'point_set': item['label'], 'p1_point': i, 'p2_point': j,
                                 'residual_eV': max(residuals), 'used': len(residuals)})
    rows.sort(key=lambda r: (r['residual_eV'], -r['used']))
    return rows


def consistency(read, recipe):
    """[(DASP name, residual eV or None)]: Eform(p2) - Eform(p1) + dm . (mu2 - mu1) for each defect."""
    interpretations = recipe['dasp_defects']
    elements = all_elements(read, interpretations)
    mu1, mu2, _missing = chemical_potentials(read, recipe, elements)
    out = []
    for defect in read['defect_params']['defects']:
        changes = interpretations[defect['name']]['element_changes']
        if changes and all(e in mu1 and e in mu2 for e in changes):
            delta = {e: mu2[e] - mu1[e] for e in changes}
            out.append((defect['name'], _residual(defect, changes, delta)))
        else:
            out.append((defect['name'], None))
    return out


# --------------------------------------------------------------------------
# read + choices -> extract (doped converter format)
# --------------------------------------------------------------------------

def group_name(name, item):
    """doped-style group of a DASP defect: its own name, Te_i_3 for the interstitial Te_i-3."""
    if item['kind'] == 'Interstitial':
        element = next(iter(item['element_changes']))
        return f"{element}_i_{item['site']}" if item['site'] else f'{element}_i'
    return name


def effective_density(mass, T=300.0):
    """Effective density of states (cm^-3) of a parabolic band of density-of-states mass (m0) at T."""
    return 2.50945e19 * mass ** 1.5 * (T / 300.0) ** 1.5


def to_extract(read, recipe):
    """The extract (doped converter format) of a DASP read with the user's names and chemical potentials."""
    params = read['defect_params']
    interpretations = recipe['dasp_defects']
    elements = all_elements(read, interpretations)
    hosts = host_elements(read, interpretations)
    sites = host_sites(read, interpretations)
    volume = cell_volume_A3(read, sites)
    volume_cm3 = volume * 1e-24
    mu1, mu2, missing = chemical_potentials(read, recipe, elements)
    poscar = read.get('poscar') or {}
    dasp_in = read.get('dasp_in') or {}
    epsilon = dasp_in.get('epsilon')
    site_index = {s['key']: k for k, s in enumerate(sites)}
    host = {
        'formula': poscar.get('formula') or ''.join(hosts),
        'elements': hosts,
        'all_elements': elements,
        'space_group': '',
        'primitive_lattice_constants_A': poscar.get('lattice_constants_A'),
        'primitive_lattice_angles_deg': poscar.get('lattice_angles_deg'),
        'primitive_volume_A3': volume,
        'volume_source': 'POSCAR cell' if poscar.get('volume_A3') else 'one site of the sparsest host site',
        'conventional_lattice_constants_A': poscar.get('lattice_constants_A'),
        'conventional_lattice_angles_deg': poscar.get('lattice_angles_deg'),
        'band_gap_eV': params['band_gap_eV'],
        'vbm_eV': 0.0,
        'dielectric_tensor': None if epsilon is None else (np.eye(3) * float(epsilon)).tolist(),
        'el_refs': {e: 0.0 for e in elements},
        'chempot_limits': {'p1': {e: mu1.get(e, 0.0) for e in elements}, 'p2': {e: mu2.get(e, 0.0) for e in elements}},
        'missing_chemical_potentials': missing,
        'sites': [{'element': s['element'], 'wyckoff': '', 'multiplicity': (s['density_cm3'] or 0) * volume_cm3,
                   'density_cm3': s['density_cm3'], 'name': s['name'], 'dasp_key': s['key']} for s in sites],
        'dos': {'Nc_300K_cm3': effective_density(params['electron_mass']),
                'Nv_300K_cm3': effective_density(params['hole_mass']), 'dos_gap_eV': params['band_gap_eV'],
                'from': 'DASP effective masses'},
    }
    entries = []
    reference = {'T_K': params['growth_T_K'], 'fermi_level_eV': 0.5 * params['band_gap_eV'],
                 'limits': {'p1': {}, 'p2': {}}}
    kT = KB_EV * params['growth_T_K']
    EF = reference['fermi_level_eV']
    groups = {}
    for defect in params['defects']:
        name = defect['name']
        item = interpretations[name]
        group = group_name(name, item)
        if group in groups.values():
            group = name
        groups[name] = group
        changes = {k: int(v) for k, v in item['element_changes'].items() if int(v)}
        shift = sum(n * mu1.get(e, 0.0) for e, n in changes.items())
        parts = []
        for token in item['parts']:
            readings = parse_point(token, elements)
            if readings:
                part = readings[0]
                parts.append({'defect_type': part['kind'], 'name': token, 'element_changes': part['element_changes'],
                              'site_element': part['site_element'] or part['added'],
                              'site_key': site_key(part['site_element'], part['site_number'])
                              if part['site_element'] else ''})
        for state in defect['charge_states']:
            if state['reference_only']:
                continue
            q = state['charge']
            label = f'{name}_{q:+d}' if q else f'{name}_0'
            entry = {
                'doped_name': label,
                'dasp_name': name,
                'group': group,
                'charge': q,
                'E_abs_mu0_eV': state['Eform_p1_eV'] + shift,
                'corrections_eV': {},
                'stable': True,
                'spin_degeneracy': float(state['degeneracy']),
                'orientational_degeneracy': 1.0,
                'multiplicity': defect['sites_cm3'] * volume_cm3,
                'defect_type': item['kind'],
                'site_element': '',
                'element_changes': changes,
                'site_class': None,
                'nearest_host_atom': None,
                'complex_parts': parts if item['kind'] == 'Complex' else [],
                'relaxed_point_symmetry': '',
                'bulk_site_symmetry': '',
                'site_density_cm3': defect['sites_cm3'],
            }
            if item['kind'] in ('Vacancy', 'Substitution'):
                entry['site_class'] = site_index.get(item['site'])
                entry['site_element'] = re.match(ELEMENT, item['site']).group(0)
            elif item['kind'] == 'Interstitial':
                entry['site_element'] = next(iter(changes), '')
            entries.append(entry)
            for limit, key in (('p1', 'Eform_p1_eV'), ('p2', 'Eform_p2_eV')):
                dE = state[key] + q * EF
                reference['limits'][limit][label] = defect['sites_cm3'] * state['degeneracy'] * math.exp(-dE / kT)
    return {'format': 'KROGER doped extract 1', 'source_file': read['source_folder'],
            'source_program': 'DASP', 'doped_version': '', 'host': host, 'entries': entries,
            'reference_concentrations': reference}


# --------------------------------------------------------------------------
# recipe
# --------------------------------------------------------------------------

def _interstitial_density(read, recipe, extract, site_type):
    for entry in extract['entries']:
        if entry['defect_type'] == 'Interstitial' and shared.interstitial_site_type(entry) == site_type:
            return entry['site_density_cm3']
    return None


def _token_owner(read, recipe, token):
    """DASP name of the point defect a complex part names (same kind, site and composition), or ''."""
    elements = all_elements(read, recipe['dasp_defects'])
    readings = parse_point(token, elements)
    if not readings:
        return ''
    part = readings[0]
    site = part['label'] if part['kind'] == 'Interstitial' else site_key(part['site_element'], part['site_number'])
    for name, item in recipe['dasp_defects'].items():
        if item['kind'] == part['kind'] and item['site'] == site and item['element_changes'] == part['element_changes']:
            return name
    return ''


def kroger_name_of(read, recipe, dasp_name, extract=None):
    extract = extract or to_extract(read, recipe)
    for entry in extract['entries']:
        if entry['dasp_name'] == dasp_name:
            item = recipe['groups'].get(entry['group'])
            return item['kroger_name'] if item and item['include'] else ''
    return ''


def propose_constituents(read, recipe, extract):
    """Constituents of each complex from its name, where both parts are defects of the database; else unset."""
    proposals = {}
    for unit, item in recipe['groups'].items():
        entry = next((e for e in extract['entries'] if e['group'] == unit), None)
        if entry is None or entry['defect_type'] != 'Complex':
            continue
        parts = recipe['dasp_defects'][entry['dasp_name']]['parts']
        if len(parts) != 2:
            continue
        owners = [_token_owner(read, recipe, t) for t in parts]
        names = [kroger_name_of(read, recipe, o, extract) if o else '' for o in owners]
        if all(names):
            proposals[item['kroger_name']] = names
    return proposals


def _complex_kroger_name(read, recipe, extract, dasp_name):
    parts = recipe['dasp_defects'][dasp_name]['parts']
    names = []
    for token in parts:
        owner = _token_owner(read, recipe, token)
        name = kroger_name_of(read, recipe, owner, extract) if owner else ''
        names.append(name or token)
    return '-'.join(names) if parts else ''


def default_recipe(read, read_file=''):
    """Every choice that can be made automatically (names read, points fitted, sites from Nsites, ...)."""
    interpretations = default_interpretations(read)
    recipe = {'dasp_defects': interpretations,
              'chemical_potentials': None}
    recipe['chemical_potentials'] = default_chemical_potentials(read, interpretations)
    extract = to_extract(read, recipe)
    base = shared.default_recipe(extract, '')
    base.pop('extract_file', None)
    base.update(recipe)
    base['format'] = RECIPE_FORMAT
    base['read_file'] = read_file
    base['reviewed_names'] = []
    base['reviewed_complexes'] = []
    _fill_new(read, base, extract, set(), set())
    base['material'].update(_material_defaults(read, extract))
    return base


def _fill_new(read, recipe, extract, known_units, known_site_types):
    """Settings the DASP read decides for units and interstitial site types new to the recipe.

    An interstitial site type gets DASP's Nsites as its density; a complex
    is named from its parts (A-B with the KROGER names of the parts) and
    gets the parts as proposed constituents when both are in the database.
    """
    volume_cm3 = extract['host']['primitive_volume_A3'] * 1e-24
    for site_type in recipe['interstitial_sites_per_cell']:
        if site_type in known_site_types:
            continue
        density = _interstitial_density(read, recipe, extract, site_type)
        if density:
            recipe['interstitial_sites_per_cell'][site_type] = shared._clean(density * volume_cm3)
    for unit in list(recipe['groups']):
        if unit in known_units:
            continue
        entry = next((e for e in extract['entries'] if e['group'] == unit), None)
        if entry is not None and entry['defect_type'] == 'Complex':
            name = _complex_kroger_name(read, recipe, extract, entry['dasp_name'])
            if name and name not in shared.defect_names(recipe):
                shared.rename_unit(extract, recipe, unit, name)
    for name, pair in propose_constituents(read, recipe, extract).items():
        item = recipe['complexes'].get(name)
        if item is not None and not all(item['constituents']):
            item['constituents'] = pair
            item['proposed_from_name'] = True
    return recipe


def _material_defaults(read, extract):
    params = read['defect_params']
    host = extract['host']
    return {'description': f"{host['formula']} from DASP ({read['source_folder']})",
            'sources': 'DASP DefectParams.txt: band gap, effective masses; dasp.in: epsilon',
            'EgRef': params['band_gap_eV'], 'Eg0': params['band_gap_eV']}


def update(read, recipe):
    """(extract, recipe) after the names or chemical potentials changed: new units get default settings."""
    recipe = copy.deepcopy(recipe)
    extract = to_extract(read, recipe)
    names = shared.proposed_names(extract)
    units = shared.units_of(extract)
    known = set(recipe['groups'])
    known_site_types = set(recipe['interstitial_sites_per_cell'])
    for unit in list(recipe['groups']):
        if unit not in units:
            del recipe['groups'][unit]
    for unit in units:
        if unit not in recipe['groups']:
            name = names[unit]
            if name in shared.defect_names(recipe):
                name = f'{name}_{unit}'
            recipe['groups'][unit] = {'include': True, 'kroger_name': name}
    for unit, indices in units.items():
        for i in indices:
            entry = extract['entries'][i]
            if entry['defect_type'] == 'Interstitial':
                recipe['interstitial_sites_per_cell'].setdefault(shared.interstitial_site_type(entry), 1)
    used = {shared.interstitial_site_type(e) for e in extract['entries'] if e['defect_type'] == 'Interstitial'}
    for site_type in list(recipe['interstitial_sites_per_cell']):
        if site_type not in used:
            del recipe['interstitial_sites_per_cell'][site_type]
    recipe = shared.sync_recipe(extract, recipe)
    _fill_new(read, recipe, extract, known, known_site_types)
    return extract, recipe


def set_interpretation(read, recipe, name, kind=None, site=None, element_changes=None, reading=None):
    """Changes how a DASP name is read (a reading from its alternatives, or kind / site / element changes)."""
    item = recipe['dasp_defects'][name]
    if reading is not None:
        chosen = item['alternatives'][reading]
        for key in ('kind', 'site', 'element_changes', 'parts', 'description'):
            item[key] = copy.deepcopy(chosen[key])
    if kind is not None:
        if kind not in KINDS:
            raise ValueError(f'kind must be one of {", ".join(KINDS)}')
        item['kind'] = kind
    if site is not None:
        item['site'] = site
    if element_changes is not None:
        item['element_changes'] = {k: int(v) for k, v in element_changes.items() if int(v)}
    if item['kind'] in ('Vacancy', 'Substitution') and not re.match(ELEMENT, item.get('site') or ''):
        raise ValueError(f'{name}: a {item["kind"].lower()} needs its host site, e.g. Te1')
    if not item['element_changes']:
        raise ValueError(f'{name}: give its element changes (atoms added > 0, removed < 0)')
    if item['status'] != 'read':
        item['status'] = 'set'
    if name not in recipe.setdefault('reviewed_names', []):
        recipe['reviewed_names'].append(name)
    return recipe


# --------------------------------------------------------------------------
# build and check
# --------------------------------------------------------------------------

def build(read, recipe):
    """(defects, material, log, extract): the KROGER defect database and material (as the doped converter)."""
    extract = to_extract(read, recipe)
    missing = extract['host']['missing_chemical_potentials']
    if missing:
        raise ValueError('The chemical potentials of p1 and p2 are still needed for ' + ', '.join(missing) +
                         ' (Chemical potentials tab)')
    unread = [n for n, item in recipe['dasp_defects'].items() if not item['element_changes']]
    if unread:
        raise ValueError('The element changes of ' + ', '.join(unread) + ' are still needed (Defect names tab)')
    db, material, log = shared.build(extract, recipe)
    worst = max((abs(r) for _n, r in consistency(read, recipe) if r is not None), default=0.0)
    log.insert(0, f'p1 -> p2 check of the neutral formation energies: largest residual {worst:.2g} eV')
    return db, material, log, extract


def check_against_dasp(extract, recipe, db):
    """Dilute concentrations of the database vs DASP's formula, at the growth temperature, mid-gap EF, p1 and p2.

    DASP: N = Nsites * g_q * exp(-(Eform(0, p) - q*level(0/q) + q*EF)/kT),
    from DefectParams.txt alone; KROGER: cs_tot_prefactor * exp(-(cs_Eform +
    q*EF - dm*mu(p))/kT).  At p2 this also checks each composition and the
    chosen points.  Rows as pykroger.doped_import.convert.check_against_doped.
    """
    return shared.check_against_doped(extract, recipe, db)


def check_summary(rows):
    if not rows:
        return 'No check against DASP.'
    worst = max((abs(math.log(r[5])) for r in rows if r[5] > 0), default=0.0)
    return (f'{len(rows)} concentrations compared with DASP\'s formula (DefectParams.txt) at p1 and p2, growth '
            f'temperature and mid-gap Fermi level: largest deviation {100 * (math.exp(worst) - 1):.2g} %.')


# --------------------------------------------------------------------------
# files
# --------------------------------------------------------------------------

def save_recipe(path, recipe):
    with open(path, 'w', encoding='utf-8') as handle:
        json.dump(recipe, handle, indent=1)
        handle.write('\n')


def load_recipe(path):
    with open(path, encoding='utf-8') as handle:
        recipe = json.load(handle)
    if recipe.get('format') != RECIPE_FORMAT:
        raise ValueError(f'{path} is not a {RECIPE_FORMAT} file')
    return recipe
