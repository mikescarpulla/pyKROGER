"""What every reader shares: the extract, defect names, the recipe, the build and the check.

Each reader (one module per program) turns that program's output into an
*extract*: a plain dict of numbers, text and lists (format "KROGER defect
import extract 1") with the same host and entry fields as the extract of
the doped converter (pykroger.doped_import.extract), so that the doped
converter's mapping onto KROGER (pykroger.doped_import.convert: names,
sites, degeneracies, complexes, binding energies, material) is used
unchanged.  What differs between programs is kept in three places (the
recipe's el_refs, which the doped converter reads, are made from them by
:func:`converter_el_refs` and are not an input):

energy reference (extract['host']['energy_reference'])
  'elemental'      the program gives formation energies at EF = VBM with
                   every chemical potential at its elemental reference
                   (pydefect, pymatgen-analysis-defects); nothing to ask;
  'absolute'       the program gives total energies, so the formation
                   energy at EF = VBM is E_abs_mu0 - sum_i n_i E_ref,i and
                   the elemental reference energies (eV/atom, same DFT
                   set-up) are asked for (recipe['reference_energies'];
                   DefAP, PyDEF, PyCDT);
  'file_chempots'  the program gives formation energies at the chemical
                   potentials of one growth condition, folded in (SC-Fermi,
                   py-sc-fermi, Spinney, AiiDA-defects), so the formal
                   chemical potentials of that condition (relative to the
                   elemental references) are asked for; the KROGER
                   formation energy is then E_file + sum_i n_i mu_i.
species (recipe['species'])
  the defect type, element changes and host site of a defect group, where
  the program does not record them (SC-Fermi, Spinney) or records them
  differently from what the user wants; proposed from the names
  (:func:`parse_defect_name`) and asked for when a name cannot be read.
cell (recipe['cell'])
  the cell volume and the number of each host site per cell, where the
  program gives no structure.

:func:`default_recipe` makes every automatic choice, :func:`effective_extract`
applies the recipe's species and cell to an extract, and :func:`build` makes
the KROGER defect database and material file through
pykroger.doped_import.convert.
"""

import copy
import json
import math
import re

import numpy as np

from ..doped_import import convert

EXTRACT_FORMAT = 'KROGER defect import extract 1'
RECIPE_FORMAT = 'KROGER defect import recipe 1'
ENERGY_REFERENCES = ('elemental', 'absolute', 'file_chempots')
KB_EV = 8.617333262e-5
POINT_TYPES = ('Vacancy', 'Substitution', 'Interstitial')
DEFECT_TYPES = POINT_TYPES + ('Complex', 'Unknown')

ELEMENTS = (
    'H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb '
    'Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au '
    'Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr').split()


# --------------------------------------------------------------------------
# plain values
# --------------------------------------------------------------------------

def plain(value):
    """numpy scalars and arrays -> JSON-able Python values (non-finite floats as text)."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if math.isfinite(value) else str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def formula_elements(formula):
    """Elements of a formula in order of appearance: 'Li2TiO3' -> ['Li', 'Ti', 'O']; also 'Pu-O_2' (DefAP)."""
    out = []
    for symbol in re.findall(r'[A-Z][a-z]?', formula):
        if symbol in ELEMENTS and symbol not in out:
            out.append(symbol)
    return out


def formula_counts(formula):
    """{element: count} of a formula: 'Li2TiO3' -> {'Li': 2, 'Ti': 1, 'O': 3}; 'Pu-O_2' -> {'Pu': 1, 'O': 2}."""
    counts = {}
    for symbol, number in re.findall(r'([A-Z][a-z]?)_?(\d*\.?\d*)', formula):
        if symbol in ELEMENTS:
            counts[symbol] = counts.get(symbol, 0.0) + (float(number) if number else 1.0)
    return counts


# --------------------------------------------------------------------------
# defect names
# --------------------------------------------------------------------------

_E = r'([A-Z][a-z]?)'
_CHARGE_TAIL = re.compile(r'(\^\{?[+-]?\d*[+-]?\}?|\[[+-]?\d+\]|[_ ][+-]?\d+$|\s*\([+-]?\d+\)$)$')


def _strip(name):
    text = str(name).strip().replace('$', '').replace('\\mathrm', '').replace('\\rm', '')
    text = text.replace('{', '').replace('}', '').replace(' ', '')
    return text


def _element(symbol, host_elements=None):
    if symbol not in ELEMENTS:
        return None
    return symbol


def parse_point_defect(name, host_elements=None):
    """See :func:`_parse_point`; a 'label' that is itself a point defect (Va_Mg1_Va_O1) makes the name a complex."""
    out = _parse_point(name, host_elements)
    if out and out[3] and _parse_point(out[3], host_elements):
        return None
    return out


def _parse_point(name, host_elements=None):
    """(defect_type, element_changes, site_element, label) of one point defect name, or None.

    Reads the usual spellings: V_Cd, v_Cd_1, Va_O1, Vac_O, VCd, V_{Cd}
    (vacancy); Cd_i, Cd_i_Td_Te2.83, Int_Cd_1, Inter_Cd(1), i_Cd, Cd_int,
    I_H (interstitial, label = what follows); Cl_Te, Cl_Te1, Cl_{Te},
    Subs(Te(3)_by_Cl(1)), Cl_on_Te (substitution).  host_elements, when
    given, says which element of a substitution is the host site.
    """
    text = _strip(name)
    text = re.sub(r'\(\d+\)', '', text)          # PyDEF atom numbers: Vac_Cd(3)
    host = set(host_elements or [])
    match = re.match(r'^Subs\(' + _E + r'_by_' + _E + r'\)$', text)
    if match:
        return 'Substitution', {match.group(2): 1, match.group(1): -1}, match.group(1), ''
    match = re.match(r'^(?:V|v|Va|VA|Vac|vac|Vac_|vac_|Vacancy_?)_?' + _E + r'(?:_?(\d+))?(?:_(.*))?$', text)
    if match and match.group(3) and _parse_point(match.group(3), host_elements):
        return None
    if match and _element(match.group(1)):
        if not host or match.group(1) in host or not re.match(r'^V' + _E, text):
            return 'Vacancy', {match.group(1): -1}, match.group(1), match.group(2) or ''
    match = re.match(r'^(?:Int|int|Inter|inter|Interstitial|I|i)_' + _E + r'(?:_(.*))?$', text)
    if match and _element(match.group(1)):
        return 'Interstitial', {match.group(1): 1}, '', match.group(2) or ''
    match = re.match(r'^inter_(\d+)_' + _E + r'$', text)
    if match and _element(match.group(2)):
        return 'Interstitial', {match.group(2): 1}, '', match.group(1)
    match = re.match(r'^' + _E + r'_?(?:i|int|inter|I)(?:_(.*)|(\d+))?$', text)
    if match and _element(match.group(1)):
        return 'Interstitial', {match.group(1): 1}, '', match.group(2) or match.group(3) or ''
    match = re.match(r'^' + _E + r'_(?:on_)?' + _E + r'(?:_?(\d+))?(?:_(.*))?$', text) or \
        re.match(r'^' + _E + _E + r'(\d*)$', text)
    if match and match.lastindex and match.lastindex >= 4 and match.group(4) and \
            _parse_point(match.group(4), host_elements):
        return None
    if match and _element(match.group(1)) and _element(match.group(2)):
        added, site = match.group(1), match.group(2)
        if host and site not in host and added in host:
            added, site = site, added
        if added == site:
            return None
        return 'Substitution', {added: 1, site: -1}, site, match.group(3) or ''
    return None


def split_complex_name(name):
    """Parts of a complex name ('V_Cd+Cl_Te', 'V_{Cd}-Cl_{Te}', 'Va_O1_Va_Mg1', 'Cu_Zn&Sn_Zn'), or []."""
    text = _strip(name)
    for separator in (r'\s*\+\s*', r'&', r'--', r'-', r'\|'):
        parts = [p for p in re.split(separator, text) if p]
        if len(parts) > 1:
            return parts
    match = re.match(r'^((?:Va|V|v)_[A-Z][a-z]?\d*)_(.+)$', text)
    if match and parse_point_defect(match.group(2)):
        return [match.group(1), match.group(2)]
    return []


def _split_two_points(text, host_elements=None):
    """'Va_Mg1_Va_O1' -> ['Va_Mg1', 'Va_O1'] when the name is two point-defect names joined by _, else []."""
    pieces = _strip(text).split('_')
    for k in range(1, len(pieces)):
        a, b = '_'.join(pieces[:k]), '_'.join(pieces[k:])
        if _parse_point(a, host_elements) and parse_point_defect(b, host_elements) and \
                not _parse_point(a, host_elements)[3]:
            return [a, b]
    return []


def strip_charge(name):
    """A name without a charge written into it: 'V_Cd_-2' -> 'V_Cd', 'V_{Cd}^{+1}' -> 'V_{Cd}'."""
    text = str(name).strip()
    while True:
        new = _CHARGE_TAIL.sub('', text)
        if new == text or not new:
            return text
        text = new


def parse_defect_name(name, host_elements=None):
    """What a defect name says: {'defect_type', 'element_changes', 'site_element', 'label', 'parts'}.

    defect_type is 'Unknown' (element_changes {}) when the name cannot be
    read; then the converter asks.  A complex name ('V_Cd+Cl_Te') gives
    defect_type 'Complex', the summed element changes and its parts.
    """
    base = strip_charge(name)
    point = parse_point_defect(base, host_elements)
    if point:
        kind, changes, site, label = point
        return {'defect_type': kind, 'element_changes': changes, 'site_element': site, 'label': label, 'parts': []}
    parts = split_complex_name(base)
    parsed = [parse_point_defect(p, host_elements) for p in parts]
    if not parts:
        parts = _split_two_points(base, host_elements)
        parsed = [parse_point_defect(p, host_elements) for p in parts]
    if parts and all(parsed):
        changes = {}
        for kind, part_changes, _site, _label in parsed:
            for el, n in part_changes.items():
                changes[el] = changes.get(el, 0) + n
        return {'defect_type': 'Complex', 'element_changes': {k: v for k, v in changes.items() if v},
                'site_element': '', 'label': '',
                'parts': [{'defect_type': kind, 'site_element': site, 'element_changes': part_changes, 'name': part}
                          for part, (kind, part_changes, site, _label) in zip(parts, parsed)]}
    return {'defect_type': 'Unknown', 'element_changes': {}, 'site_element': '', 'label': '', 'parts': []}


def type_from_changes(changes):
    """Point-defect type that element changes fit ('Vacancy', ...), 'Complex' for more atoms, or 'Unknown'."""
    values = sorted(v for v in changes.values() if v)
    if values == [-1]:
        return 'Vacancy'
    if values == [1]:
        return 'Interstitial'
    if values == [-1, 1]:
        return 'Substitution'
    return 'Complex' if values else 'Unknown'


def group_name(kind, changes, site_element, label=''):
    """A group name the doped converter's naming reads (convert.proposed_names, convert.interstitial_label)."""
    if kind == 'Vacancy':
        return f'v_{site_element}' + (f'_{label}' if label else '')
    if kind == 'Substitution':
        added = [k for k, v in changes.items() if v > 0][0]
        return f'{added}_{site_element}' + (f'_{label}' if label else '')
    if kind == 'Interstitial':
        element = [k for k, v in changes.items() if v > 0][0]
        return f'{element}_i' + (f'_{label}' if label else '')
    return ''


# --------------------------------------------------------------------------
# extract
# --------------------------------------------------------------------------

def new_entry(name, group, charge, energy, defect_type='Unknown', element_changes=None, site_element='',
              site_class=None, multiplicity=1.0, sites_per_cell=None, site_density_cm3=None, spin_degeneracy=1.0,
              orientational_degeneracy=1.0, complex_parts=None, corrections=None, stable=True, label='', **extra):
    """One extract entry (the fields of the doped converter's entries).

    energy: formation energy at EF = VBM on the extract's energy reference
    (E_abs_mu0_eV).  multiplicity / sites_per_cell: sites per cell that the
    program's prefactor counts (degeneracies aside); site_density_cm3 is
    filled from them and the cell volume by :func:`effective_extract` when
    not given.
    """
    entry = {
        'doped_name': str(name),
        'group': str(group),
        'charge': int(charge),
        'E_abs_mu0_eV': float(energy),
        'corrections_eV': {str(k): float(v) for k, v in (corrections or {}).items()},
        'stable': bool(stable),
        'spin_degeneracy': float(spin_degeneracy),
        'orientational_degeneracy': float(orientational_degeneracy),
        'multiplicity': float(multiplicity),
        'sites_per_cell': None if sites_per_cell is None else float(sites_per_cell),
        'defect_type': defect_type,
        'site_element': site_element,
        'element_changes': {str(k): int(v) for k, v in (element_changes or {}).items() if int(v) != 0},
        'site_class': site_class,
        'nearest_host_atom': None,
        'complex_parts': list(complex_parts or []),
        'label': label,
        'relaxed_point_symmetry': '',
        'bulk_site_symmetry': '',
        'site_density_cm3': None if site_density_cm3 is None else float(site_density_cm3),
    }
    entry.update(extra)
    return entry


def entry_from_name(name, group, charge, energy, host_elements, **fields):
    """An entry whose type, element changes and site come from its name (parse_defect_name)."""
    parsed = parse_defect_name(name, host_elements)
    if not group:
        group = group_name(parsed['defect_type'], parsed['element_changes'], parsed['site_element'],
                           parsed['label']) or strip_charge(name)
    fields.setdefault('defect_type', parsed['defect_type'])
    fields.setdefault('element_changes', parsed['element_changes'])
    fields.setdefault('site_element', parsed['site_element'])
    fields.setdefault('complex_parts', parsed['parts'])
    fields.setdefault('label', parsed['label'])
    return new_entry(name, group, charge, energy, **fields)


def new_host(formula, elements=None, energy_reference='elemental', volume_A3=None, band_gap=None, vbm=0.0,
             dielectric=None, el_refs=None, chempot_limits=None, sites=None, dos=None, space_group='',
             lattice_constants=None, lattice_angles=None, site_defaults=None):
    """The host part of an extract.

    sites: list of {'name', 'element', 'wyckoff', 'multiplicity', 'density_cm3'}
    (symmetry classes of the cell, :func:`sites_from_structure`), or None
    when the program gives no structure: then the sites are made from the
    defects' host sites and site_defaults ({element: sites per cell}).
    """
    if energy_reference not in ENERGY_REFERENCES:
        raise ValueError(f'energy_reference must be one of {ENERGY_REFERENCES}')
    elements = list(elements or formula_elements(formula))
    dielectric = None if dielectric is None else np.asarray(dielectric, dtype=float)
    if dielectric is not None and dielectric.ndim == 0:
        dielectric = np.eye(3) * float(dielectric)
    elif dielectric is not None and dielectric.ndim == 1:
        dielectric = np.diag(dielectric)
    return {
        'formula': formula,
        'elements': elements,
        'energy_reference': energy_reference,
        'space_group': space_group,
        'primitive_volume_A3': None if volume_A3 is None else float(volume_A3),
        'conventional_lattice_constants_A': lattice_constants,
        'conventional_lattice_angles_deg': lattice_angles,
        'band_gap_eV': None if band_gap is None else float(band_gap),
        'vbm_eV': vbm,
        'dielectric_tensor': None if dielectric is None else dielectric.tolist(),
        'el_refs': dict(el_refs or {}),
        'chempot_limits': {str(k): dict(v) for k, v in (chempot_limits or {}).items()},
        'sites': sites,
        'structure_known': sites is not None,
        'site_defaults': dict(site_defaults or {}),
        'dos': dos,
    }


def sites_from_structure(structure):
    """Host sites (symmetry classes) of a pymatgen Structure, the space group and the conventional cell."""
    from ..doped_import.extract import _site_classes
    classes, analyzer = _site_classes(structure)
    conventional = analyzer.get_conventional_standard_structure()
    sites = [{k: v for k, v in item.items() if k != 'indices'} for item in classes]
    return sites, classes, analyzer.get_space_group_symbol(), conventional


def site_class_of(structure, classes, frac_coords):
    """Index of the site class nearest to a position (vacancies, substitutions) and its distance (A)."""
    distances = [structure[i].distance_and_image_from_frac_coords(frac_coords)[0] for i in range(len(structure))]
    nearest = int(np.argmin(distances))
    for k, item in enumerate(classes):
        if nearest in item['indices']:
            return k, float(distances[nearest])
    return None, float(distances[nearest])


def read_cell(path):
    """(volume A^3, {element: atoms per cell}, lattice constants, angles) of a structure file.

    POSCAR / CONTCAR are read directly (VASP 5 layout, with the element
    line); other formats (CIF, ...) need pymatgen.
    """
    name = str(path).upper()
    if 'POSCAR' in name or 'CONTCAR' in name or name.endswith('.VASP'):
        with open(path, encoding='utf-8') as handle:
            rows = [line.split() for line in handle]
        scale = float(rows[1][0])
        lattice = np.array([[float(v) for v in row[:3]] for row in rows[2:5]])
        volume = abs(float(np.linalg.det(lattice)))
        if scale > 0:
            lattice = lattice * scale
            volume *= scale ** 3
        else:
            lattice = lattice * (-scale / volume) ** (1 / 3)
            volume = -scale
        symbols, numbers = rows[5], [int(v) for v in rows[6]]
        counts = {}
        for symbol, number in zip(symbols, numbers):
            counts[symbol.split('_')[0].split('/')[0]] = counts.get(symbol, 0) + number
    else:
        from pymatgen.core import Structure
        structure = Structure.from_file(path)
        lattice = structure.lattice.matrix
        volume = structure.volume
        counts = {el.symbol: float(n) for el, n in structure.composition.items()}
    lengths = [float(np.linalg.norm(v)) for v in lattice]
    angles = [float(np.degrees(np.arccos(np.dot(lattice[i], lattice[j]) / lengths[i] / lengths[j])))
              for i, j in ((1, 2), (0, 2), (0, 1))]
    return float(volume), {k: float(v) for k, v in counts.items()}, lengths, angles


def apply_cell_file(host, path):
    """Fills a structureless host's volume, sites per cell and lattice from a structure file; returns a note."""
    volume, counts, lengths, angles = read_cell(path)
    host['primitive_volume_A3'] = volume
    host['site_defaults'] = dict(counts)
    host['conventional_lattice_constants_A'] = lengths
    host['conventional_lattice_angles_deg'] = angles
    return (f'Cell from {path}: {volume:.6g} A^3, atoms per cell '
            + ', '.join(f'{el} {n:g}' for el, n in counts.items()) + ' (lattice of this cell).')


def new_extract(program, source_file, host, entries, version='', reference=None, answers=None, notes=()):
    """The extract of a reader."""
    elements = list(host['elements'])
    for entry in entries:
        for element in entry['element_changes']:
            if element not in elements:
                elements.append(element)
    host = dict(host)
    host['all_elements'] = list(host['elements']) + [e for e in elements if e not in host['elements']]
    return plain({
        'format': EXTRACT_FORMAT,
        'source_program': program,
        'program_version': version,
        'source_file': str(source_file),
        'host': host,
        'entries': entries,
        'reference_concentrations': reference or {'T_K': None, 'fermi_level_eV': None, 'limits': {}},
        'answers': dict(answers or {}),
        'notes': list(notes),
    })


def save_extract(path, extract):
    with open(path, 'w', encoding='utf-8') as handle:
        json.dump(plain(extract), handle, indent=1)
        handle.write('\n')


def load_extract(path):
    with open(path, encoding='utf-8') as handle:
        extract = json.load(handle)
    if extract.get('format') != EXTRACT_FORMAT:
        raise ValueError(f'{path} is not a {EXTRACT_FORMAT} file')
    return extract


# --------------------------------------------------------------------------
# recipe: species, cell, energy reference
# --------------------------------------------------------------------------

def raw_groups(extract):
    """{group: [entry indices]} of the extract as the program grouped it."""
    groups = {}
    for i, entry in enumerate(extract['entries']):
        groups.setdefault(entry['group'], []).append(i)
    return groups


def species_of_group(extract, recipe, group):
    """(defect_type, element_changes, site_element) of a group after the recipe's species settings."""
    first = extract['entries'][raw_groups(extract)[group][0]]
    item = (recipe or {}).get('species', {}).get(group, {})
    kind = item.get('defect_type', first['defect_type'])
    changes = item.get('element_changes', first['element_changes'])
    site = item.get('site_element', first['site_element'])
    return kind, dict(changes), site


def needs_species(extract):
    """True when the program gives no element changes for some entries (or no structure for the sites)."""
    return any(e['defect_type'] == 'Unknown' for e in extract['entries']) or not extract['host']['structure_known']


def cell_volume(extract, recipe):
    """Cell volume (A^3) of the sites per cell: the recipe's value, else the program's (None if neither)."""
    value = (recipe or {}).get('cell', {}).get('volume_A3')
    return value if value is not None else extract['host'].get('primitive_volume_A3')


def host_site_elements(extract, recipe):
    """Host elements whose sites the vacancies and substitutions use (structure not known)."""
    out = list(extract['host']['elements'])
    for group in raw_groups(extract):
        kind, _changes, site = species_of_group(extract, recipe, group)
        if kind in ('Vacancy', 'Substitution') and site and site not in out:
            out.append(site)
    return out


def sites_per_cell(extract, recipe, element):
    """Number of host sites of an element per cell (structure not known): recipe, else the program's default."""
    value = (recipe or {}).get('cell', {}).get('sites_per_cell', {}).get(element)
    if value is not None:
        return float(value)
    defaults = dict(extract['host'].get('site_defaults', {}))
    value = defaults.get(element)
    if value is not None:
        return float(value)
    for entry in extract['entries']:
        if entry['defect_type'] in ('Vacancy', 'Substitution') and entry['sites_per_cell']:
            site = entry['site_element']
            defaults[site] = max(defaults.get(site, 0.0), float(entry['sites_per_cell']))
    if defaults.get(element):
        return float(defaults[element])
    counts = formula_counts(extract['host']['formula'])
    known = [(el, float(v)) for el, v in defaults.items() if el in counts and v]
    if element in counts and known:
        formula_units = known[0][1] / counts[known[0][0]]
        return counts[element] * formula_units
    return None


def missing_cell_inputs(extract, recipe):
    """What the cell still needs (volume, sites per cell) when the program gives no structure."""
    out = []
    if cell_volume(extract, recipe) is None:
        out.append('cell volume (A^3)')
    if not extract['host']['structure_known']:
        for element in host_site_elements(extract, recipe):
            if sites_per_cell(extract, recipe, element) is None:
                out.append(f'{element} sites per cell')
    return out


def effective_extract(extract, recipe):
    """The extract with the recipe's species and cell applied, in the form the doped converter reads.

    Raises ValueError when a value it needs is missing (cell volume, sites
    per cell); default_recipe and the window ask for those first.
    """
    x = copy.deepcopy(extract)
    host = x['host']
    groups = raw_groups(x)
    for group, indices in groups.items():
        kind, changes, site = species_of_group(extract, recipe, group)
        for i in indices:
            entry = x['entries'][i]
            entry['defect_type'] = kind
            entry['element_changes'] = changes
            entry['site_element'] = site
    volume = cell_volume(extract, recipe)
    if volume is None:
        raise ValueError('the cell volume is still needed (A^3)')
    host['primitive_volume_A3'] = float(volume)
    volume_cm3 = volume * 1e-24
    if not host['structure_known']:
        sites = []
        for element in host_site_elements(extract, recipe):
            per_cell = sites_per_cell(extract, recipe, element)
            if per_cell is None:
                raise ValueError(f'the number of {element} sites per cell is still needed')
            sites.append({'name': element, 'element': element, 'wyckoff': '', 'multiplicity': per_cell,
                          'density_cm3': per_cell / volume_cm3})
        host['sites'] = sites
        names = [s['element'] for s in sites]
        for entry in x['entries']:
            entry['site_class'] = names.index(entry['site_element']) \
                if entry['defect_type'] in ('Vacancy', 'Substitution') and entry['site_element'] in names else None
    interstitial_sites = (recipe or {}).get('interstitial_sites_per_cell', {})
    for entry in x['entries']:
        if entry['site_density_cm3'] is not None:
            continue
        per_cell = entry['sites_per_cell']
        if per_cell is None and entry['site_class'] is not None and convert.is_point_defect(entry):
            per_cell = host['sites'][entry['site_class']]['multiplicity']
        elif per_cell is None and entry['defect_type'] == 'Interstitial' and convert.is_point_defect(entry):
            per_cell = interstitial_sites.get(convert.interstitial_site_type(entry), 1.0)
        elif per_cell is None:
            per_cell = entry['multiplicity']
        entry['site_density_cm3'] = float(per_cell) / volume_cm3
        if entry['defect_type'] == 'Complex' and not entry['complex_parts']:
            entry['complex_parts'] = []
    elements = list(host['elements'])
    for entry in x['entries']:
        for element in entry['element_changes']:
            if element not in elements:
                elements.append(element)
    host['all_elements'] = elements
    return x


def converter_el_refs(extract, recipe):
    """The el_refs the doped converter subtracts: zeros (elemental), the user's (absolute), -mu (file_chempots)."""
    mode = extract['host']['energy_reference']
    elements = effective_elements(extract, recipe)
    if mode == 'elemental':
        return {el: 0.0 for el in elements}
    if mode == 'absolute':
        refs = dict(extract['host'].get('el_refs') or {})
        refs.update(recipe.get('reference_energies', {}))
        return {el: float(v) for el, v in refs.items() if v is not None}
    chempots = recipe.get('file_chempots', {})
    return {el: -float(v) for el, v in chempots.items() if v is not None}


def effective_elements(extract, recipe):
    elements = list(extract['host']['elements'])
    for group in raw_groups(extract):
        _kind, changes, _site = species_of_group(extract, recipe, group)
        for element in changes:
            if element not in elements:
                elements.append(element)
    return elements


def missing_energy_inputs(extract, recipe):
    """Elements whose reference energy (absolute) or file chemical potential (file_chempots) is still needed."""
    mode = extract['host']['energy_reference']
    if mode == 'elemental':
        return []
    refs = converter_el_refs(extract, recipe)
    return [el for el in effective_elements(extract, recipe) if el not in refs]


def converter_recipe(extract, recipe):
    """The recipe in the form pykroger.doped_import.convert reads (its el_refs from the energy reference)."""
    out = copy.deepcopy(recipe)
    out['el_refs'] = converter_el_refs(extract, recipe)
    return out


def _cell_defaults(extract):
    return {'volume_A3': None, 'sites_per_cell': {}}


def default_recipe(extract, extract_file=''):
    """Every choice that can be made automatically (the doped converter's, plus species and cell)."""
    recipe = {
        'format': RECIPE_FORMAT,
        'program': extract['source_program'],
        'extract_file': extract_file,
        'source_file': extract.get('source_file', ''),
        'species': {},
        'cell': _cell_defaults(extract),
        'reference_energies': {},
        'file_chempots': {},
    }
    try:
        x = effective_extract(extract, recipe)
    except ValueError:
        x = None
    base = convert.default_recipe(x) if x is not None else _empty_converter_recipe(extract)
    for key in ('interstitial_sites_per_cell', 'groups', 'defects', 'complexes', 'added_complexes',
                'metastable_configurations', 'reviewed_same_species', 'material'):
        recipe[key] = base[key]
    if x is not None:
        recipe['interstitial_sites_per_cell'] = interstitial_defaults(x)
        _complex_names_from_parts(x, recipe)
        _complex_constituent_defaults(x, recipe)
    recipe['material']['description'] = (f"{extract['host']['formula']} from {extract['source_program']}: "
                                         f"{extract.get('source_file', '')}")
    recipe['material']['sources'] = extract['source_program']
    recipe['el_refs'] = converter_el_refs(extract, recipe)
    return recipe


def _empty_converter_recipe(extract):
    host = extract['host']
    dummy = {'host': dict(host, sites=host['sites'] or [], primitive_volume_A3=host.get('primitive_volume_A3') or 1.0,
                          all_elements=host.get('all_elements', host['elements'])),
             'entries': [], 'source_file': extract.get('source_file', '')}
    base = convert.default_recipe(dummy)
    base['material']['name'] = host['formula']
    return base


def sync_recipe(extract, recipe):
    """After a change of species or cell: groups, defect settings and complexes for the names now in use.

    A group the user has not renamed (groups[g]['user_named'] false) takes
    the name proposed for its new species.
    """
    x = effective_extract(extract, recipe)
    fresh = convert.default_recipe(x)
    for group in list(recipe['groups']):
        if group not in fresh['groups']:
            del recipe['groups'][group]
    for group, item in fresh['groups'].items():
        old = recipe['groups'].get(group)
        if old is None:
            recipe['groups'][group] = item
        elif not old.get('user_named') and old['kroger_name'] != item['kroger_name']:
            convert.rename_unit(x, recipe, group, item['kroger_name'])
    for label, per_cell in interstitial_defaults(x).items():
        recipe['interstitial_sites_per_cell'].setdefault(label, per_cell)
    convert.sync_recipe(x, recipe)
    _complex_names_from_parts(x, recipe)
    _complex_constituent_defaults(x, recipe)
    recipe['el_refs'] = converter_el_refs(extract, recipe)
    return recipe


def interstitial_defaults(x):
    """{interstitial site type: sites per cell}: the program's number where it gives one, else 1."""
    out = {}
    for entry in x['entries']:
        if entry['defect_type'] != 'Interstitial' or not convert.is_point_defect(entry):
            continue
        label = convert.interstitial_site_type(entry)
        per_cell = entry.get('sites_per_cell')
        out[label] = max(out.get(label, 0.0), float(per_cell)) if per_cell else out.get(label, 1.0)
    return out


def part_name(part, sites=()):
    """KROGER-style name of a complex part: V_{Cd}, Cl_{Te}, Cd_{i} (the site's name when one site has that element)."""
    kind, changes, site = part['defect_type'], part['element_changes'], part.get('site_element', '')
    same = [s['name'] for s in sites or () if s['element'] == site]
    site_name = same[0] if len(same) == 1 else site
    added = [k for k, v in changes.items() if v > 0]
    if kind == 'Vacancy':
        return f'V_{{{site_name}}}'
    if kind == 'Substitution' and added:
        return f'{added[0]}_{{{site_name}}}'
    if kind == 'Interstitial' and added:
        return f'{added[0]}_{{i}}'
    return part.get('name', '?')


def proposed_names(x):
    """{group: KROGER name}: doped converter names; complexes with known parts named from them (V_{Cd}-Cl_{Te})."""
    names = convert.proposed_names(x)
    units = convert.units_of(x)
    taken = set(names.values())
    for unit, indices in units.items():
        entry = x['entries'][indices[0]]
        parts = entry.get('complex_parts') or []
        if convert.is_point_defect(entry) or len(parts) < 2:
            continue
        name = '-'.join(part_name(p, x['host']['sites']) for p in parts)
        if name not in taken:
            taken.discard(names[unit])
            names[unit] = name
            taken.add(name)
    return names


def _complex_names_from_parts(x, recipe):
    """Complexes whose parts the program (or the name) gives are named from them."""
    for group, name in proposed_names(x).items():
        item = recipe['groups'].get(group)
        if item and item['kroger_name'] != name and not item.get('user_named'):
            convert.rename_unit(x, recipe, group, name)


def _point_defect_signature(entry):
    return (entry['defect_type'], tuple(sorted(entry['element_changes'].items())), entry.get('site_element', ''))


def suggest_constituents(x, recipe, name):
    """[A, B] when the program records the two parts of complex `name` and each matches one KROGER defect, else None."""
    indices = convert.entries_of(x, recipe, name)
    if not indices:
        return None
    parts = x['entries'][indices[0]].get('complex_parts') or []
    if len(parts) != 2:
        return None
    signatures = {}
    for other in convert.defect_names(recipe):
        if other == name or other in recipe['complexes']:
            continue
        entry = x['entries'][convert.entries_of(x, recipe, other)[0]]
        signatures.setdefault(_point_defect_signature(entry), []).append(other)
    out = []
    for part in parts:
        key = (part['defect_type'], tuple(sorted({k: int(v) for k, v in part['element_changes'].items()}.items())),
               part.get('site_element', ''))
        matches = signatures.get(key, [])
        if len(matches) != 1:
            return None
        out.append(matches[0])
    return out


def _complex_constituent_defaults(x, recipe):
    for name, item in recipe['complexes'].items():
        if not all(item['constituents']):
            suggestion = suggest_constituents(x, recipe, name)
            if suggestion:
                item['constituents'] = suggestion
                item['from_program'] = True


def missing_inputs(extract, recipe):
    """Text of every input still needed before the database can be built."""
    out = [f'{v}' for v in missing_cell_inputs(extract, recipe)]
    mode = extract['host']['energy_reference']
    for element in missing_energy_inputs(extract, recipe):
        out.append(f'reference energy of {element} (eV/atom)' if mode == 'absolute' else
                   f'chemical potential of {element} at the conditions of the file (eV)')
    for group in raw_groups(extract):
        kind, changes, _site = species_of_group(extract, recipe, group)
        if kind == 'Unknown' or not changes:
            out.append(f'element changes of {group}')
    return out


# --------------------------------------------------------------------------
# build and check
# --------------------------------------------------------------------------

def build(extract, recipe):
    """(defects, material, log) through the doped converter (convert.build) on the effective extract."""
    missing = missing_inputs(extract, recipe)
    if missing:
        raise ValueError('Still needed: ' + '; '.join(missing))
    x = effective_extract(extract, recipe)
    db, material, log = convert.build(x, converter_recipe(extract, recipe))
    program = extract['source_program']
    db.defect_notes = [re.sub(r'^doped: ', f'{program}: ', n) for n in db.defect_notes]
    return db, material, log


def check_against_program(extract, recipe, db):
    """Dilute concentrations of the database vs the program's own, at its reference T, EF and conditions.

    Rows (conditions, chargestate, program name, KROGER cm^-3, program cm^-3,
    ratio, capped).  The program's values come from its own concentration
    formula (stored by the reader in reference_concentrations).  For
    'file_chempots' extracts the conditions are those of the file, so the
    chemical potentials are the recipe's file_chempots.
    """
    reference = extract.get('reference_concentrations') or {}
    limits = reference.get('limits') or {}
    if not limits or reference.get('T_K') is None:
        return []
    T = reference['T_K']
    EF = reference['fermi_level_eV']
    kT = KB_EV * T
    elements = list(db.element_names)
    mode = extract['host']['energy_reference']
    entries = {e['doped_name']: e for e in extract['entries']}
    rows = []
    for limit, values in limits.items():
        if mode == 'file_chempots':
            chempots = recipe.get('file_chempots', {})
        elif limit == 'absolute_zero':
            chempots = {el: -v for el, v in converter_el_refs(extract, recipe).items()}
        else:
            chempots = extract['host']['chempot_limits'].get(limit, {})
        mu = np.array([float(chempots.get(el, 0.0)) for el in elements])
        for i, name in enumerate(db.cs_names):
            source = db.cs_source_names[i]
            if source not in values or source not in entries:
                continue
            dG = db.cs_Eform[i] + db.cs_q[i] * EF - np.dot(db.cs_dm[i], mu)
            kroger = db.cs_tot_prefactor[i] * math.exp(-dG / kT)
            program = values[source]
            site_density = db.cs_site_prefactor[i] * db.cs_degen_factor_config[i] * db.cs_degen_factor_elec[i]
            capped = program >= 0.999 * site_density and kroger > program
            rows.append((limit, name, source, kroger, program, kroger / program if program else math.inf, capped))
    return rows


def check_summary(rows, program):
    """One line on the check: the largest deviation from the program's concentrations."""
    if not rows:
        return f'No check against {program}: the file gives no reference temperature, Fermi level and conditions.'
    compared = [r for r in rows if not r[6]]
    worst = max((abs(math.log(r[5])) for r in compared if r[5] > 0), default=0.0)
    text = (f'{len(compared)} concentrations compared with {program} at {len(set(r[0] for r in rows))} condition(s): '
            f'largest deviation {100 * (math.exp(worst) - 1):.2g} %.')
    capped = len(rows) - len(compared)
    if capped:
        text += f' {capped} more are capped by {program} at the site density.'
    return text


def dilute_reference(entries, T, EF, limits, energy_of, prefactor_of):
    """reference_concentrations from a program's own formula: N = prefactor * exp(-E(limit, EF)/kT).

    energy_of(entry, limit) -> formation energy at EF = VBM for that limit;
    prefactor_of(entry) -> cm^-3.
    """
    out = {'T_K': float(T), 'fermi_level_eV': float(EF), 'limits': {}}
    kT = KB_EV * T
    for limit in limits:
        values = {}
        for entry in entries:
            E = energy_of(entry, limit) + entry['charge'] * EF
            values[entry['doped_name']] = float(prefactor_of(entry) * math.exp(-E / kT))
        out['limits'][str(limit)] = values
    return out


# --------------------------------------------------------------------------
# recipe files
# --------------------------------------------------------------------------

def save_recipe(path, recipe):
    with open(path, 'w', encoding='utf-8') as handle:
        json.dump(plain(recipe), handle, indent=1)
        handle.write('\n')


def load_recipe(path):
    with open(path, encoding='utf-8') as handle:
        recipe = json.load(handle)
    if recipe.get('format') != RECIPE_FORMAT:
        raise ValueError(f'{path} is not a {RECIPE_FORMAT} file')
    return recipe
