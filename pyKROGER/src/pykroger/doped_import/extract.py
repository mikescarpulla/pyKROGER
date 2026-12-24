"""Reading the output of doped (Kavanagh et al., https://github.com/SMTG-Bham/doped).

:func:`read_doped` opens a doped ``DefectThermodynamics`` JSON file (made by
``thermo.to_json()`` or ``dumpfn(thermo, ...)``, also .json.gz) or a dict of
``DefectEntry`` objects (``dumpfn(defect_dict, ...)``, from
``DefectsParser``) and returns a plain *extract*: a dict of numbers, text
and lists, with no doped or pymatgen objects, which :func:`save_extract`
writes as JSON (format "KROGER doped extract 1") and :func:`load_extract`
reads back without doped.  Only this module needs doped (and pymatgen); the
rest of pykroger.doped_import works from the extract.

What doped gives and what the extract holds
-------------------------------------------
host:
  formula, elements, the bulk primitive cell (lattice, volume), the
  conventional cell, the band gap and VBM of the thermodynamics object, the
  dielectric tensor used for the charge corrections, the elemental reference
  energies (el_refs, eV/atom) and chemical potential limits (formal mu,
  relative to el_refs) when the file has them, the bulk DOS (when the file
  has one: effective densities of states Nc, Nv at 300 K, Boltzmann
  integrals from the band edges of the DOS), and the inequivalent sites of
  the bulk primitive cell (symmetry classes) with their densities.
entries (one per DefectEntry):
  doped name, the doped defect group it belongs to (thermo.all_entries:
  charge states and metastable configurations of one defect), charge, the
  formation energy at EF = VBM with every DFT chemical potential zero
  (E_abs_mu0; the formation energy relative to the elemental references is
  E_abs_mu0 - sum_i n_i el_ref_i), the corrections, whether doped calls the
  charge state stable, spin and orientational degeneracies, site
  multiplicity (per bulk primitive cell), defect type, element changes, the
  bulk site class (vacancies, substitutions) or nearest host atom
  (interstitials), and the constituents when the defect is a pymatgen
  DefectComplex.
reference_concentrations:
  doped's own dilute equilibrium concentration of every entry
  (DefectEntry.equilibrium_concentration, no site competition) at one
  temperature and Fermi level for each chemical potential limit, so the
  converted database can be checked against doped without doped.

What doped does not give (asked for by the converter window): migration
barriers and diffusion prefactors (doped only writes linearly interpolated
start paths for NEB / configuration-coordinate calculations,
doped.utils.configurations; the barriers come from NEB runs outside doped),
the constituents of defect complexes (doped 3.2 generates and parses point
defects only: vacancies, substitutions, interstitials; complexes are on its
development list, docs/Dev_ToDo.md), and the temperature dependence of the
band gap, carrier masses and mobilities.
"""

import contextlib
import gzip
import io
import json
import math
import re
import warnings

import numpy as np

EXTRACT_FORMAT = 'KROGER doped extract 1'
KB_EV = 8.617333262e-5


def _plain(value):
    """numpy / pymatgen scalars and arrays -> JSON-able Python values."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if math.isfinite(value) else str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _load_doped_object(path):
    from monty.serialization import loadfn
    try:
        from doped.thermodynamics import DefectThermodynamics
    except ImportError as error:
        raise ImportError('Reading doped files needs doped (pip install doped); a saved extract '
                          '(load_extract) needs only pyKROGER.') from error
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        obj = loadfn(path)
        if isinstance(obj, DefectThermodynamics):
            return obj
        if isinstance(obj, dict) and obj and all(type(v).__name__ == 'DefectEntry' for v in obj.values()):
            return DefectThermodynamics(list(obj.values()), check_compatibility=False)
        if isinstance(obj, list) and obj and all(type(v).__name__ == 'DefectEntry' for v in obj):
            return DefectThermodynamics(obj, check_compatibility=False)
    raise ValueError(f'{path} holds neither a doped DefectThermodynamics nor a dict or list of DefectEntry objects '
                     f'(found {type(obj).__name__})')


def _dielectric(entry):
    value = entry.calculation_metadata.get('dielectric') if entry.calculation_metadata else None
    if value is None:
        return None
    array = np.asarray(value, dtype=float)
    if array.ndim == 0:
        array = np.eye(3) * float(array)
    elif array.ndim == 1:
        array = np.diag(array)
    return array


def _effective_densities(dos, T=300.0):
    """Nc, Nv (cm^-3) at T from a pymatgen FermiDos: Boltzmann integrals from its band edges, and its gap."""
    energies = np.asarray(dos.energies, dtype=float)
    densities = np.asarray(dos.get_densities(), dtype=float)  # states/eV per cell, spins summed
    cbm, vbm = dos.get_cbm_vbm()
    kT = KB_EV * T
    volume_cm3 = dos.structure.volume * 1e-24
    conduction = energies >= cbm
    valence = energies <= vbm
    Nc = np.trapezoid(densities[conduction] * np.exp(-(energies[conduction] - cbm) / kT), energies[conduction]) / volume_cm3
    Nv = np.trapezoid(densities[valence] * np.exp(-(vbm - energies[valence]) / kT), energies[valence]) / volume_cm3
    return float(Nc), float(Nv), float(cbm - vbm)


def _site_classes(structure):
    """Inequivalent sites of the bulk primitive cell: one entry per symmetry class."""
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    analyzer = SpacegroupAnalyzer(structure, symprec=0.01)
    symmetrized = analyzer.get_symmetrized_structure()
    volume_cm3 = structure.volume * 1e-24
    classes = []
    counts = {}
    for indices, wyckoff in zip(symmetrized.equivalent_indices, symmetrized.wyckoff_symbols):
        element = structure[indices[0]].specie.symbol
        counts[element] = counts.get(element, 0) + 1
        classes.append({'element': element, 'wyckoff': wyckoff, 'indices': [int(i) for i in indices],
                        'multiplicity': len(indices), 'density_cm3': len(indices) / volume_cm3})
    for item in classes:
        same = [c for c in classes if c['element'] == item['element']]
        item['name'] = item['element'] if len(same) == 1 else f"{item['element']}{same.index(item) + 1}"
    return classes, analyzer


def _site_class_of(structure, classes, site):
    """Index of the bulk site class at the position of a vacancy or substitution."""
    distances = [structure[i].distance_and_image_from_frac_coords(site.frac_coords)[0] for i in range(len(structure))]
    nearest = int(np.argmin(distances))
    for k, item in enumerate(classes):
        if nearest in item['indices']:
            return k, float(distances[nearest])
    return None, float(distances[nearest])


def _nearest_host_atom(structure, site):
    distances = [structure[i].distance_and_image_from_frac_coords(site.frac_coords)[0] for i in range(len(structure))]
    order = np.argsort(distances)
    return structure[int(order[0])].specie.symbol, float(distances[int(order[0])])


def _element_changes(defect):
    return {str(getattr(k, 'symbol', k)): int(v) for k, v in defect.element_changes.items() if int(v) != 0}


def _complex_parts(defect):
    parts = getattr(defect, 'defects', None)
    if not parts:
        return []
    out = []
    for part in parts:
        out.append({'defect_type': part.defect_type.name, 'site_element': part.site.specie.symbol,
                    'element_changes': _element_changes(part), 'name': getattr(part, 'name', '')})
    return out


def _align_site_names(host, entries):
    """Names the inequivalent sites of an element as doped numbers them ('V_S_1' -> site S1) when its
    vacancy or substitution names give one number per site class."""
    numbers = {}
    for entry in entries:
        k = entry['site_class']
        if k is None:
            continue
        element = host['sites'][k]['element']
        match = re.match(rf'^(?:[vV]|vac|[A-Z][a-z]?)_{element}_(\d+)$', entry['group'])
        if match:
            numbers.setdefault(element, {}).setdefault(k, set()).add(int(match.group(1)))
    for element, by_class in numbers.items():
        classes = [k for k, item in enumerate(host['sites']) if item['element'] == element]
        if len(classes) < 2 or sorted(by_class) != classes:
            continue
        chosen = {k: next(iter(v)) for k, v in by_class.items() if len(v) == 1}
        if len(chosen) == len(classes) and len(set(chosen.values())) == len(classes):
            for k, n in chosen.items():
                host['sites'][k]['name'] = f'{element}{n}'


def _vbm(entry, thermo):
    """The VBM doped uses for an entry (its own calculation_metadata vbm, else the thermodynamics VBM)."""
    return (entry.calculation_metadata or {}).get('vbm', thermo.vbm)


def _absolute_formation_energy(entry, thermo):
    """Formation energy at EF = VBM (doped's VBM of the entry) with every DFT chemical potential zero."""
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter('ignore')
        return float(entry.formation_energy(chempots=None, el_refs=None, vbm=_vbm(entry, thermo), fermi_level=0.0))


def read_doped(path, reference_T=1000.0, reference_fermi_level=None):
    """The extract (a plain dict) of a doped DefectThermodynamics or DefectEntry-dict JSON file.

    reference_T (K) and reference_fermi_level (eV above the VBM; default
    mid-gap) set the point at which doped's own concentrations are stored
    for checking the converted database.
    """
    import doped
    import pymatgen.core
    thermo = _load_doped_object(path)
    entries = list(thermo.defect_entries.values())
    if not entries:
        raise ValueError(f'{path} holds no defect entries')
    first = entries[0]
    bulk = first.defect.structure
    classes, analyzer = _site_classes(bulk)
    conventional = analyzer.get_conventional_standard_structure()
    dielectric = _dielectric(first)
    host = {
        'formula': bulk.composition.reduced_formula,
        'elements': [el.symbol for el in bulk.composition.elements],
        'space_group': analyzer.get_space_group_symbol(),
        'primitive_lattice_constants_A': list(bulk.lattice.abc),
        'primitive_lattice_angles_deg': list(bulk.lattice.angles),
        'primitive_volume_A3': bulk.volume,
        'conventional_lattice_constants_A': list(conventional.lattice.abc),
        'conventional_lattice_angles_deg': list(conventional.lattice.angles),
        'band_gap_eV': thermo.band_gap,
        'vbm_eV': thermo.vbm,
        'dielectric_tensor': None if dielectric is None else dielectric.tolist(),
        'el_refs': dict(thermo.el_refs) if thermo.el_refs else {},
        'chempot_limits': {},
        'sites': [{k: v for k, v in item.items() if k != 'indices'} for item in classes],
        'dos': None,
    }
    if thermo.chempots and 'limits_wrt_el_refs' in thermo.chempots:
        host['chempot_limits'] = {str(k): dict(v) for k, v in thermo.chempots['limits_wrt_el_refs'].items()}
    if getattr(thermo, 'bulk_dos', None) is not None:
        try:
            Nc, Nv, gap = _effective_densities(thermo.bulk_dos)
            host['dos'] = {'Nc_300K_cm3': Nc, 'Nv_300K_cm3': Nv, 'dos_gap_eV': gap}
        except Exception as error:  # a DOS that cannot be integrated: reported, the rest goes on
            host['dos'] = {'error': str(error)}
    groups = {}
    for group, members in thermo.all_entries.items():
        for entry in members:
            groups[id(entry)] = group
    stable = {id(e) for e in thermo.all_stable_entries}
    elements = set(host['elements'])
    out_entries = []
    for entry in entries:
        defect = entry.defect
        changes = _element_changes(defect)
        elements.update(changes)
        item = {
            'doped_name': entry.name,
            'group': groups.get(id(entry), entry.name.rsplit('_', 1)[0]),
            'charge': int(entry.charge_state),
            'E_abs_mu0_eV': _absolute_formation_energy(entry, thermo),
            'corrections_eV': {str(k): float(v) for k, v in (entry.corrections or {}).items()},
            'stable': id(entry) in stable,
            'spin_degeneracy': float(entry.degeneracy_factors.get('spin degeneracy', 1.0)),
            'orientational_degeneracy': float(entry.degeneracy_factors.get('orientational degeneracy', 1.0)),
            'multiplicity': float(defect.multiplicity),
            'defect_type': defect.defect_type.name,
            'site_element': defect.site.specie.symbol,
            'element_changes': changes,
            'site_class': None,
            'nearest_host_atom': None,
            'complex_parts': _complex_parts(defect),
            'relaxed_point_symmetry': (entry.calculation_metadata or {}).get('relaxed point symmetry', ''),
            'bulk_site_symmetry': (entry.calculation_metadata or {}).get('bulk site symmetry', ''),
            'site_density_cm3': float(entry.bulk_site_concentration),
        }
        if item['defect_type'] in ('Vacancy', 'Substitution'):
            k, _distance = _site_class_of(bulk, classes, defect.site)
            item['site_class'] = k
        elif item['defect_type'] == 'Interstitial':
            symbol, distance = _nearest_host_atom(bulk, defect.site)
            item['nearest_host_atom'] = {'element': symbol, 'distance_A': distance}
        out_entries.append(item)
    _align_site_names(host, out_entries)
    host['all_elements'] = host['elements'] + sorted(elements - set(host['elements']))
    reference = {'T_K': float(reference_T), 'fermi_level_eV': None, 'limits': {}}
    if thermo.band_gap is not None and host['el_refs']:
        EF = 0.5 * thermo.band_gap if reference_fermi_level is None else float(reference_fermi_level)
        reference['fermi_level_eV'] = EF
        for limit in list(host['chempot_limits']) or [None]:
            values = {}
            for entry in entries:
                with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
                    warnings.simplefilter('ignore')
                    values[entry.name] = float(entry.equilibrium_concentration(
                        temperature=reference_T, chempots=thermo.chempots, limit=limit, el_refs=thermo.el_refs,
                        fermi_level=EF, vbm=_vbm(entry, thermo), site_competition=False))
            reference['limits'][str(limit)] = values
    return _plain({
        'format': EXTRACT_FORMAT,
        'source_file': str(path),
        'doped_version': getattr(doped, '__version__', ''),
        'pymatgen_version': getattr(pymatgen.core, '__version__', ''),
        'host': host,
        'entries': out_entries,
        'reference_concentrations': reference,
    })


def save_extract(path, extract):
    """Write an extract as JSON."""
    with open(path, 'w', encoding='utf-8') as handle:
        json.dump(extract, handle, indent=1)
        handle.write('\n')


def load_extract(path):
    """Read an extract written by :func:`save_extract` (needs no doped)."""
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as handle:
        extract = json.load(handle)
    if extract.get('format') != EXTRACT_FORMAT:
        raise ValueError(f'{path} is not a {EXTRACT_FORMAT} file')
    return extract


def read_any(path):
    """An extract from a saved extract or from a doped file (needs doped)."""
    try:
        return load_extract(path)
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError):
        return read_doped(path)
