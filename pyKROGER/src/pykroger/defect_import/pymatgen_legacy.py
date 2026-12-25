"""Reading PyCDT and legacy pymatgen defect files (Broberg et al., Comput. Phys. Commun. 226, 165
(2018); pymatgen.analysis.defects before pymatgen 2022.5, which PyCDT 2, atomate's first defect
workflows and the first Materials Project defect data used).

Files: JSON with DefectEntry objects of the old pymatgen.analysis.defects.core
(Vacancy, Substitution, Interstitial with the bulk structure, defect site,
charge and multiplicity; uncorrected_energy = E_defect - E_bulk;
corrections; parameters with the VBM): a DefectPhaseDiagram (its
"entries"), a list of DefectEntry, or the dict of PyCDT's
PostProcess.compile_all() ("defects", "vbm", "gap", "epsilon",
"mu_range").  These classes no longer exist in pymatgen, so the JSON is
read as plain data; the structures and sites are read with today's
pymatgen (pip install pymatgen).

The old DefectEntry.formation_energy is
  uncorrected_energy + sum(corrections) + q (vbm + EF) - sum_i n_i mu_i
with absolute (DFT) chemical potentials, so the converter gives KROGER the
value at EF = VBM and mu = 0 minus sum_i n_i E_ref,i with the elemental
reference energies you give; PyCDT's mu_range facets are shown as hints.
Concentrations: multiplicity / V_bulk x exp(-E/kT).  No spin or
orientational degeneracy, no complexes (the old classes had none), no
migration.
"""

import gzip
import json
import os

from .common import dilute_reference, new_entry, new_extract, new_host, site_class_of, sites_from_structure

PROGRAM = {
    'key': 'pymatgen_legacy',
    'title': 'PyCDT / legacy pymatgen defects',
    'url': 'https://github.com/mbkumar/pycdt',
    'patterns': ('*.json', '*.json.gz'),
    'file_kind': 'JSON of old pymatgen DefectEntry objects (DefectPhaseDiagram, list, or PyCDT compile_all)',
    'needs': 'pymatgen',
    'energy_reference': 'absolute',
    'gives': 'defect type, site and multiplicity in the bulk cell, charge, E_defect - E_bulk, corrections, VBM, '
             'band gap, dielectric constant and chemical potential facets (PyCDT)',
    'migration': 'No.  PyCDT and the old pymatgen defect classes compute formation energies and concentrations only.',
    'complexes': 'No.  The old classes have vacancies, substitutions and interstitials only.',
}


def _load(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as handle:
        return json.load(handle)


def _entry_dicts(data):
    """DefectEntry dicts and the host values of whatever the file holds."""
    host = {}
    if isinstance(data, dict) and data.get('@class') == 'DefectPhaseDiagram':
        host = {'vbm': data.get('vbm'), 'gap': data.get('band_gap')}
        return data['entries'], host
    if isinstance(data, dict) and 'defects' in data:
        host = {'vbm': data.get('vbm'), 'gap': data.get('gap'), 'epsilon': data.get('epsilon'),
                'mu_range': data.get('mu_range')}
        return data['defects'], host
    if isinstance(data, dict) and data.get('@class') == 'DefectEntry':
        return [data], host
    if isinstance(data, list):
        return data, host
    if isinstance(data, dict):
        values = list(data.values())
        if values and all(isinstance(v, dict) and v.get('@class') == 'DefectEntry' for v in values):
            return values, host
    raise ValueError('expected old pymatgen DefectEntry dicts (DefectPhaseDiagram, list, or PyCDT compile_all)')


def read(path, reference_T=1000.0, reference_fermi_level=None):
    """The extract of a PyCDT / legacy pymatgen defects JSON file."""
    from pymatgen.core import PeriodicSite, Structure
    items, host_values = _entry_dicts(_load(path))
    items = [d for d in items if isinstance(d, dict) and 'defect' in d]
    if not items:
        raise ValueError(f'{path} holds no DefectEntry')
    bulk = Structure.from_dict(items[0]['defect']['structure'])
    sites, classes, space_group, conventional = sites_from_structure(bulk)
    volume = bulk.volume
    for site in sites:
        site['density_cm3'] = site['multiplicity'] / (volume * 1e-24)
    entries = []
    vbms = set()
    for item in items:
        defect = item['defect']
        kind = defect['@class']
        site = PeriodicSite.from_dict(defect['defect_site'])
        element = site.specie.symbol
        q = int(defect.get('charge', 0))
        multiplicity = float(defect.get('multiplicity') or 1)
        parameters = item.get('parameters') or {}
        vbm = parameters.get('vbm', host_values.get('vbm'))
        if vbm is None:
            raise ValueError(f'{path}: an entry has no VBM (parameters["vbm"]); its formation energy cannot be put '
                             'at EF = VBM')
        vbms.add(round(float(vbm), 6))
        corrections = {k: float(v) for k, v in (item.get('corrections') or {}).items()}
        E = float(item['uncorrected_energy']) + sum(corrections.values()) + q * float(vbm)
        site_class = None
        if kind == 'Vacancy':
            changes = {element: -1}
            site_class, _d = site_class_of(bulk, classes, site.frac_coords)
            site_element = element
            group = f'v_{element}'
        elif kind == 'Substitution':
            site_class, _d = site_class_of(bulk, classes, site.frac_coords)
            site_element = sites[site_class]['element']
            changes = {element: 1, site_element: -1}
            group = f'{element}_{site_element}'
        elif kind == 'Interstitial':
            changes = {element: 1}
            site_element = ''
            label = defect.get('site_name') or ''
            group = f'{element}_i' + (f'_{label}' if label else '')
        else:
            raise ValueError(f'{path}: unknown defect class {kind}')
        if site_class is not None and kind in ('Vacancy', 'Substitution') and \
                sum(1 for s in sites if s['element'] == site_element) > 1:
            group += f"_{sites[site_class]['name']}"
        entries.append(new_entry(f'{group} q={q:+d}', group, q, E, defect_type=kind, element_changes=changes,
                                 site_element=site_element, site_class=site_class, multiplicity=multiplicity,
                                 sites_per_cell=multiplicity, corrections=corrections,
                                 entry_id=str(item.get('entry_id') or '')))
    gap = host_values.get('gap')
    if gap is None:
        gaps = {(item.get('parameters') or {}).get('gap') for item in items} - {None}
        gap = min(gaps) if gaps else None
    epsilon = host_values.get('epsilon')
    host = new_host(bulk.composition.reduced_formula, [el.symbol for el in bulk.composition.elements], 'absolute',
                    volume, gap, 0.0, dielectric=epsilon, sites=sites, space_group=space_group,
                    lattice_constants=list(conventional.lattice.abc), lattice_angles=list(conventional.lattice.angles))
    hints = {}
    for facet, mus in (host_values.get('mu_range') or {}).items():
        for element, value in (mus or {}).items():
            hints.setdefault(str(element), {'value': float(value),
                                            'text': f'chemical potential of {element} at the facet "{facet}" of '
                                                    'PyCDT\'s mu_range (the reference only at that element\'s '
                                                    'rich limit)'})
    host['el_ref_hints'] = hints
    reference = None
    if gap is not None:
        EF = 0.5 * gap if reference_fermi_level is None else float(reference_fermi_level)
        reference = dilute_reference(entries, reference_T, EF, ['absolute_zero'], lambda e, _l: e['E_abs_mu0_eV'],
                                     lambda e: e['multiplicity'] / (volume * 1e-24))
    notes = [f'{len(entries)} DefectEntry objects; bulk {bulk.composition.reduced_formula} ({space_group}), '
             f'{volume:.4g} A^3.']
    if len(vbms) > 1:
        notes.append(f'The entries use different VBMs ({sorted(vbms)} eV); each keeps its own.')
    return new_extract('PyCDT / pymatgen (legacy)', os.path.abspath(path), host, entries, reference=reference,
                       answers={'migration': PROGRAM['migration'], 'complexes': PROGRAM['complexes']}, notes=notes)


def legacy_entry_dict(structure, kind, site, charge, multiplicity, uncorrected_energy, corrections, vbm,
                      substitute=None):
    """A DefectEntry dict in the old pymatgen layout (for tests and for users without the old classes).

    site: a pymatgen PeriodicSite of the bulk structure (substitute: the new
    element for a Substitution, whose site then carries that element, as
    the old classes stored it).
    """
    from pymatgen.core import PeriodicSite
    if kind == 'Substitution':
        site = PeriodicSite(substitute, site.frac_coords, structure.lattice)
    return {'@module': 'pymatgen.analysis.defects.core', '@class': 'DefectEntry',
            'defect': {'@module': 'pymatgen.analysis.defects.core', '@class': kind, 'structure': structure.as_dict(),
                       'defect_site': site.as_dict(), 'charge': int(charge), 'multiplicity': int(multiplicity)},
            'uncorrected_energy': float(uncorrected_energy), 'corrections': dict(corrections),
            'parameters': {'vbm': float(vbm)}, 'entry_id': None}
