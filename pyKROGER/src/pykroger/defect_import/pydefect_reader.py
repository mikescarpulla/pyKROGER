"""Reading pydefect output (Kumagai et al., Phys. Rev. Mater. 5, 123803 (2021),
https://github.com/kumagai-group/pydefect).

Files (JSON and YAML written by pydefect; read without pydefect):
  defect_energy_summary.json  (needed; pydefect des) formation energies at
                              EF = VBM with every element at its standard
                              state, corrections, atom_io (atoms added > 0),
                              is_shallow, the chemical potentials of the
                              target vertices (rel_chem_pots), the CBM.
and, from the same folder or the folder above:
  supercell_info.json         the supercell, its transformation matrix, the
                              inequivalent sites (Mg1, O1, ...: wyckoff letter,
                              equivalent atoms) and interstitial sites;
  degeneracies.yaml           site (orientational x site) and spin
                              degeneracy of each charge state (pydefect
                              make_degeneracies);
  unitcell.yaml               VBM, CBM, dielectric tensors, effective masses;
  total_dos.json              the DOS of the unit cell (volume, Nc, Nv);
  defect_in.yaml              the complexes made by pydefect's complex maker
                              (replaced_sites: supercell atom index -> new
                              element or none for a vacancy), for their parts.
pydefect's concentrations are site x spin degeneracy x exp(-E/kT) / V of
the unit cell (analyzer/concentration/make_concentration.py); the converter
gives KROGER the same prefactors.  pydefect computes no migration barriers.
"""

import json
import os

import numpy as np

from .common import (dilute_reference, formula_elements, new_entry, new_extract, new_host, parse_defect_name,
                     type_from_changes)

PROGRAM = {
    'key': 'pydefect',
    'title': 'pydefect',
    'url': 'https://github.com/kumagai-group/pydefect',
    'patterns': ('defect_energy_summary.json', '*.json'),
    'file_kind': 'defect_energy_summary.json (other pydefect files read from beside it)',
    'needs': '',
    'energy_reference': 'elemental',
    'gives': ('formation energies at EF = VBM relative to the standard states with corrections, atoms added and '
              'removed, shallow flags, chemical potentials of the target vertices, band edges; from the files '
              'beside it: sites, interstitial sites, site and spin degeneracies, dielectric tensor, effective '
              'masses, DOS'),
    'migration': 'No.  pydefect computes formation energies, levels and concentrations; it has no NEB or migration.',
    'complexes': ('Partly.  pydefect can make complexes of vacancies and substitutions (defect_in.yaml, '
                  'replaced_sites), and those parts are read when defect_in.yaml is beside the summary; complexes '
                  'with interstitials, or made otherwise, have only a name, and you choose the constituents.'),
}


def _load(path):
    if path.endswith(('.yaml', '.yml')):
        import yaml
        with open(path, encoding='utf-8') as handle:
            return yaml.safe_load(handle)
    with open(path, encoding='utf-8') as handle:
        return json.load(handle)


def _beside(folder, name):
    for candidate in (os.path.join(folder, name), os.path.join(os.path.dirname(folder), name)):
        if os.path.exists(candidate):
            return candidate
    return None


def _lattice(structure):
    return np.asarray(structure['lattice']['matrix'], dtype=float)


def _sites(info):
    """Host sites per unit cell from supercell_info.json: [{'name', 'element', 'wyckoff', 'multiplicity'}]."""
    cells = int(round(abs(np.linalg.det(np.asarray(info['transformation_matrix'], dtype=float)))))
    out = []
    for name, site in info['sites'].items():
        atoms = site.get('equivalent_atoms') or [site.get('site_index')]
        out.append({'name': name, 'element': site['element'], 'wyckoff': site.get('wyckoff_letter') or '',
                    'multiplicity': len(atoms) / cells, 'equivalent_atoms': list(atoms)})
    return out, cells


def _complex_parts(defect_in, sites, host_elements):
    """{complex name: parts} from pydefect's defect_in.yaml for complexes (replaced_sites)."""
    out = {}
    for name, item in (defect_in or {}).items():
        if not isinstance(item, dict) or 'replaced_sites' not in item:
            continue
        parts = []
        for index, new in item['replaced_sites'].items():
            site = next((s for s in sites if int(index) in s['equivalent_atoms']), None)
            if site is None:
                parts = []
                break
            if new in (None, '', 'None', 'Va'):
                parts.append({'defect_type': 'Vacancy', 'site_element': site['element'],
                              'element_changes': {site['element']: -1}, 'name': f"Va_{site['name']}"})
            else:
                parts.append({'defect_type': 'Substitution', 'site_element': site['element'],
                              'element_changes': {new: 1, site['element']: -1}, 'name': f"{new}_{site['name']}"})
        if parts:
            out[name] = parts
    return out


def read(path, reference_T=1000.0, reference_fermi_level=None, allow_shallow=True):
    """The extract of a pydefect defect_energy_summary.json (and the pydefect files beside it).

    allow_shallow=False leaves out the charge states pydefect marks as
    shallow (as pydefect's plots do by default).
    """
    summary = _load(path)
    if 'defect_energies' not in summary or 'rel_chem_pots' not in summary:
        raise ValueError(f'{path} is not a pydefect defect_energy_summary.json')
    folder = os.path.dirname(os.path.abspath(path))
    found = {name: _beside(folder, name) for name in ('supercell_info.json', 'degeneracies.yaml', 'unitcell.yaml',
                                                      'total_dos.json', 'defect_in.yaml')}
    info = _load(found['supercell_info.json']) if found['supercell_info.json'] else None
    degeneracies = _load(found['degeneracies.yaml']) if found['degeneracies.yaml'] else {}
    unitcell = _load(found['unitcell.yaml']) if found['unitcell.yaml'] else {}
    total_dos = _load(found['total_dos.json']) if found['total_dos.json'] else None
    defect_in = _load(found['defect_in.yaml']) if found['defect_in.yaml'] else None
    title = summary.get('title') or ''
    host_elements = formula_elements(title)
    sites = None
    volume = None
    interstitials = []
    if info is not None:
        sites, _cells = _sites(info)
        unit = info.get('unitcell_structure') or info['structure']
        volume = abs(float(np.linalg.det(_lattice(unit))))
        if unit is info['structure']:
            volume /= _cells
        interstitials = info.get('interstitials') or []
        host_elements = host_elements or list(dict.fromkeys(s['element'] for s in sites))
    if total_dos is not None:
        volume = float(total_dos['volume'])
    parts_of = _complex_parts(defect_in, sites or [], host_elements)
    site_names = [s['name'] for s in sites] if sites else []
    entries = []
    missing_degeneracy = []
    for name, item in summary['defect_energies'].items():
        changes = {el: int(n) for el, n in item['atom_io'].items() if int(n)}
        parsed = parse_defect_name(name, host_elements)
        kind = type_from_changes(changes)
        site_class = None
        site_element = ''
        label = ''
        group_site = name.split('_', 1)[1] if '_' in name else ''
        if kind in ('Vacancy', 'Substitution'):
            site_element = [el for el, n in changes.items() if n < 0][0]
            if group_site in site_names:
                site_class = site_names.index(group_site)
        elif kind == 'Interstitial':
            label = parsed['label'] or (group_site.replace('i', '', 1) if group_site.startswith('i') else '')
        parts = parts_of.get(name) or (parsed['parts'] if kind == 'Complex' else [])
        group = name
        if kind == 'Interstitial':
            element = [el for el, n in changes.items() if n > 0][0]
            index = int(label) - 1 if label.isdigit() else None
            symmetry = interstitials[index].get('site_symmetry') if index is not None and index < len(interstitials) \
                else None
            group = f'{element}_i_{symmetry or label}' if (symmetry or label) else f'{element}_i'
        for charge, energy in zip(item['charges'], item['defect_energies']):
            if not allow_shallow and energy.get('is_shallow'):
                continue
            corrections = energy.get('energy_corrections') or {}
            E = float(energy['formation_energy']) + sum(float(v) for v in corrections.values())
            degeneracy = (degeneracies.get(name) or {}).get(charge) or (degeneracies.get(name) or {}).get(str(charge))
            if degeneracy:
                site_degeneracy, spin = float(degeneracy['site']), float(degeneracy['spin'])
            else:
                site_degeneracy, spin = None, 1.0
                missing_degeneracy.append(f'{name}_{charge}')
            multiplicity = sites[site_class]['multiplicity'] if site_class is not None else 1.0
            entries.append(new_entry(
                f'{name}_{charge}', group, charge, E, defect_type=kind, element_changes=changes,
                site_element=site_element, site_class=site_class, multiplicity=multiplicity,
                sites_per_cell=site_degeneracy if site_degeneracy is not None else multiplicity,
                spin_degeneracy=spin, complex_parts=parts, corrections=corrections, label=label,
                is_shallow=energy.get('is_shallow')))
    band_gap = float(summary['cbm'])
    dielectric = None
    if unitcell.get('ele_dielectric_const') and unitcell.get('ion_dielectric_const'):
        dielectric = (np.asarray(unitcell['ele_dielectric_const'], dtype=float) +
                      np.asarray(unitcell['ion_dielectric_const'], dtype=float))
    dos = None
    if unitcell.get('electron_mass') and unitcell.get('hole_mass'):
        me = float(np.mean(np.diag(np.asarray(unitcell['electron_mass'], dtype=float))))
        mh = float(np.mean(np.diag(np.asarray(unitcell['hole_mass'], dtype=float))))
        dos = {'Nc_300K_cm3': 2.50945e19 * abs(me) ** 1.5, 'Nv_300K_cm3': 2.50945e19 * abs(mh) ** 1.5,
               'dos_gap_eV': band_gap, 'source': 'effective masses in unitcell.yaml (average of the diagonal)'}
    host_sites = None
    if sites is not None and volume:
        host_sites = [{'name': s['name'], 'element': s['element'], 'wyckoff': s['wyckoff'],
                       'multiplicity': s['multiplicity'], 'density_cm3': s['multiplicity'] / (volume * 1e-24)}
                      for s in sites]
    lattice = None
    angles = None
    if info is not None:
        matrix = _lattice(info.get('unitcell_structure') or info['structure'])
        lattice = [float(np.linalg.norm(v)) for v in matrix]
        angles = [float(np.degrees(np.arccos(np.dot(matrix[i], matrix[j]) / lattice[i] / lattice[j])))
                  for i, j in ((1, 2), (0, 2), (0, 1))]
    host = new_host(title.replace('_', '') or ''.join(host_elements), host_elements, 'elemental', volume, band_gap,
                    0.0, dielectric=dielectric, el_refs={}, chempot_limits=summary['rel_chem_pots'], sites=host_sites,
                    dos=dos, space_group=(info or {}).get('space_group', ''), lattice_constants=lattice,
                    lattice_angles=angles)
    reference = None
    if volume:
        EF = 0.5 * band_gap if reference_fermi_level is None else float(reference_fermi_level)
        chempots = summary['rel_chem_pots']
        reference = dilute_reference(
            entries, reference_T, EF, list(chempots),
            lambda e, limit: e['E_abs_mu0_eV'] - sum(n * chempots[limit].get(el, 0.0)
                                                     for el, n in e['element_changes'].items()),
            lambda e: e['sites_per_cell'] * e['spin_degeneracy'] / (volume * 1e-24))
    notes = [f"pydefect: {len(summary['defect_energies'])} defects, {len(entries)} charge states, target vertices "
             f"{', '.join(summary['rel_chem_pots'])}."]
    for name, file_path in found.items():
        notes.append(f'{name}: {"read from " + file_path if file_path else "not found beside the summary"}')
    if missing_degeneracy:
        notes.append('No degeneracies.yaml entry (site degeneracy = site multiplicity, spin 1) for: '
                     + ', '.join(missing_degeneracy[:12]) + (' ...' if len(missing_degeneracy) > 12 else ''))
    if info is None:
        notes.append('No supercell_info.json: sites are made per element from the names.')
        site_defaults = {}
        for entry in entries:
            if entry['defect_type'] in ('Vacancy', 'Substitution'):
                site_defaults.setdefault(entry['site_element'], 1.0)
        host['site_defaults'] = site_defaults
    return new_extract('pydefect', path, host, entries, reference=reference,
                       answers={'migration': PROGRAM['migration'], 'complexes': PROGRAM['complexes']}, notes=notes)
