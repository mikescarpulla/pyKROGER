"""Reading AiiDA-defects results (Muy et al., npj Comput. Mater. 9, 173 (2023),
https://github.com/epfl-theos/aiida-defects).

AiiDA keeps results as nodes of its database, so the converter reads a JSON
file of the Dicts of a finished DefectChemistry workchain, exported with
AiiDA (no AiiDA needed afterwards):

    from aiida import load_profile, orm
    import json
    load_profile()
    node = orm.load_node(PK)                      # the DefectChemistry workchain
    data = {'defect_info': node.inputs.defect_info.get_dict(),
            'defect_formation_energy': node.outputs.defect_formation_energy.get_dict(),
            'fermi_level': node.outputs.fermi_level.get_dict(),
            'chemical_potential': node.outputs.chemical_potential.get_dict()}
    if 'ref_energy' in node.inputs:               # elemental reference energies, when given
        data['ref_energy'] = node.inputs.ref_energy.get_dict()
    data['unitcell_volume'] = node.inputs.unitcell.get_cell_volume()
    json.dump(data, open('aiida_defects_export.json', 'w'))

defect_info: {defect: {N_site, species {element: +1 added / -1 removed},
defect_position, charges}}; defect_formation_energy: {case: {'uncorrected' |
'electrostatic' | 'electrostatic and alignment': {defect: {q: E}}}} at the
self-consistent Fermi level of each case (fermi_level: {case: EF above the
VBM}) with the chemical potentials of that case (chemical_potential:
{case: {element: [mu]}}).  AiiDA-defects' formation energy
(formation_energy/utils.get_defect_formation_energy) is
  E_defect - E_host + q (EF + VBM) - sum species_i mu_i + E_corr,
so the converter gives KROGER E(EF) - q EF + sum species_i mu_i - sum
species_i E_ref,i with the reference energies you give (ref_energy when
exported).  Sites: N_site per unit cell.  No migration, no complexes (a
defect is a set of species changes with one position).
"""

import json
import os

from .common import formula_elements, new_entry, new_extract, new_host, type_from_changes

PROGRAM = {
    'key': 'aiida_defects',
    'title': 'AiiDA-defects',
    'url': 'https://github.com/epfl-theos/aiida-defects',
    'patterns': ('*.json',),
    'file_kind': 'JSON export of a DefectChemistry workchain\'s Dicts (see the docs for the export snippet)',
    'needs': '',
    'energy_reference': 'absolute',
    'gives': 'defects with their species changes, sites per unit cell, charges, formation energies (uncorrected and '
             'corrected) at the self-consistent Fermi level and chemical potentials of each case, the elemental '
             'reference energies when exported',
    'migration': 'No.  AiiDA-defects computes formation energies, corrections, chemical potentials and the '
                 'self-consistent Fermi level; it has no migration.',
    'complexes': 'No.  A defect is a set of species changes at one position; a cluster has no constituents.',
}

LEVELS = ('electrostatic and alignment', 'electrostatic', 'uncorrected')


def _charge(key):
    return int(round(float(str(key).replace('q', '-'))))


def _value(value):
    if isinstance(value, (list, tuple)):
        return float(value[0])
    return float(value)


def read(path, formula, case='', level='electrostatic and alignment'):
    """The extract of an AiiDA-defects JSON export.

    case: which case of the workchain to read ('intrinsic' or a dopant;
    default: the first); level: which formation energies ('electrostatic and
    alignment' = fully corrected, as aiida-defects names them).
    """
    with open(path, encoding='utf-8') as handle:
        data = json.load(handle)
    for key in ('defect_info', 'defect_formation_energy', 'fermi_level', 'chemical_potential'):
        if key not in data:
            raise ValueError(f'{path} has no "{key}" (see pykroger.defect_import.aiida_defects_reader for the export)')
    if level not in LEVELS:
        raise ValueError(f'level must be one of {LEVELS}')
    cases = list(data['defect_formation_energy'])
    case = case or cases[0]
    energies = data['defect_formation_energy'][case][level]
    EF = _value(data['fermi_level'][case])
    mu = {el: _value(v) for el, v in data['chemical_potential'][case].items()}
    elements = formula_elements(formula)
    entries = []
    for name, info in data['defect_info'].items():
        if name not in energies:
            continue
        changes = {el: int(n) for el, n in info['species'].items() if int(n)}
        kind = type_from_changes(changes)
        site = [el for el, n in changes.items() if n < 0][0] if kind in ('Vacancy', 'Substitution') else ''
        for key, E in energies[name].items():
            q = _charge(key)
            E0 = float(E) - q * EF + sum(n * mu.get(el, 0.0) for el, n in changes.items())
            entries.append(new_entry(f'{name} q={q:+d}', name, q, E0, defect_type=kind, element_changes=changes,
                                     site_element=site, multiplicity=float(info.get('N_site', 1)),
                                     sites_per_cell=float(info.get('N_site', 1))))
    if not entries:
        raise ValueError(f'{path}: no formation energies for case {case} ({level})')
    refs = {el: _value(v) for el, v in (data.get('ref_energy') or {}).items()}
    host = new_host(formula, elements, 'absolute', data.get('unitcell_volume'), data.get('band_gap'), 0.0,
                    el_refs=refs, site_defaults={})
    host['el_ref_hints'] = {el: {'value': v, 'text': f'chemical potential of {el} in case {case}'}
                            for el, v in mu.items() if el not in refs}
    notes = [f'AiiDA-defects case {case} ({", ".join(cases)} in the file), {level} energies at EF = {EF:.4g} eV '
             f'above the VBM: {len(entries)} charge states.']
    if refs:
        notes.append('Elemental reference energies from ref_energy: '
                     + ', '.join(f'{k} {v:g}' for k, v in refs.items()))
    return new_extract('AiiDA-defects', os.path.abspath(path), host, entries,
                       answers={'migration': PROGRAM['migration'], 'complexes': PROGRAM['complexes']}, notes=notes)
