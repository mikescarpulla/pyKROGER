"""Reading PyDEF exports (Stoliaroff et al., Chem. Phys. Lett. 671, 15 (2017) and Péan et al.,
Chem. Phys. Lett. 671, 124 (2017); PyDEF 1.1 https://github.com/PyDEF/PyDEF and PyDEF 2.0
https://github.com/PyDEF2/PyDEF-2.0).

File: the text a defect study writes with "Export results" (PyDEF 1.1
Defect_Study.save_results, tab-separated; PyDEF 2.0 DefectStudy.export, tab
or comma separated), read without PyDEF.  One file per defect study; give a
folder to read every export in it.  Sections:
  HOST CELL       total energy, VBM, CBM, gap of the host supercell;
  GAP CORRECTION  VBM and CBM shifts (already in the corrections below);
  DEFECTS         each defect of the study: name, type (Vacancy,
                  Interstitial, Substitutional), atoms (removed&added), the
                  chemical potential used (eV, absolute; for a substitution
                  mu(removed) - mu(added)) and n (+1 removed, -1 added);
  DEFECT CELLS    each charge state: name, charge, total energy, the
                  corrections and their total.
PyDEF's formation energy (Defect_Cell_Study.E_for_0, e_for_0) is
  E_defect - E_host + sum n mu + q VBM + total correction,
so the converter gives KROGER E_defect - E_host + q VBM + total correction
- sum n E_ref with the elemental reference energies you give.  A study with
two or more defects is a complex, and its DEFECTS rows are its parts.
What the export does not give: the number of sites (PyDEF 2.0 asks for it
when computing concentrations, per host cell, and does not export it),
migration (PyDEF has none), the host structure (give a POSCAR for the cell).
"""

import glob
import os
import re

from .common import (apply_cell_file, formula_elements, new_entry, new_extract, new_host,
                     type_from_changes)

PROGRAM = {
    'key': 'pydef',
    'title': 'PyDEF (1.1 and 2.0)',
    'url': 'https://github.com/PyDEF2/PyDEF-2.0',
    'patterns': ('*.txt', '*.csv', '*.dat', '*'),
    'file_kind': 'a PyDEF "Export results" text file of a defect study (or a folder of them)',
    'needs': '',
    'energy_reference': 'absolute',
    'gives': 'host supercell energy and band edges, each defect\'s atoms and type, total energies and corrections '
             'of each charge state, the chemical potentials used',
    'migration': 'No.  PyDEF computes formation energies, transition levels and concentrations; it has no migration.',
    'complexes': ('Yes, as defect studies with several defects: the DEFECTS section lists the parts of the study\'s '
                  'defect, and the converter matches them to the defects of the database.'),
}


SECTIONS = ('HOST CELL', 'HOST CELL B', 'GAP CORRECTION', 'DEFECTS', 'DEFECT CELLS', 'CORRECTIONS PARAMETERS',
            'TRANSITION LEVELS')


def _sections(text):
    """{section title: its non-empty lines}; the 'DEFECT STUDY<sep>name' line of PyDEF 2.0 is kept too."""
    out = {}
    current = None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped in SECTIONS:
            current = stripped
            out.setdefault(current, [])
        elif stripped.startswith('DEFECT STUDY'):
            out['DEFECT STUDY'] = [stripped[len('DEFECT STUDY'):].strip(' \t,;')]
            current = None
        elif current and stripped:
            out[current].append(line.rstrip('\n'))
    return out


def _separator(header):
    match = re.match(r'^Name\s*(\t|,|;)', header)
    return match.group(1) if match else '\t'


def _key_values(lines):
    values = {}
    for line in lines:
        parts = [p.strip() for p in re.split(r'[:\t,;]', line) if p.strip()]
        if len(parts) >= 2:
            values[parts[0].lower()] = parts[1].split()[0] if parts[1] else ''
    return values


def _atoms(text):
    """'Cd (3)&Cu (1)' -> ['Cd', 'Cu']."""
    return [re.sub(r'\s*\(.*?\)', '', a).strip() for a in text.split('&') if a.strip()]


def read_study(path):
    """One exported defect study: host values, parts and charge states."""
    with open(path, encoding='utf-8', errors='replace') as handle:
        sections = _sections(handle.read())
    if 'DEFECT CELLS' not in sections or 'DEFECTS' not in sections:
        raise ValueError(f'{path} is not a PyDEF defect-study export (no DEFECTS / DEFECT CELLS sections)')
    host = _key_values(sections.get('HOST CELL', []))
    energy = float(host['energy'])
    vbm = float(host.get('vbm', host.get('vbm energy')))
    gap = float(host['gap']) if 'gap' in host else None
    rows = sections['DEFECTS']
    separator = _separator(rows[0])
    parts = []
    for line in rows[1:]:
        fields = [f.strip() for f in line.split(separator)]
        name, kind, atoms, chem_pot, n = fields[0], fields[1], _atoms(fields[2]), fields[-2], fields[-1]
        if kind == 'Vacancy':
            part = {'defect_type': 'Vacancy', 'site_element': atoms[0], 'element_changes': {atoms[0]: -1}}
        elif kind == 'Interstitial':
            part = {'defect_type': 'Interstitial', 'site_element': '', 'element_changes': {atoms[0]: 1}}
        else:
            part = {'defect_type': 'Substitution', 'site_element': atoms[0],
                    'element_changes': {atoms[1]: 1, atoms[0]: -1}}
        part['name'] = name
        part['chemical_potential_used'] = float(chem_pot)
        part['n'] = int(float(n))
        parts.append(part)
    cells = sections['DEFECT CELLS']
    separator = _separator(cells[0])
    states = []
    for line in cells[1:]:
        fields = [f.strip() for f in line.split(separator)]
        states.append({'cell': fields[0], 'charge': int(float(fields[1])), 'energy': float(fields[2]),
                       'total_correction': float(fields[-1])})
    return {'host_energy': energy, 'vbm': vbm, 'gap': gap, 'parts': parts, 'states': states,
            'study': (sections.get('DEFECT STUDY') or [''])[0]}


def read(path, formula, structure_file=''):
    """The extract of a PyDEF export (or of every export in a folder).

    formula: the host formula; structure_file: a POSCAR of the host cell the
    site numbers refer to (volume, sites per cell, lattice).
    """
    paths = sorted(glob.glob(os.path.join(path, '*'))) if os.path.isdir(path) else [path]
    studies = []
    for item in paths:
        try:
            studies.append((item, read_study(item)))
        except (ValueError, KeyError, IndexError):
            if not os.path.isdir(path):
                raise
    if not studies:
        raise ValueError(f'no PyDEF defect-study exports in {path}')
    elements = formula_elements(formula)
    entries = []
    vbms, gaps = set(), set()
    for item, study in studies:
        changes = {}
        for part in study['parts']:
            for el, n in part['element_changes'].items():
                changes[el] = changes.get(el, 0) + n
        changes = {el: n for el, n in changes.items() if n}
        kind = type_from_changes(changes) if len(study['parts']) == 1 else 'Complex'
        first = study['parts'][0]
        group = first['name'] if len(study['parts']) == 1 else '+'.join(p['name'] for p in study['parts'])
        vbms.add(round(study['vbm'], 5))
        if study['gap'] is not None:
            gaps.add(round(study['gap'], 5))
        for state in study['states']:
            E = state['energy'] - study['host_energy'] + state['charge'] * study['vbm'] + state['total_correction']
            entries.append(new_entry(
                f"{group} q={state['charge']:+d}", group, state['charge'], E, defect_type=kind,
                element_changes=changes, site_element=first['site_element'] if kind != 'Complex' else '',
                complex_parts=study['parts'] if kind == 'Complex' else [],
                corrections={'PyDEF total': state['total_correction']}, cell=state['cell'],
                chemical_potentials_used={p['name']: p['chemical_potential_used'] for p in study['parts']},
                export_file=os.path.basename(item)))
    gap = sorted(gaps)[0] if gaps else None
    host = new_host(formula, elements, 'absolute', band_gap=gap, site_defaults={})
    notes = [f'PyDEF: {len(studies)} defect studies, {len(entries)} charge states.']
    if len(vbms) > 1:
        notes.append(f'The studies use different host VBMs ({sorted(vbms)} eV); each charge state keeps its own.')
    if structure_file:
        notes.append(apply_cell_file(host, structure_file))
    else:
        notes.append('No structure file: give the cell volume and sites per cell (PyDEF counts sites per host cell).')
    return new_extract('PyDEF', os.path.abspath(path), host, entries,
                       answers={'migration': PROGRAM['migration'], 'complexes': PROGRAM['complexes']}, notes=notes)
