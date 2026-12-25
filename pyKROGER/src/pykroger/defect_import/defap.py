"""Reading DefAP input files (Neilson and Murphy, Comput. Mater. Sci. 210, 111434 (2022),
https://github.com/DefAP/defap).

DefAP reads two files, and their values are all a converter needs (read
without DefAP):
  <seed>.input    tag : value lines; this reader uses Host (formula, e.g.
                  Li_2-Ti-O_3), Host_supercell (total energy of the perfect
                  supercell), E_VBM, Bandgap, Tab_correction,
                  Coulombic_correction with Length and Dielectric_constant
                  (1: point-charge correction 14.39942 q^2 2.8373 / (2 L eps))
                  or Screened_Madelung (2: 14.39942 q^2 v_M / 2),
                  fu_unit_cell and Volume_unit_cell, Dopant_table (dopant
                  elements and their reference energies), Constituents and
                  Temperature.
  <seed>.defects  one row per charge state: name, group, multiplicity (sites
                  per formula unit), site (competition group), charge, total
                  energy of the defect supercell, tabulated correction, then
                  the number of atoms of each element removed (added:
                  negative), host elements first, then dopants in the order
                  of Dopant_table.
DefAP's formation energy (defect_energies in defap_3.0.py) is
  E - Host_supercell + q (E_VBM + EF) + sum_i n_i mu_i + corrections
with mu_i the absolute (DFT) chemical potentials, so the converter asks for
the elemental reference energies (eV/atom, same DFT set-up) and gives KROGER
E - Host_supercell + q E_VBM + corrections - sum_i n_i E_ref,i.  DefAP's
concentrations are multiplicity exp(-Ef/kT) per formula unit.
What DefAP does not give: migration (it computes equilibrium defect
concentrations only), complex constituents (a row adding or removing more
than one atom is a cluster; the converter proposes constituents from the
atoms), and the host structure (sites are made per element, with the
formula's numbers of atoms per formula unit).
"""

import os
import re

from .common import (dilute_reference, formula_counts, formula_elements, group_name, new_entry, new_extract,
                     new_host, type_from_changes)

PROGRAM = {
    'key': 'defap',
    'title': 'DefAP',
    'url': 'https://github.com/DefAP/defap',
    'patterns': ('*.input', '*.defects'),
    'file_kind': 'DefAP <seed>.input (with <seed>.defects beside it)',
    'needs': '',
    'energy_reference': 'absolute',
    'gives': ('total energies of each defect supercell and of the host supercell, E_VBM, band gap, tabulated and '
              'point-charge corrections, atoms added and removed, multiplicities per formula unit, formula units '
              'and volume of the unit cell (when given), dopant reference energies'),
    'migration': 'No.  DefAP computes equilibrium defect concentrations (Brouwer diagrams); it has no migration.',
    'complexes': ('No.  Each row has the atoms it adds and removes, and a "group" used to sum and colour plots, '
                  'but no constituents.  The converter proposes the pairs of defects whose atoms add up to a '
                  'cluster, and you choose.'),
}

COULOMB = 14.39942   # e^2 / (4 pi eps0) in eV A
MADELUNG_CUBIC = 2.8373


def _read_input(path):
    """Tags of a DefAP .input file: {lower-case tag: [fields after the separator]} plus the table rows."""
    with open(path, encoding='utf-8') as handle:
        lines = [line.rstrip('\n') for line in handle]
    tags = {}
    tables = {}
    for k, line in enumerate(lines):
        text = line.split('#')[0].strip()
        if not text:
            continue
        match = re.match(r'^([A-Za-z_]+)\s*[:=]?\s*(.*)$', text)
        if not match:
            continue
        tag, rest = match.group(1).lower(), match.group(2)
        tags.setdefault(tag, rest.split())
        if tag in ('constituents', 'dopant_table'):
            count = int(float(rest.split()[0])) if rest.split() else None
            rows = []
            for row in lines[k + 1:]:
                fields = row.split('#')[0].split()
                if not fields or (count is None and re.match(r'^[A-Za-z_]+\s*[:=]', row.strip())):
                    break
                rows.append(fields)
                if count is not None and len(rows) == count:
                    break
            tables[tag] = rows
    return tags, tables


def _number(tags, tag, default=None):
    fields = tags.get(tag)
    if not fields:
        return default
    return float(fields[0])


def read(path, reference_T=None, reference_fermi_level=None):
    """The extract of a DefAP calculation: <seed>.input (or <seed>.defects; the other file beside it)."""
    seed = os.path.splitext(os.path.abspath(path))[0]
    input_path, defects_path = seed + '.input', seed + '.defects'
    for needed in (input_path, defects_path):
        if not os.path.exists(needed):
            raise ValueError(f'DefAP needs both {os.path.basename(input_path)} and {os.path.basename(defects_path)}; '
                             f'{needed} was not found')
    tags, tables = _read_input(input_path)
    host_formula = tags['host'][0]
    host_elements = formula_elements(host_formula)
    dopants = []
    hints = {}
    for row in tables.get('dopant_table', []):
        dopants.append(row[0])
        if formula_elements(row[1]) == [row[0]] and len(formula_counts(row[1])) == 1:
            per_atom = float(row[2]) / formula_counts(row[1])[row[0]]
            hints[row[0]] = (per_atom, f'reference energy of {row[1]} in Dopant_table (per atom)')
    method = (tags.get('chem_pot_method') or [''])[0].lower()
    for row in tables.get('constituents', []):
        if len(row) == 2 and formula_elements(row[0]) == [row[0]] and row[0] not in hints:
            hints[row[0]] = (float(row[1]), f'chemical potential of {row[0]} in Constituents (method {method}); the '
                                            'elemental reference only if it is the element in its standard phase')
    elements = host_elements + [d for d in dopants if d not in host_elements]
    host_supercell = _number(tags, 'host_supercell')
    if host_supercell is None:
        raise ValueError(f'{input_path} has no Host_supercell energy')
    E_VBM = _number(tags, 'e_vbm', 0.0)
    gap = _number(tags, 'bandgap')
    tab = int(_number(tags, 'tab_correction', 0))
    coulomb = int(_number(tags, 'coulombic_correction', 0))
    length = _number(tags, 'length')
    dielectric = _number(tags, 'dielectric_constant')
    madelung = _number(tags, 'screened_madelung')
    if coulomb == 1 and (length is None or dielectric is None):
        raise ValueError('Coulombic_correction 1 needs Length and Dielectric_constant in the .input file')
    if coulomb == 2 and madelung is None:
        raise ValueError('Coulombic_correction 2 needs Screened_Madelung in the .input file (DefAP\'s madelung task '
                         'computes it; copy its value into the .input file)')
    fu_cell = _number(tags, 'fu_unit_cell')
    volume_cell = _number(tags, 'volume_unit_cell')
    volume_fu = volume_cell / fu_cell if fu_cell and volume_cell else None
    counts = formula_counts(host_formula)
    entries = []
    with open(defects_path, encoding='utf-8') as handle:
        for line in handle:
            fields = line.split('#')[0].split()
            if not fields:
                continue
            if len(fields) < 7 + len(elements):
                raise ValueError(f'{defects_path}: the row "{line.strip()}" needs 7 + {len(elements)} columns '
                                 f'(elements {", ".join(elements)})')
            name, label, multiplicity, site_group, q, energy, correction = fields[:7]
            q = int(float(q))
            removed = [int(float(v)) for v in fields[7:7 + len(elements)]]
            changes = {el: -n for el, n in zip(elements, removed) if n}
            kind = type_from_changes(changes)
            site = ''
            if kind in ('Vacancy', 'Substitution'):
                site = [el for el, n in changes.items() if n < 0][0]
            corrections = {}
            if tab == 1:
                corrections['tabulated'] = float(correction)
            if coulomb == 1:
                corrections['point charge (Makov-Payne)'] = \
                    COULOMB * q ** 2 * MADELUNG_CUBIC / (2 * length * dielectric)
            elif coulomb == 2:
                corrections['screened Madelung'] = COULOMB * q ** 2 * madelung / 2
            E = float(energy) - host_supercell + q * E_VBM + sum(corrections.values())
            entries.append(new_entry(f'{name} q={q:+d}', name, q, E, defect_type=kind, element_changes=changes,
                                     site_element=site, multiplicity=float(multiplicity),
                                     sites_per_cell=float(multiplicity), corrections=corrections,
                                     plot_label=label, site_competition_group=int(float(site_group))))
    for entry in entries:
        if entry['defect_type'] == 'Complex':
            entry['complex_parts'] = []
    host = new_host(host_formula.replace('-', '').replace('_', ''), elements[:len(host_elements)], 'absolute',
                    volume_fu, gap, 0.0, dielectric=dielectric, site_defaults=counts)
    host['el_ref_hints'] = {el: {'value': v, 'text': t} for el, (v, t) in hints.items()}
    T = float(reference_T if reference_T is not None else _number(tags, 'temperature', 1000.0))
    EF = 0.5 * gap if reference_fermi_level is None and gap else float(reference_fermi_level or 0.0)
    reference = None
    if volume_fu:
        reference = dilute_reference(entries, T, EF, ['absolute_zero'], lambda e, _limit: e['E_abs_mu0_eV'],
                                     lambda e: e['multiplicity'] / (volume_fu * 1e-24))
    notes = [f'DefAP host {host_formula}, {len(entries)} charge states; energies at EF = VBM with corrections '
             f'(tabulated {"on" if tab else "off"}, Coulombic correction {coulomb}).',
             'Cell = one formula unit: sites per cell are the formula\'s atoms, multiplicities are DefAP\'s.']
    if volume_fu:
        notes.append(f'Volume per formula unit {volume_fu:.6g} A^3 (Volume_unit_cell / fu_unit_cell).')
    else:
        notes.append('Give the volume per formula unit (A^3): the .input file has no Volume_unit_cell and '
                     'fu_unit_cell.')
    for entry in entries:
        if entry['defect_type'] in ('Vacancy', 'Substitution', 'Interstitial'):
            entry['group'] = entry['group'] or group_name(entry['defect_type'], entry['element_changes'],
                                                          entry['site_element'])
    return new_extract('DefAP', input_path, host, entries, reference=reference,
                       answers={'migration': PROGRAM['migration'], 'complexes': PROGRAM['complexes']}, notes=notes)
