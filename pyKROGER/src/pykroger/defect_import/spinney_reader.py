"""Reading Spinney formation energies (Arrigoni and Madsen, Comput. Mater. Sci. 189, 110251 (2021),
https://gitlab.com/Marrigoni/spinney).

File: the text file of DefectiveSystem.write_formation_energies (read
without Spinney):
    #System   Charge   Form Ene Corr. (eV)
    V_Ga      -3       5.1234567890
one row per charge state: the name Spinney took from the defect's folder,
the charge, and the formation energy at EF = VBM with the chemical
potentials given to Spinney folded in (Spinney's chemical potentials are
absolute, per atom; the converter asks for them relative to the elemental
references, mu_i - E_ref,i).  A structure file of the host cell (POSCAR or,
with pymatgen, CIF) gives the cell volume and sites per cell.
What the file does not give: which atoms each defect adds or removes (read
from the names, asked for where a name cannot be read), site
concentrations and degeneracies (in Spinney they are arguments of the
concentration step, not stored; the converter uses one site per host atom
and degeneracy 1 unless you change them), migration (Spinney has none),
complex constituents (names only).
"""

import os

from .common import apply_cell_file, entry_from_name, formula_elements, new_extract, new_host

PROGRAM = {
    'key': 'spinney',
    'title': 'Spinney',
    'url': 'https://gitlab.com/Marrigoni/spinney',
    'patterns': ('*.txt', '*.dat', '*'),
    'file_kind': 'formation energies written by DefectiveSystem.write_formation_energies',
    'needs': '',
    'energy_reference': 'file_chempots',
    'gives': 'defect names (from the folder names), charges, formation energies at EF = VBM at the chemical '
             'potentials given to Spinney (corrected when a correction scheme was used)',
    'migration': 'No.  Spinney computes formation energies, corrections, transition levels and equilibrium '
                 'concentrations; it has no migration.',
    'complexes': 'No.  A defect is a folder name; a complex has a name only, and you choose the constituents.',
}


def read(path, formula, structure_file=''):
    """The extract of a Spinney formation-energy file.

    formula: the host formula (the file does not give it); structure_file:
    a POSCAR (or a file pymatgen reads) of the host cell, for the volume,
    sites per cell and lattice; without it they are asked for.
    """
    elements = formula_elements(formula)
    entries = []
    header = ''
    with open(path, encoding='utf-8') as handle:
        for line in handle:
            if line.startswith('#'):
                header = line[1:].strip()
                continue
            fields = line.split()
            if len(fields) < 3:
                continue
            name, charge, energy = fields[0], int(float(fields[1])), float(fields[2])
            entry = entry_from_name(name, name, charge, energy, elements)
            entry['doped_name'] = f'{name} q={charge:+d}'
            entries.append(entry)
    if not entries:
        raise ValueError(f'{path} has no "name charge energy" rows (Spinney write_formation_energies)')
    host = new_host(formula, elements, 'file_chempots', site_defaults={})
    notes = [f'Spinney: {len(entries)} charge states ({header or "no header"}).',
             'Spinney\'s chemical potentials are absolute: give mu_i - E_ref,i for the conditions of the file.']
    if structure_file:
        notes.append(apply_cell_file(host, structure_file))
    else:
        notes.append('No structure file: give the cell volume and the sites per cell.')
    return new_extract('Spinney', os.path.abspath(path), host, entries,
                       answers={'migration': PROGRAM['migration'], 'complexes': PROGRAM['complexes']}, notes=notes)
