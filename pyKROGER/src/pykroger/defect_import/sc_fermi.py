"""Reading SC-Fermi and py-sc-fermi inputs (Buckeridge, Comput. Phys. Commun. 244, 329 (2019);
Squires et al., J. Open Source Softw. 8, 4962 (2023)).

Files (read without SC-Fermi or py-sc-fermi):
  input-fermi.dat         SC-Fermi input: spin polarisation, number of
                          electrons, band gap, temperature, then for each
                          defect "name  n_charge_states  n_sites" and one line
                          "q  E  g" per charge state (E: formation energy at
                          EF = VBM at the chemical potentials of one growth
                          condition, g: degeneracy); frozen defects may follow.
  *.yaml                  py-sc-fermi input (DefectSystem.as_dict, or the
                          InputSet layout): volume, temperature, band gap,
                          defect_species [{name, nsites, charge_states}], and
                          the DOS (dos, edos) when written there.
  unitcell.dat / POSCAR   (optional, beside input-fermi.dat) the cell, for
                          its volume.
  totdos.dat              (optional) the DOS, for Nc and Nv.

What the files give: names, charges, formation energies with the chemical
potentials folded in, degeneracies (one number per charge state: spin and
orientation together), sites per cell, band gap, cell volume, DOS.
What they do not give: which atoms each defect adds or removes (read from
the names, and asked for where a name cannot be read), the chemical
potentials the energies were computed at, the host sites (made from the
names, with sites per cell from n_sites), migration (SC-Fermi solves for the
Fermi level only), complexes (a name such as V_Cd+Cl_Te is read as a
complex, but the file holds no constituents).
"""

import os

import numpy as np

from .common import KB_EV, dilute_reference, entry_from_name, formula_elements, new_extract, new_host

PROGRAM = {
    'key': 'sc_fermi',
    'title': 'SC-Fermi / py-sc-fermi',
    'url': 'https://github.com/bjmorgan/py-sc-fermi',
    'patterns': ('*.dat', '*.yaml', '*.yml'),
    'file_kind': 'input-fermi.dat (SC-Fermi) or py-sc-fermi .yaml',
    'needs': '',
    'energy_reference': 'file_chempots',
    'gives': ('defect names, charges, formation energies at EF = VBM with the chemical potentials of one condition '
              'folded in, degeneracies, sites per cell, band gap, cell volume (yaml, unitcell.dat or POSCAR), DOS '
              '(yaml or totdos.dat)'),
    'migration': ('No.  SC-Fermi and py-sc-fermi solve for the self-consistent Fermi level and concentrations; '
                  'they hold no migration barriers or paths.'),
    'complexes': ('No.  A defect is a name and its charge states; a complex is just another name.  Names such as '
                  'V_Cd+Cl_Te are split into parts here, and you choose the constituents.'),
}


def _read_input_fermi(path):
    with open(path, encoding='utf-8') as handle:
        lines = [line.split('#')[0].strip() for line in handle]
    lines = [line for line in lines if line]
    spin = int(lines.pop(0))
    nelect = int(float(lines.pop(0)))
    gap = float(lines.pop(0))
    temperature = float(lines.pop(0))
    count = int(lines.pop(0))
    species = []
    for _ in range(count):
        head = lines.pop(0).split()
        name, n_charge, nsites = head[0], int(head[1]), float(head[2])
        states = []
        for _ in range(n_charge):
            q, E, g = lines.pop(0).split()[:3]
            states.append({'charge': int(q), 'energy': float(E), 'degeneracy': float(g)})
        species.append({'name': name, 'nsites': nsites, 'charge_states': states})
    return {'spin_polarised': spin == 2, 'nelect': nelect, 'bandgap': gap, 'temperature': temperature,
            'defect_species': species}


def _read_yaml(path):
    import yaml
    with open(path, encoding='utf-8') as handle:
        data = yaml.safe_load(handle)
    dos = data.get('dos')
    if isinstance(dos, dict):
        data = dict(data)
        data['edos'] = dos.get('edos')
        data['bandgap'] = data.get('bandgap', dos.get('bandgap'))
        data['nelect'] = data.get('nelect', dos.get('nelect'))
        data['dos'] = dos.get('dos')
    species = []
    for item in data['defect_species']:
        states = item['charge_states']
        states = list(states.values()) if isinstance(states, dict) else list(states)
        species.append({'name': item['name'], 'nsites': float(item['nsites']),
                        'charge_states': [{'charge': int(s['charge']), 'energy': s.get('energy'),
                                           'degeneracy': float(s.get('degeneracy', 1))} for s in states]})
    data['defect_species'] = species
    return data


def _volume_beside(folder):
    """Cell volume from unitcell.dat (SC-Fermi: scale, then three lattice vectors) or a POSCAR beside the input."""
    unitcell = os.path.join(folder, 'unitcell.dat')
    if os.path.exists(unitcell):
        with open(unitcell, encoding='utf-8') as handle:
            rows = [line.split() for line in handle if line.strip() and not line.startswith('#')]
        scale = float(rows[0][0])
        lattice = np.array([[float(v) for v in row[:3]] for row in rows[1:4]]) * scale
        return abs(float(np.linalg.det(lattice))), 'unitcell.dat'
    poscar = os.path.join(folder, 'POSCAR')
    if os.path.exists(poscar):
        with open(poscar, encoding='utf-8') as handle:
            rows = [line.split() for line in handle]
        scale = float(rows[1][0])
        lattice = np.array([[float(v) for v in row[:3]] for row in rows[2:5]])
        volume = abs(float(np.linalg.det(lattice)))
        volume = volume * scale ** 3 if scale > 0 else -scale
        return volume, 'POSCAR'
    return None, ''


def _dos_beside(folder):
    path = os.path.join(folder, 'totdos.dat')
    if not os.path.exists(path):
        return None, None
    data = np.loadtxt(path)
    return data[:, 0], np.sum(np.abs(data[:, 1:]), axis=1)


def effective_densities(edos, dos, gap, volume_A3, T=300.0):
    """Nc, Nv (cm^-3) at T: Boltzmann integrals of a DOS per cell with the VBM at 0 and the CBM at the gap."""
    edos = np.asarray(edos, dtype=float)
    dos = np.asarray(dos, dtype=float)
    kT = KB_EV * T
    volume_cm3 = volume_A3 * 1e-24
    conduction = edos >= gap
    valence = edos <= 0
    Nc = np.trapezoid(dos[conduction] * np.exp(-(edos[conduction] - gap) / kT), edos[conduction]) / volume_cm3
    Nv = np.trapezoid(dos[valence] * np.exp(edos[valence] / kT), edos[valence]) / volume_cm3
    return float(Nc), float(Nv)


def read(path, formula='', reference_T=None, reference_fermi_level=None):
    """The extract of an SC-Fermi input-fermi.dat or a py-sc-fermi yaml file.

    formula: the host formula (the files do not name it; default: the
    elements read from the defect names).  The reference concentrations
    for the check are SC-Fermi's dilute ones, N = n_sites g exp(-E/kT) / V,
    at the file's temperature (or reference_T) and mid-gap (or
    reference_fermi_level).
    """
    folder = os.path.dirname(os.path.abspath(path))
    is_yaml = str(path).lower().endswith(('.yaml', '.yml'))
    data = _read_yaml(path) if is_yaml else _read_input_fermi(path)
    volume = data.get('volume')
    volume_source = 'the yaml file' if volume is not None else ''
    if volume is None:
        volume, volume_source = _volume_beside(folder)
    edos, dos = (data.get('edos'), data.get('dos')) if data.get('dos') is not None else _dos_beside(folder)
    gap = float(data['bandgap'])
    elements = formula_elements(formula) if formula else []
    names = [s['name'] for s in data['defect_species']]
    entries = []
    frozen = []
    for item in data['defect_species']:
        for state in item['charge_states']:
            if state['energy'] is None:
                frozen.append(item['name'])
                continue
            entries.append(entry_from_name(f"{item['name']}_{state['charge']}", '', state['charge'],
                                           state['energy'], elements or None, spin_degeneracy=state['degeneracy'],
                                           sites_per_cell=item['nsites'], multiplicity=item['nsites'],
                                           program_name=item['name']))
            entries[-1]['group'] = item['name']
    if not elements:
        for entry in entries:
            for element, n in entry['element_changes'].items():
                if n < 0 and element not in elements:
                    elements.append(element)
    host_formula = formula or ''.join(elements)
    site_defaults = {}
    for entry in entries:
        if entry['defect_type'] in ('Vacancy', 'Substitution') and entry['site_element']:
            site = entry['site_element']
            site_defaults[site] = max(site_defaults.get(site, 0.0), entry['sites_per_cell'])
    nc_nv = None
    if dos is not None and volume:
        Nc, Nv = effective_densities(edos, dos, gap, volume)
        nc_nv = {'Nc_300K_cm3': Nc, 'Nv_300K_cm3': Nv, 'dos_gap_eV': gap}
    host = new_host(host_formula, elements, 'file_chempots', volume, gap, 0.0, site_defaults=site_defaults,
                    dos=nc_nv)
    T = float(reference_T if reference_T is not None else data.get('temperature') or 1000.0)
    EF = 0.5 * gap if reference_fermi_level is None else float(reference_fermi_level)
    reference = None
    if volume:
        reference = dilute_reference(entries, T, EF, ['file'], lambda e, _limit: e['E_abs_mu0_eV'],
                                     lambda e: e['sites_per_cell'] * e['spin_degeneracy'] / (volume * 1e-24))
    notes = [f'{len(names)} defect species, {len(entries)} charge states, temperature {data.get("temperature")} K in '
             'the file.']
    if volume_source:
        notes.append(f'Cell volume {volume:.6g} A^3 from {volume_source}.')
    if frozen:
        notes.append(f'Left out (fixed concentrations, no formation energy): {", ".join(sorted(set(frozen)))}.')
    return new_extract('SC-Fermi' if not is_yaml else 'py-sc-fermi', path, host, entries, reference=reference,
                       answers={'migration': PROGRAM['migration'], 'complexes': PROGRAM['complexes']}, notes=notes)
