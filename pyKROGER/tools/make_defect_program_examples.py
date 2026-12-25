"""Makes the example files of tests/reference/defect_programs with each program's own code.

    python tools/make_defect_program_examples.py OUT_FOLDER [PMG_ANALYSIS_DEFECTS_TESTS] [DEFAP_REPOSITORY]

Needs pymatgen-analysis-defects, pydefect, py-sc-fermi and Spinney installed
(pip install pymatgen-analysis-defects pydefect py-sc-fermi spinney) and,
for the real-data examples, a copy of the pymatgen-analysis-defects
repository's tests/test_files (Mg_Ga in GaN, VASP outputs) and of the DefAP
repository (its EXAMPLES).  Every file is written by the program's own
writer where it has one (pydefect to_json_file / to_yaml_file, py-sc-fermi
DefectSystem.as_dict, Spinney DefectiveSystem.write_formation_energies, monty
dumpfn of pymatgen-analysis-defects objects); PyDEF, PyCDT and AiiDA-defects
files are written in the layout of their export code (PyDEF
DefectStudy.export, pymatgen 2022.0 DefectEntry.as_dict, the AiiDA-defects
output Dicts).  The formation energies of the made-up MgO and CdTe systems
are illustrative, not computed.  Each folder also gets program_concentrations.json:
the program's own dilute concentrations (its code where it has a function
for them), which the tests compare with the converted KROGER databases.
"""

import json
import math
import os
import shutil
import sys

import numpy as np

KB = 8.617333262e-5
T_CHECK = 1000.0


def _dump(path, data):
    with open(path, 'w', encoding='utf-8') as handle:
        json.dump(data, handle, indent=1)
        handle.write('\n')


def pydefect_example(folder):
    """MgO with pydefect's own classes: summary, supercell info, degeneracies, unit cell, complex input."""
    from pydefect.analyzer.defect_energy import DefectEnergies, DefectEnergy, DefectEnergySummary
    from pydefect.analyzer.concentration.degeneracy import Degeneracies, Degeneracy
    from pydefect.analyzer.unitcell import Unitcell
    from pydefect.input_maker.supercell_info import Interstitial, SupercellInfo
    from pymatgen.core import Lattice, Structure
    from vise.util.structure_symmetrizer import Site
    os.makedirs(folder, exist_ok=True)
    unit = Structure(Lattice.cubic(4.21), ['Mg'] * 4 + ['O'] * 4,
                     [[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5],
                      [0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5], [0.5, 0.5, 0.5]])
    primitive = unit.get_primitive_structure()
    supercell = primitive * [[-1, 1, 1], [1, -1, 1], [1, 1, -1]]
    mg = [i for i, s in enumerate(supercell) if s.specie.symbol == 'Mg']
    o = [i for i, s in enumerate(supercell) if s.specie.symbol == 'O']
    info = SupercellInfo(supercell, 'Fm-3m', [[-1, 1, 1], [1, -1, 1], [1, 1, -1]],
                         {'Mg1': Site('Mg', 'a', 'm-3m', mg), 'O1': Site('O', 'b', 'm-3m', o)},
                         [Interstitial([0.25, 0.25, 0.25], '-43m', 'tetrahedral')], unitcell_structure=primitive)
    info.to_json_file(os.path.join(folder, 'supercell_info.json'))
    unitcell = Unitcell(system='MgO', vbm=3.0, cbm=10.6, ele_dielectric_const=np.eye(3).tolist(),
                        ion_dielectric_const=(np.eye(3) * 6.8).tolist(), electron_mass=(np.eye(3) * 0.35).tolist(),
                        hole_mass=(np.eye(3) * 1.6).tolist())
    unitcell.to_yaml_file(os.path.join(folder, 'unitcell.yaml'))
    energies = {
        'Va_Mg1': DefectEnergies({'Mg': -1}, [0, -1, -2], [DefectEnergy(8.1, {'pc': 0.0}), DefectEnergy(8.9, {'pc': 0.4}),
                                                            DefectEnergy(9.6, {'pc': 1.5})]),
        'Va_O1': DefectEnergies({'O': -1}, [2, 1, 0], [DefectEnergy(1.9, {'pc': 1.5}), DefectEnergy(4.5, {'pc': 0.4}),
                                                         DefectEnergy(7.0, {'pc': 0.0})]),
        'Al_Mg1': DefectEnergies({'Al': 1, 'Mg': -1}, [1, 0], [DefectEnergy(-1.2, {'pc': 0.4}),
                                                                DefectEnergy(4.8, {'pc': 0.0}, True)]),
        'Mg_i1': DefectEnergies({'Mg': 1}, [2, 0], [DefectEnergy(2.6, {'pc': 1.5}), DefectEnergy(12.0, {'pc': 0.0})]),
        'Va_Mg1_Va_O1': DefectEnergies({'Mg': -1, 'O': -1}, [0], [DefectEnergy(12.4, {'pc': 0.0})]),
    }
    summary = DefectEnergySummary(title='MgO', defect_energies=energies,
                                  rel_chem_pots={'A': {'Mg': 0.0, 'O': -6.0, 'Al': -3.0},
                                                 'B': {'Mg': -6.0, 'O': 0.0, 'Al': -8.0}},
                                  cbm=7.6, supercell_vbm=0.0, supercell_cbm=7.7)
    summary.to_json_file(os.path.join(folder, 'defect_energy_summary.json'))
    deg = {}
    for name, item in energies.items():
        for q in item.charges:
            site = {'Va_Mg1': 4, 'Va_O1': 4, 'Al_Mg1': 4, 'Mg_i1': 8, 'Va_Mg1_Va_O1': 24}[name] // 4
            spin = 2 if (name, q) in (('Va_O1', 1), ('Va_Mg1', -1)) else 1
            deg.setdefault(name, {})[q] = Degeneracy(site, spin, 'm-3m', 'm-3m')
    degeneracies = Degeneracies(deg)
    degeneracies.to_yaml_file(os.path.join(folder, 'degeneracies.yaml'))
    with open(os.path.join(folder, 'defect_in.yaml'), 'w', encoding='utf-8') as handle:
        handle.write(f'Va_Mg1_Va_O1:\n  replaced_sites:\n    {mg[0]}: null\n    {o[0]}: null\n  charges: [0]\n')
    # pydefect's concentration: Degeneracy.degeneracy x exp(-E/kT) / V (MakeConcentrations._make_defect_concentration)
    from pydefect.analyzer.concentration.distribution_function import boltzmann_dist
    V = primitive.volume * 1e-24
    EF = 0.5 * 7.6
    out = {'T_K': T_CHECK, 'fermi_level_eV': EF, 'limits': {}}
    for label, chempots in summary.rel_chem_pots.items():
        values = {}
        for name, item in energies.items():
            for q, energy in zip(item.charges, item.defect_energies):
                E = energy.energy(True) - sum(n * chempots[el] for el, n in item.atom_io.items()) + q * EF
                values[f'{name}_{q}'] = float(boltzmann_dist(E, T_CHECK) * degeneracies[name][q].degeneracy / V)
        out['limits'][label] = values
    _dump(os.path.join(folder, 'program_concentrations.json'), out)


def sc_fermi_example(folder):
    """CdTe with py-sc-fermi's own classes: a DefectSystem written as yaml (as_dict) and as input-fermi.dat."""
    import yaml
    from py_sc_fermi.defect_charge_state import DefectChargeState
    from py_sc_fermi.defect_species import DefectSpecies
    from py_sc_fermi.defect_system import DefectSystem
    from py_sc_fermi.dos import DOS
    os.makedirs(folder, exist_ok=True)
    species = [
        DefectSpecies('V_Cd', 1, {0: DefectChargeState(charge=0, energy=2.6, degeneracy=1), -1: DefectChargeState(charge=-1, energy=2.9, degeneracy=2),
                                  -2: DefectChargeState(charge=-2, energy=3.2, degeneracy=1)}),
        DefectSpecies('Te_Cd', 1, {0: DefectChargeState(charge=0, energy=3.1, degeneracy=1), 2: DefectChargeState(charge=2, energy=2.0, degeneracy=1)}),
        DefectSpecies('Cd_i', 2, {0: DefectChargeState(charge=0, energy=2.4, degeneracy=1), 2: DefectChargeState(charge=2, energy=0.9, degeneracy=1)}),
        DefectSpecies('Cl_Te', 1, {1: DefectChargeState(charge=1, energy=0.8, degeneracy=1), 0: DefectChargeState(charge=0, energy=2.0, degeneracy=2)}),
        DefectSpecies('V_Cd+Cl_Te', 4, {-1: DefectChargeState(charge=-1, energy=2.3, degeneracy=1), 0: DefectChargeState(charge=0, energy=2.6, degeneracy=2)}),
    ]
    edos = np.linspace(-6, 7.5, 271)
    dos = np.where(edos <= 0, 2.0 * np.sqrt(np.abs(np.minimum(edos, 0))) + 0.0, 0.0) + \
        np.where(edos >= 1.5, 0.4 * np.sqrt(np.abs(np.maximum(edos - 1.5, 0))), 0.0)
    system = DefectSystem(species, DOS(dos=dos, edos=edos, bandgap=1.5, nelect=18), volume=68.02, temperature=900)
    with open(os.path.join(folder, 'CdTe_py_sc_fermi.yaml'), 'w', encoding='utf-8') as handle:
        yaml.safe_dump(json.loads(json.dumps(system.as_dict(), default=float)), handle)
    lines = ['# SC-Fermi input written from the same py-sc-fermi DefectSystem', '1', '18', '1.5', '900',
             str(len(species))]
    for item in species:
        lines.append(f'{item.name} {len(item.charge_states)} {item.nsites}')
        for q, state in item.charge_states.items():
            lines.append(f'{q} {state.energy} {state.degeneracy}')
    with open(os.path.join(folder, 'input-fermi.dat'), 'w', encoding='utf-8') as handle:
        handle.write('\n'.join(lines) + '\n')
    with open(os.path.join(folder, 'unitcell.dat'), 'w', encoding='utf-8') as handle:
        a = (68.02 * 4) ** (1 / 3) / 2
        handle.write(f'1.0\n0.0 {a:.8f} {a:.8f}\n{a:.8f} 0.0 {a:.8f}\n{a:.8f} {a:.8f} 0.0\n')
    # py-sc-fermi's own concentrations (per cell) -> cm^-3
    EF = 0.75
    values = {}
    for item in species:
        for q, cs in item.charge_state_concentrations(EF, T_CHECK).items():
            values[f'{item.name}_{q}'] = float(cs) / (68.02 * 1e-24)
    _dump(os.path.join(folder, 'program_concentrations.json'),
          {'T_K': T_CHECK, 'fermi_level_eV': EF, 'limits': {'file': values}})


def spinney_example(folder):
    """GaN energies written by Spinney's own write_formation_energies (on a DataFrame like its own)."""
    import pandas as pd
    from spinney.structures.defectivesystem import DefectiveSystem
    os.makedirs(folder, exist_ok=True)
    rows = [('V_Ga', -3, 5.9), ('V_Ga', -2, 5.1), ('V_Ga', 0, 4.4), ('V_N', 3, 0.3), ('V_N', 1, 1.6),
            ('Mg_Ga', 0, 1.4), ('Mg_Ga', -1, 1.6), ('N_i', 1, 4.2), ('N_i', -1, 6.0), ('X_complex', 0, 3.3)]
    index = pd.MultiIndex.from_arrays([[r[0] for r in rows], [r[1] for r in rows]], names=['Defect', 'Charge'])
    data = pd.DataFrame(np.c_[[r[2] - 0.1 for r in rows], [r[2] for r in rows]],
                        columns=['Form Ene (eV)', 'Form Ene Corr. (eV)'], index=index)

    class Holder:
        pass
    holder = Holder()
    holder.data = data
    DefectiveSystem.write_formation_energies(holder, os.path.join(folder, 'GaN_formation_energies.txt'))
    with open(os.path.join(folder, 'POSCAR'), 'w', encoding='utf-8') as handle:
        handle.write('GaN wurtzite\n1.0\n3.189 0.0 0.0\n-1.5945 2.76176 0.0\n0.0 0.0 5.185\nGa N\n2 2\nDirect\n'
                     '0.3333333 0.6666667 0.0\n0.6666667 0.3333333 0.5\n0.3333333 0.6666667 0.377\n'
                     '0.6666667 0.3333333 0.877\n')


def pydef_example(folder):
    """A CdTe V_Cd study and a V_Cd-Cl_Te complex study in the layout of PyDEF 2.0's DefectStudy.export."""
    os.makedirs(folder, exist_ok=True)
    sep = '\t'

    def write(path, title, defects, cells):
        lines = ['', '', '', f'DEFECT STUDY{sep}{title}', '', 'HOST CELL', f'Name {sep} CdTe_host ',
                 f'Method {sep} PBE ', f'Energy {sep} -335.12345 {sep}eV ', f'VBM energy {sep} 2.50000 {sep}eV ',
                 f'CBM energy {sep} 4.00000 {sep}eV ', f'Gap {sep} 1.50000 {sep}eV ',
                 f'VBM correction{sep}0.00000{sep}eV ', f'CBM correction{sep}0.00000{sep}eV ', '', 'DEFECTS',
                 sep.join(['Name', 'Type', 'atom(s)', 'coordinates', 'chemical potential(s) (eV)',
                           'number of affected atoms'])]
        for d in defects:
            lines.append(sep.join(d))
        lines += ['', 'DEFECT CELLS', sep.join(['Name', 'Charge', 'Energy (eV)', 'VBM correction',
                                                'PHS correction (holes)', 'PHS correction (electrons)',
                                                'Potential alignment', 'Moss-Burstein correction (holes)',
                                                'Moss-Burstein correction (electrons)', 'Makov-Payne correction',
                                                'Total'])]
        for name, q, E, total in cells:
            lines.append(sep.join([name, str(q), f' {E:.5f}', ' 0.00000', ' 0.00000', ' 0.00000', f' {total:.5f}',
                                   ' 0.00000', ' 0.00000', ' 0.00000', f' {total:.5f}']))
        lines += ['', 'CORRECTIONS PARAMETERS', 'Name' + sep + 'Nb of electrons' + sep + 'Spheres radius (A)', '',
                  'TRANSITION LEVELS', '']
        with open(path, 'w', encoding='utf-8') as handle:
            handle.write('\n'.join(lines) + '\n')
    write(os.path.join(folder, 'CdTe_V_Cd.txt'), 'V_Cd',
          [['Vac_Cd(1)', 'Vacancy', 'Cd (1)', '[0.0, 0.0, 0.0]', '-1.00000', '1']],
          [('V_Cd_q0', 0, -331.20000, 0.0), ('V_Cd_q-1', -1, -328.10000, 0.12), ('V_Cd_q-2', -2, -325.30000, 0.45)])
    write(os.path.join(folder, 'CdTe_V_Cd_Cl_Te.txt'), 'V_Cd-Cl_Te',
          [['Vac_Cd(1)', 'Vacancy', 'Cd (1)', '[0.0, 0.0, 0.0]', '-1.00000', '1'],
           ['Subs(Te(1)_by_Cl(1))', 'Substitutional', 'Te (1)&Cl (1)', '[0.25, 0.25, 0.25]', '-1.50000', '1']],
          [('VCd_ClTe_q0', 0, -330.40000, 0.0), ('VCd_ClTe_q-1', -1, -327.80000, 0.12)])
    write(os.path.join(folder, 'CdTe_Cl_Te.txt'), 'Cl_Te',
          [['Subs(Te(1)_by_Cl(1))', 'Substitutional', 'Te (1)&Cl (1)', '[0.25, 0.25, 0.25]', '-1.50000', '1']],
          [('Cl_Te_q1', 1, -337.90000, 0.12), ('Cl_Te_q0', 0, -335.60000, 0.0)])


def pymatgen_legacy_example(folder, gan_file):
    """GaN DefectEntry dicts in the layout of pymatgen 2022.0 DefectEntry.as_dict (PyCDT 2), a PyCDT compile_all dict."""
    from pymatgen.core import Structure
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
    from pykroger.defect_import.pymatgen_legacy import legacy_entry_dict
    os.makedirs(folder, exist_ok=True)
    gan = Structure.from_file(gan_file)
    ga = [s for s in gan if s.specie.symbol == 'Ga'][0]
    n = [s for s in gan if s.specie.symbol == 'N'][0]
    vbm = 5.12
    entries = [legacy_entry_dict(gan, 'Vacancy', n, q, 2, E, {'charge_correction': c}, vbm)
               for q, E, c in ((3, -6.1, 0.9), (1, 5.3, 0.1), (0, 10.8, 0.0))]
    entries += [legacy_entry_dict(gan, 'Substitution', ga, q, 2, E, {'charge_correction': c}, vbm, 'Mg')
                for q, E, c in ((0, 2.6, 0.0), (-1, 8.2, 0.1))]
    _dump(os.path.join(folder, 'GaN_pycdt_defect_data.json'),
          {'defects': entries, 'bulk_entry': None, 'epsilon': [[9.5, 0, 0], [0, 9.5, 0], [0, 0, 10.4]],
           'mu_range': {'Ga-GaN': {'Ga': -3.03, 'N': -9.86}, 'GaN-N2': {'Ga': -4.32, 'N': -8.57}},
           'vbm': vbm, 'gap': 1.73})


def aiida_example(folder):
    """Li3ClO-like Dicts in the layout of AiiDA-defects' DefectChemistry outputs (formation_energy/utils.py)."""
    os.makedirs(folder, exist_ok=True)
    info = {'V_Li': {'N_site': 3, 'species': {'Li': -1}, 'defect_position': [0.25, 0.0, 0.0], 'charges': [-1.0, 0.0]},
            'V_O': {'N_site': 1, 'species': {'O': -1}, 'defect_position': [0.0, 0.0, 0.0], 'charges': [2.0]},
            'Mg-Li': {'N_site': 3, 'species': {'Mg': 1, 'Li': -1}, 'defect_position': [0.25, 0.0, 0.0],
                      'charges': [1.0]}}
    EF = 2.1
    mu = {'Li': [-2.9], 'O': [-7.5], 'Cl': [-3.0], 'Mg': [-2.4]}
    energies = {'V_Li': {'-1.0': 1.1, '0.0': 3.0}, 'V_O': {'2.0': 1.5}, 'Mg-Li': {'1.0': 0.7}}
    data = {'defect_info': info,
            'defect_formation_energy': {'intrinsic': {'uncorrected': energies, 'electrostatic': energies,
                                                      'electrostatic and alignment': energies}},
            'fermi_level': {'intrinsic': EF}, 'chemical_potential': {'intrinsic': mu},
            'ref_energy': {'Li': -1.9, 'O': -4.9, 'Cl': -1.8, 'Mg': -1.5}, 'unitcell_volume': 60.5, 'band_gap': 4.9}
    _dump(os.path.join(folder, 'aiida_defects_export.json'), data)


def pymatgen_defects_example(folder, test_files):
    """Mg_Ga in GaN from the VASP files of pymatgen-analysis-defects' tests, as a MultiFormationEnergyDiagram.

    A DefectComplex Mg_Ga+v_N is added on the same supercell energies (made up, to have a complex in the file).
    """
    from pathlib import Path
    from monty.serialization import dumpfn, loadfn
    from pymatgen.analysis.defects.core import DefectComplex, PeriodicSite, Substitution, Vacancy
    from pymatgen.analysis.defects.thermo import DefectEntry, FormationEnergyDiagram, MultiFormationEnergyDiagram
    from pymatgen.analysis.phase_diagram import PhaseDiagram
    from pymatgen.core import Structure
    from pymatgen.core.periodic_table import Specie
    from pymatgen.io.vasp.outputs import Locpot, Vasprun
    os.makedirs(folder, exist_ok=True)
    test_dir = Path(test_files)
    gan = Structure.from_file(test_dir / 'GaN.vasp')
    mg = Substitution(gan, PeriodicSite(Specie('Mg'), gan[0].frac_coords, gan.lattice))
    root = test_dir / 'Mg_Ga'
    bulk_vr = Vasprun(root / 'bulk_sc' / 'vasprun.xml.gz')
    bulk_locpot = Locpot.from_file(root / 'bulk_sc' / 'LOCPOT.gz')
    vbm = bulk_vr.get_band_structure().get_vbm()['energy']
    bulk_entry = bulk_vr.get_computed_entry(inc_structure=False)
    entries = []
    for q in (-2, -1, 0, 1):
        ce = Vasprun(root / f'q={q}' / 'vasprun.xml.gz').get_computed_entry(inc_structure=True)
        fc = [x.frac_coords for x in ce.structure if x.specie.symbol == 'Mg'][0]
        de = DefectEntry(defect=mg, charge_state=q, sc_entry=ce, sc_defect_frac_coords=tuple(fc))
        de.get_freysoldt_correction(defect_locpot=Locpot.from_file(root / f'q={q}' / 'LOCPOT.gz'),
                                    bulk_locpot=bulk_locpot, dielectric=14)
        entries.append(de)
    stable = loadfn(test_dir / 'stable_entries_Mg_Ga_N.json')
    atomic = [e for e in stable if len(e.composition.elements) == 1]
    kwargs = dict(atomic_entries=atomic, vbm=vbm, inc_inf_values=False, phase_diagram=PhaseDiagram(stable),
                  bulk_entry=bulk_entry, band_gap=2.0)
    fed = FormationEnergyDiagram.with_atomic_entries(defect_entries=entries, **kwargs)
    complex_defect = DefectComplex([mg, Vacancy(gan, [s for s in gan if s.specie.symbol == 'N'][0])])
    complex_entries = [DefectEntry(defect=complex_defect, charge_state=q, sc_entry=entries[2 + q].sc_entry,
                                   corrections={'made_up_for_test': -4.0},
                                   sc_defect_frac_coords=entries[2 + q].sc_defect_frac_coords) for q in (0, 1)]
    fed2 = FormationEnergyDiagram.with_atomic_entries(defect_entries=complex_entries, **kwargs)
    path = os.path.join(folder, 'GaN_Mg_formation_energy_diagrams.json.gz')
    dumpfn(MultiFormationEnergyDiagram(formation_energy_diagrams=[fed, fed2]), path)
    # pymatgen's own total concentration of Mg_Ga (lowest charge state, Fermi-Dirac) at each limit, mid-gap
    out = {'T_K': T_CHECK, 'fermi_level_eV': 1.0, 'limits': {}}
    for k, limit in enumerate(fed.chempot_limits):
        out['limits'][f'limit {k + 1}'] = {'Mg_Ga': float(fed.get_concentration(1.0, limit, T_CHECK)) /
                                           (gan.volume * 1e-24)}
    _dump(os.path.join(folder, 'program_concentrations.json'), out)


def defap_example(folder, repository):
    """DefAP's own examples (MIT licence, https://github.com/DefAP/defap): PuO2 and Si."""
    os.makedirs(folder, exist_ok=True)
    for seed in ('PuO2', 'Si'):
        for suffix in ('.input', '.defects'):
            shutil.copy(os.path.join(repository, 'EXAMPLES', seed, seed + suffix), folder)


def main(argv):
    out = argv[0]
    pydefect_example(os.path.join(out, 'pydefect'))
    sc_fermi_example(os.path.join(out, 'sc_fermi'))
    spinney_example(os.path.join(out, 'spinney'))
    pydef_example(os.path.join(out, 'pydef'))
    aiida_example(os.path.join(out, 'aiida_defects'))
    if len(argv) > 1:
        pymatgen_defects_example(os.path.join(out, 'pymatgen_defects'), argv[1])
        pymatgen_legacy_example(os.path.join(out, 'pymatgen_legacy'), os.path.join(argv[1], 'GaN.vasp'))
    if len(argv) > 2:
        defap_example(os.path.join(out, 'defap'), argv[2])
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
