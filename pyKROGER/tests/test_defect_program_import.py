"""Converters from point-defect programs other than doped (pykroger.defect_import, pykroger.gui.defect_import_window).

The files in tests/reference/defect_programs were written with each program's own code
(tools/make_defect_program_examples.py): pydefect's to_json_file / to_yaml_file, py-sc-fermi's
DefectSystem, Spinney's write_formation_energies, monty dumps of pymatgen-analysis-defects objects made from
the VASP files of its own tests, and DefAP's own examples; PyDEF, PyCDT and AiiDA-defects files follow the
layout of their export code.  program_concentrations.json holds each program's own dilute concentrations
(computed with its code), which the converted KROGER databases must give.  Readers that need a program
(pymatgen-analysis-defects, pymatgen) are skipped when it is not installed.  The window is driven through its
callbacks with `pytest --rungui`.
"""

import copy
import json
import math
import os

import numpy as np
import pytest

from pykroger.defect_import import PROGRAMS, common, guess_program, read_file
from pykroger.io import load_defects, save_defects

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, 'reference', 'defect_programs')
KB = 8.617333262e-5
MATERIAL = dict(vibent_T0=200.0, carrier_mu300=[100.0, 10.0], NcRef=1e18, NvRef=1e19, eps_r=10.0,
                lattice_constants_A=[4.0, 4.0, 4.0], lattice_angles_deg=[90.0, 90.0, 90.0])


def path(*parts):
    return os.path.join(DATA, *parts)


def _finish(extract, recipe, **inputs):
    recipe = copy.deepcopy(recipe)
    for key, value in inputs.items():
        recipe[key].update(value) if isinstance(value, dict) else recipe.__setitem__(key, value)
    for field, value in MATERIAL.items():
        if recipe['material'].get(field) is None or (isinstance(recipe['material'][field], list)
                                                       and None in recipe['material'][field]):
            recipe['material'][field] = value
    return common.sync_recipe(extract, recipe)


def _program_concentrations(folder):
    with open(path(folder, 'program_concentrations.json'), encoding='utf-8') as handle:
        return json.load(handle)


def _kroger(db, i, EF, mu, T):
    dG = db.cs_Eform[i] + db.cs_q[i] * EF - sum(db.cs_dm[i][k] * mu.get(el, 0.0) for k, el in enumerate(db.element_names))
    return db.cs_tot_prefactor[i] * math.exp(-dG / (KB * T))


# --------------------------------------------------------------------------
# names
# --------------------------------------------------------------------------

@pytest.mark.parametrize('name, kind, changes, site', [
    ('V_Cd', 'Vacancy', {'Cd': -1}, 'Cd'), ('v_Cd_1', 'Vacancy', {'Cd': -1}, 'Cd'), ('Va_O1', 'Vacancy', {'O': -1}, 'O'),
    ('V_{Cd}^{-2}', 'Vacancy', {'Cd': -1}, 'Cd'), ('Vac_Cd(3)', 'Vacancy', {'Cd': -1}, 'Cd'),
    ('Cd_i', 'Interstitial', {'Cd': 1}, ''), ('Cd_i_Td_Te2.83', 'Interstitial', {'Cd': 1}, ''),
    ('Int_Cd_1', 'Interstitial', {'Cd': 1}, ''), ('H_i1', 'Interstitial', {'H': 1}, ''),
    ('Cl_Te', 'Substitution', {'Cl': 1, 'Te': -1}, 'Te'), ('Cl_{Te}', 'Substitution', {'Cl': 1, 'Te': -1}, 'Te'),
    ('Subs(Te(1)_by_Cl(1))', 'Substitution', {'Cl': 1, 'Te': -1}, 'Te'),
    ('V_Cd+Cl_Te', 'Complex', {'Cd': -1, 'Cl': 1, 'Te': -1}, ''),
    ('Va_Mg1_Va_O1', 'Complex', {'Mg': -1, 'O': -1}, ''),
    ('X_complex', 'Unknown', {}, ''),
])
def test_names_are_read(name, kind, changes, site):
    parsed = common.parse_defect_name(name, ['Cd', 'Te'])
    assert parsed['defect_type'] == kind
    assert parsed['element_changes'] == changes
    assert parsed['site_element'] == site


def test_charges_are_taken_off_names():
    assert common.strip_charge('V_Cd_-2') == 'V_Cd'
    assert common.strip_charge('V_{Cd}^{+1}') == 'V_{Cd}'
    assert common.strip_charge('Cl_Te') == 'Cl_Te'


def test_programs_answer_the_two_questions():
    assert len(PROGRAMS) == 8
    for program in PROGRAMS.values():
        assert program['migration'].startswith('No.')
        assert program['complexes'].split('.')[0] in ('Yes, when the defect is a DefectComplex: it keeps the list of '
                                                      'its point defects, and the converter matches them to the '
                                                      'defects of the database', 'No', 'Partly',
                                                      'Yes, as defect studies with several defects: the DEFECTS '
                                                      'section lists the parts of the study\'s defect, and the '
                                                      'converter matches them to the defects of the database')
        assert program['energy_reference'] in common.ENERGY_REFERENCES


@pytest.mark.parametrize('file, program', [
    ('pydefect/defect_energy_summary.json', 'pydefect'), ('sc_fermi/input-fermi.dat', 'sc_fermi'),
    ('sc_fermi/CdTe_py_sc_fermi.yaml', 'sc_fermi'), ('spinney/GaN_formation_energies.txt', 'spinney'),
    ('defap/PuO2.input', 'defap'), ('pydef/CdTe_V_Cd.txt', 'pydef'),
    ('pymatgen_legacy/GaN_pycdt_defect_data.json', 'pymatgen_legacy'),
    ('aiida_defects/aiida_defects_export.json', 'aiida_defects'),
    ('pymatgen_defects/GaN_Mg_formation_energy_diagrams.json.gz', 'pymatgen_defects')])
def test_program_is_guessed_from_the_file(file, program):
    assert guess_program(path(file)) == program


# --------------------------------------------------------------------------
# pydefect
# --------------------------------------------------------------------------

def test_pydefect_gives_pydefects_concentrations():
    x = read_file('pydefect', path('pydefect', 'defect_energy_summary.json'))
    recipe = common.default_recipe(x)
    assert common.missing_inputs(x, recipe) == []
    assert recipe['groups']['Va_O1']['kroger_name'] == 'V_{O1}'
    # the complex's parts come from defect_in.yaml (replaced_sites) and match the database's vacancies
    assert recipe['complexes']['V_{Mg1}-V_{O1}']['constituents'] == ['V_{Mg1}', 'V_{O1}']
    db, material, _log = common.build(x, _finish(x, recipe))
    assert material is not None and material['eps_r'] == pytest.approx(7.8)
    assert db.site_names[:2] == ['Mg1', 'O1']
    k = db.cs_names.index('V_{O1}^{+1}')
    assert db.cs_Eform[k] == pytest.approx(4.9) and db.cs_degen_factor_elec[k] == 2
    reference = _program_concentrations('pydefect')
    compared = 0
    for limit, values in reference['limits'].items():
        mu = x['host']['chempot_limits'][limit]
        for i, source in enumerate(db.cs_source_names):
            if source in values:
                assert _kroger(db, i, reference['fermi_level_eV'], mu, reference['T_K']) == \
                    pytest.approx(values[source], rel=1e-7)
                compared += 1
    assert compared == 22
    rows = common.check_against_program(x, recipe, db)
    assert len(rows) == 22 and max(abs(math.log(r[5])) for r in rows) < 1e-9


def test_pydefect_shallow_states_can_be_left_out():
    x = read_file('pydefect', path('pydefect', 'defect_energy_summary.json'), allow_shallow=False)
    assert 'Al_Mg1_0' not in [e['doped_name'] for e in x['entries']]


# --------------------------------------------------------------------------
# SC-Fermi / py-sc-fermi
# --------------------------------------------------------------------------

@pytest.mark.parametrize('file', ['input-fermi.dat', 'CdTe_py_sc_fermi.yaml'])
def test_sc_fermi_gives_py_sc_fermis_concentrations(file):
    x = read_file('sc_fermi', path('sc_fermi', file), formula='CdTe')
    recipe = common.default_recipe(x)
    assert x['host']['energy_reference'] == 'file_chempots'
    assert x['host']['primitive_volume_A3'] == pytest.approx(68.02, rel=1e-6)
    assert sorted(common.missing_inputs(x, recipe)) == sorted(
        f'chemical potential of {el} at the conditions of the file (eV)' for el in ('Cd', 'Te', 'Cl'))
    chempots = {'Cd': -0.3, 'Te': -0.2, 'Cl': -1.1}
    recipe = _finish(x, recipe, file_chempots=chempots)
    assert recipe['groups']['V_Cd+Cl_Te']['kroger_name'] == 'V_{Cd}-Cl_{Te}'
    assert recipe['complexes']['V_{Cd}-Cl_{Te}']['constituents'] == ['V_{Cd}', 'Cl_{Te}']
    db, _material, _log = common.build(x, recipe)
    k = db.cs_names.index('V_{Cd}^{-1}')
    assert db.cs_Eform[k] == pytest.approx(2.9 + 0.3)           # E_file + sum dm mu -> elemental references
    reference = _program_concentrations('sc_fermi')['limits']['file']
    T, EF = 1000.0, 0.75
    compared = 0
    for i, source in enumerate(db.cs_source_names):
        if source in reference:
            assert _kroger(db, i, EF, chempots, T) == pytest.approx(reference[source], rel=1e-6)
            compared += 1
    assert compared == 11
    if file.endswith('.yaml'):
        assert x['host']['dos']['Nc_300K_cm3'] > 0


# --------------------------------------------------------------------------
# DefAP
# --------------------------------------------------------------------------

def test_defap_example_si_formation_energy_follows_defap():
    x = read_file('defap', path('defap', 'Si.input'))
    assert x['host']['elements'] == ['Si'] and x['host']['all_elements'] == ['Si', 'P']
    assert x['host']['primitive_volume_A3'] == pytest.approx(163.79786 / 8)
    recipe = common.default_recipe(x)
    assert common.missing_inputs(x, recipe) == ['reference energy of Si (eV/atom)', 'reference energy of P (eV/atom)']
    refs = {'Si': -5.425776852, 'P': -5.0}
    recipe = _finish(x, recipe, reference_energies=refs)
    db, _material, _log = common.build(x, recipe)
    # DefAP: E - Host_supercell + q E_VBM + n mu + Makov-Payne (Coulombic_correction 1, L = 16.41, eps = 11.9)
    with open(path('defap', 'Si.defects'), encoding='utf-8') as handle:
        first = handle.readline().split()
    name, q, E, removed = first[0], int(first[4]), float(first[5]), int(first[7])
    expected = E + 1171.9678 + q * 5.56951365 + 14.39942 * q ** 2 * 2.8373 / (2 * 16.41 * 11.9) + removed * refs['Si']
    source = f'{name} q={q:+d}'
    assert db.cs_Eform[db.cs_source_names.index(source)] == pytest.approx(expected)
    rows = common.check_against_program(x, recipe, db)
    assert rows and max(abs(math.log(r[5])) for r in rows if not r[6]) < 1e-9


def test_defap_puo2_needs_the_volume_per_formula_unit():
    x = read_file('defap', path('defap', 'PuO2.input'))
    recipe = common.default_recipe(x)
    assert 'cell volume (A^3)' in common.missing_inputs(x, recipe)
    recipe = _finish(x, recipe, cell={'volume_A3': 40.0}, reference_energies={'Pu': -14.0, 'O': -4.9})
    db, _material, _log = common.build(x, recipe)
    assert db.site_names[:2] == ['Pu', 'O']
    k = db.cs_names.index('V_{O}^{+2}')
    assert db.cs_tot_prefactor[k] == pytest.approx(2 / 40e-24)   # DefAP multiplicity 2 per formula unit


# --------------------------------------------------------------------------
# Spinney, PyDEF, AiiDA-defects
# --------------------------------------------------------------------------

def test_spinney_reads_names_and_asks_for_unknown_species():
    x = read_file('spinney', path('spinney', 'GaN_formation_energies.txt'), formula='GaN',
                  structure_file=path('spinney', 'POSCAR'))
    recipe = common.default_recipe(x)
    missing = common.missing_inputs(x, recipe)
    assert 'element changes of X_complex' in missing
    recipe['species']['X_complex'] = {'defect_type': 'Complex', 'element_changes': {'Mg': 1, 'Ga': -1, 'N': -1},
                                      'site_element': ''}
    recipe = _finish(x, recipe, file_chempots={'Ga': -0.5, 'N': -0.6, 'Mg': -1.2})
    assert common.missing_inputs(x, recipe) == []
    db, _material, _log = common.build(x, recipe)
    k = db.cs_names.index('V_{N}^{+3}')
    assert db.cs_Eform[k] == pytest.approx(0.3 + 0.6)
    assert db.cs_tot_prefactor[k] == pytest.approx(2 / (x['host']['primitive_volume_A3'] * 1e-24))
    assert 'Mg_{Ga}-V_{N}' not in db.defect_names and 'X_complex' in db.defect_names
    candidates = common.convert.complex_candidates(db, 'X_complex')
    assert ['Mg_{Ga}', 'V_{N}'] in candidates or ['V_{N}', 'Mg_{Ga}'] in candidates


def test_pydef_complex_study_gives_its_parts():
    x = read_file('pydef', path('pydef'), formula='CdTe')
    recipe = common.default_recipe(x)
    refs = {'Cd': -1.0, 'Te': -3.1, 'Cl': -1.8}
    recipe = _finish(x, recipe, cell={'volume_A3': 272.1, 'sites_per_cell': {'Cd': 4, 'Te': 4}},
                     reference_energies=refs)
    names = [item['kroger_name'] for item in recipe['groups'].values()]
    assert 'V_{Cd}-Cl_{Te}' in names
    assert recipe['complexes']['V_{Cd}-Cl_{Te}']['constituents'] == ['V_{Cd}', 'Cl_{Te}']
    db, _material, _log = common.build(x, recipe)
    k = db.cs_names.index('V_{Cd}^{-1}')
    # PyDEF: E_def - E_host + n mu + q VBM + total correction, with mu = E_ref
    assert db.cs_Eform[k] == pytest.approx(-328.1 + 335.12345 - 2.5 + 0.12 + refs['Cd'])


def test_aiida_defects_energies_go_back_to_the_vbm():
    x = read_file('aiida_defects', path('aiida_defects', 'aiida_defects_export.json'), formula='Li3ClO')
    recipe = common.default_recipe(x)
    assert common.missing_inputs(x, recipe) == []          # ref_energy and the volume are in the export
    db, _material, _log = common.build(x, _finish(x, recipe))
    k = db.cs_names.index('V_{Li}^{-1}')
    # E(EF) - q EF - species * mu  (V_Li: species Li -1), then minus dm * E_ref
    assert db.cs_Eform[k] == pytest.approx(1.1 + 2.1 - (-2.9) + (-1.9))
    assert db.cs_tot_prefactor[k] == pytest.approx(3 / 60.5e-24)


# --------------------------------------------------------------------------
# pymatgen-analysis-defects and PyCDT (need pymatgen)
# --------------------------------------------------------------------------

def test_pymatgen_defects_gives_pymatgens_concentrations():
    pytest.importorskip('pymatgen.analysis.defects.thermo')
    x = read_file('pymatgen_defects', path('pymatgen_defects', 'GaN_Mg_formation_energy_diagrams.json.gz'))
    recipe = common.default_recipe(x)
    assert recipe['groups']['Mg_Ga+v_N']['kroger_name'] == 'Mg_{Ga}-V_{N}'
    assert recipe['complexes']['Mg_{Ga}-V_{N}']['constituents'] == ['', '']   # V_N is not in the file
    db, _material, _log = common.build(x, _finish(x, recipe))
    reference = _program_concentrations('pymatgen_defects')
    indices = [i for i, n in enumerate(db.cs_names) if n.startswith('Mg_{Ga}^')]
    for limit, values in reference['limits'].items():
        mu = x['host']['chempot_limits'][limit]
        total = sum(_kroger(db, i, reference['fermi_level_eV'], mu, reference['T_K']) for i in indices)
        lowest = max(_kroger(db, i, reference['fermi_level_eV'], mu, reference['T_K']) for i in indices)
        # pymatgen: multiplicity x Fermi-Dirac of the lowest charge state; KROGER: sum of Boltzmann terms
        assert lowest == pytest.approx(values['Mg_Ga'], rel=1e-3) or total == pytest.approx(values['Mg_Ga'], rel=2e-2)


def test_pycdt_legacy_entries_follow_the_old_formation_energy():
    pytest.importorskip('pymatgen.core')
    x = read_file('pymatgen_legacy', path('pymatgen_legacy', 'GaN_pycdt_defect_data.json'))
    recipe = common.default_recipe(x)
    refs = {'Ga': -3.03, 'N': -8.3, 'Mg': -1.5}
    recipe = _finish(x, recipe, reference_energies=refs)
    db, _material, _log = common.build(x, recipe)
    k = db.cs_names.index('V_{N}^{+3}')
    assert db.cs_Eform[k] == pytest.approx(-6.1 + 0.9 + 3 * 5.12 + refs['N'])
    assert x['host']['el_ref_hints']['Ga']['value'] == pytest.approx(-3.03)
    rows = common.check_against_program(x, recipe, db)
    assert rows and max(abs(math.log(r[5])) for r in rows) < 1e-9


# --------------------------------------------------------------------------
# files and recipes
# --------------------------------------------------------------------------

def test_saved_extract_and_recipe_rebuild_the_same_database(tmp_path):
    from pykroger.defect_import.__main__ import main
    x = read_file('sc_fermi', path('sc_fermi', 'input-fermi.dat'), formula='CdTe')
    recipe = _finish(x, common.default_recipe(x), file_chempots={'Cd': -0.3, 'Te': -0.2, 'Cl': -1.1})
    db, _material, _log = common.build(x, recipe)
    common.save_extract(str(tmp_path / 'CdTe_extract.json'), x)
    recipe['extract_file'] = 'CdTe_extract.json'
    common.save_recipe(str(tmp_path / 'CdTe_recipe.json'), recipe)
    assert main([str(tmp_path / 'CdTe_recipe.json'), str(tmp_path / 'out')]) == 0
    again = load_defects(str(tmp_path / 'out' / 'CdTe_defects.json'))
    assert again.cs_names == db.cs_names
    assert np.allclose(again.cs_Eform, db.cs_Eform)
    save_defects(str(tmp_path / 'CdTe.mat'), db)
    assert load_defects(str(tmp_path / 'CdTe.mat')).cs_names == db.cs_names


# --------------------------------------------------------------------------
# window
# --------------------------------------------------------------------------

@pytest.fixture
def testing_windows():
    from pykroger.gui import widgets
    old = widgets.TESTING
    widgets.TESTING = True
    yield
    widgets.TESTING = old


@pytest.mark.gui
def test_window_converts_an_sc_fermi_file(tmp_path, testing_windows):
    from pykroger.gui.defect_import_window import DefectImportWindow
    window = DefectImportWindow()
    window.load(path('sc_fermi', 'input-fermi.dat'), program='sc_fermi', options={'formula': 'CdTe'})
    assert any('chemical potential of cd' in text.lower() for _tab, text in window.missing_items())
    for element, value in (('Cd', -0.3), ('Te', -0.2), ('Cl', -1.1)):
        window.ref_fields[element].set(value)
        window._ref_changed(element)
    for field, value in MATERIAL.items():
        if field in window.material_fields and not window.material_fields[field].text().strip():
            window.material_fields[field].set(value)
            window._material_changed(field)
    assert window.build()
    paths = window.save(str(tmp_path), 'CdTe', mat=False)
    assert any(p.endswith('CdTe_defects.json') for p in paths)
    assert load_defects(os.path.join(str(tmp_path), 'CdTe_defects.json')).num_defects == 5
    window.close()


@pytest.mark.gui
def test_window_species_tab_sets_unknown_species(testing_windows):
    from pykroger.gui.defect_import_window import DefectImportWindow
    window = DefectImportWindow()
    window.load(path('spinney', 'GaN_formation_energies.txt'), program='spinney',
                options={'formula': 'GaN', 'structure_file': path('spinney', 'POSCAR')})
    window.species_fields['X_complex']['element_changes'].set('Mg:1 Ga:-1 N:-1')
    assert window.apply_species()
    assert window.recipe['species']['X_complex']['element_changes'] == {'Mg': 1, 'Ga': -1, 'N': -1}
    window.close()


WINDOW_FILES = [
    ('pydefect', 'pydefect/defect_energy_summary.json', {}),
    ('sc_fermi', 'sc_fermi/CdTe_py_sc_fermi.yaml', {'formula': 'CdTe'}),
    ('spinney', 'spinney/GaN_formation_energies.txt', {'formula': 'GaN', 'structure_file': 'spinney/POSCAR'}),
    ('defap', 'defap/Si.input', {}),
    ('defap', 'defap/PuO2.input', {}),
    ('pydef', 'pydef', {'formula': 'CdTe'}),
    ('aiida_defects', 'aiida_defects/aiida_defects_export.json', {'formula': 'Li3ClO'}),
    ('pymatgen_legacy', 'pymatgen_legacy/GaN_pycdt_defect_data.json', {}),
    ('pymatgen_defects', 'pymatgen_defects/GaN_Mg_formation_energy_diagrams.json.gz', {}),
]


@pytest.mark.gui
@pytest.mark.parametrize('program, file, options', WINDOW_FILES)
def test_window_opens_every_program(program, file, options, testing_windows):
    if program.startswith('pymatgen'):
        pytest.importorskip('pymatgen.core')
    from pykroger.gui.defect_import_window import DefectImportWindow
    options = {k: (path(v) if k == 'structure_file' else v) for k, v in options.items()}
    window = DefectImportWindow(path(file), program=program, options=options)
    try:
        assert not [m for kind, m in window.messages if kind == 'error']
        assert window.missing_items()
        texts = window.summary.get('1.0', 'end')
        assert 'migration paths or barriers?  No.' in texts
        if window.extract is not None:
            unit = window.unit_tree.get_children()[0]
            window.unit_tree.selection_set(unit)
            window._show_unit()
            if window.complex_names():
                window.complex_list.selection_set(0)
                window._show_complex()
        assert window.apply_species()
    finally:
        window.close()
