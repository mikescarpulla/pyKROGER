"""DASP -> KROGER converter (pykroger.dasp_import, pykroger.gui.dasp_window).

DASP is commercial and no DASP output is public, so reference/dasp/CdTe_example
is a DASP-format run folder written by reference/dasp/make_cdte_example.py
from the doped CdTe example, in the formats the DASP manual documents
(DefectParams.txt, dasp.in, TSC stable_recalc_2d.out, POSCAR).  The KROGER
database made from it must give doped's own concentrations for CdTe, which
checks the whole DASP route against an independent code.  The window is
driven through its callbacks with `pytest --rungui`.
"""

import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest

from pykroger.dasp_import import convert, read as dasp_read
from pykroger.io import load_defects, save_defects

HERE = os.path.dirname(__file__)
EXAMPLE = os.path.join(HERE, 'reference', 'dasp', 'CdTe_example')
DOPED_CDTE = os.path.join(HERE, 'reference', 'doped', 'CdTe_LZ_extract.json')
DOPED_TO_DASP = {'v_Cd': 'V_Cd1', 'v_Te': 'V_Te1', 'Cd_Te': 'Cd_Te1', 'Te_Cd': 'Te_Cd1', 'Cd_i_Td_Cd2.83': 'Cd_i-1',
                 'Cd_i_Td_Te2.83': 'Cd_i-2', 'Te_i_Td_Te2.83_a': 'Te_i-1', 'Te_i_Td_Te2.83_b': 'Te_i-2'}

# the DefectParams.txt line printed in the DASP manual (section 4.4.1, ZnGeP2)
MANUAL_LINE = ('P_Zn1 1.245078e+22 2 1.0959 1 0.7854 2 0.602 1 0.3478 2 1.3758 1 1.8193 2 1.8431 1 2.0373 2 '
               '3.993075 2.591475')


@pytest.fixture(scope='module')
def example():
    return dasp_read.read_dasp(EXAMPLE)


def _ready(read):
    """Default recipe with Cl's chemical potential typed (the TSC file leaves the dopant out)."""
    recipe = convert.default_recipe(read)
    recipe['chemical_potentials']['typed_p1_eV'] = {'Cl': -1.5}
    recipe['chemical_potentials']['typed_p2_eV'] = {'Cl': -1.5}
    _extract, recipe = convert.update(read, recipe)
    return recipe


def test_manual_line_order():
    defect = dasp_read.parse_defect_line(MANUAL_LINE)
    assert defect['name'] == 'P_Zn1' and defect['sites_cm3'] == pytest.approx(1.245078e22)
    states = {s['charge']: s for s in defect['charge_states']}
    assert sorted(states) == [-4, -3, -2, -1, 0, 1, 2, 3, 4]
    # g0 first, then (0/q) followed by g_q: (0/+) 1.0959 with g = 1, (0/4-) 2.0373 with g = 2
    assert states[0]['degeneracy'] == 2 and states[1]['level_eV'] == 1.0959 and states[1]['degeneracy'] == 1
    assert states[-4]['level_eV'] == 2.0373 and states[-4]['degeneracy'] == 2
    assert states[-1]['Eform_p1_eV'] == pytest.approx(3.993075 + 1.3758)
    assert states[2]['Eform_p2_eV'] == pytest.approx(2.591475 - 2 * 0.7854)
    absent = dasp_read.parse_defect_line('V_O1 1e22 1 2.1 2 x x x x x x x x x x x x x x 4.0 3.0')
    assert [s['charge'] for s in absent['charge_states']] == [0, 1]
    with pytest.raises(ValueError, match='21 strings'):
        dasp_read.parse_defect_line('V_O1 1e22 1 2.1 2 4.0 3.0 1')


def test_names():
    read = convert.interpret_name
    assert read('V_Te1')['element_changes'] == {'Te': -1} and read('V_Te1')['site'] == 'Te1'
    assert read('Cd_Te1')['kind'] == 'Substitution' and read('Cd_Te1')['element_changes'] == {'Cd': 1, 'Te': -1}
    assert read('Te_i-3')['kind'] == 'Interstitial' and read('Te_i-3')['site'] == '3'
    assert read('N_i')['element_changes'] == {'N': 1}
    pair = read('V_Cd1+Cl_Te1')
    assert pair['kind'] == 'Complex' and pair['parts'] == ['V_Cd1', 'Cl_Te1'] and pair['status'] == 'read'
    assert pair['element_changes'] == {'Cd': -1, 'Cl': 1, 'Te': -1}
    assert read('Cl_Te1-V_Cd1')['parts'] == ['Cl_Te1', 'V_Cd1']
    # vanadium in the calculation: V_Ga1 reads as a vacancy or as V on Ga
    vanadium = read('V_Ga1', ['Ga', 'O', 'V'])
    assert vanadium['status'] == 'ambiguous' and len(vanadium['alternatives']) == 2
    assert read('DX_center')['status'] == 'unread'


def test_read_example(example):
    params = example['defect_params']
    assert params['growth_T_K'] == 1000 and params['working_T_K'] == 300
    assert example['dasp_in']['epsilon'] == 9.13 and example['dasp_in']['ddc_path'] == [2, 3]
    assert example['poscar']['formula'] == 'CdTe'
    assert example['point_sets'][0]['elements'] == ['Cd', 'Te'] and len(example['point_sets'][0]['points']) == 3


def test_points_fitted_and_cl_asked(example):
    recipe = convert.default_recipe(example)
    assert recipe['chemical_potentials']['p1_point'] == 2 and recipe['chemical_potentials']['p2_point'] == 3
    fits = convert.fit_point_pairs(example, recipe['dasp_defects'])
    assert fits[0]['residual_eV'] < 1e-5 and fits[1]['residual_eV'] > 1
    extract = convert.to_extract(example, recipe)
    assert extract['host']['missing_chemical_potentials'] == ['Cl']
    with pytest.raises(ValueError, match='Cl'):
        convert.build(example, recipe)


def test_database_gives_dopeds_concentrations(example):
    recipe = _ready(example)
    assert recipe['groups']['V_Cd1']['kroger_name'] == 'V_{Cd}'
    assert recipe['groups']['Te_i_1']['kroger_name'] == 'Te_{i,1}'
    db, material, log, extract = convert.build(example, recipe)
    assert material is None and 'vibent_T0' in log[-1]
    assert db.site_names[:2] == ['Cd', 'Te'] and 'i_Te_1' in db.site_names
    k = db.cs_names.index('V_{Cd}^{0}')
    assert db.cs_Eform[k] == pytest.approx(3.1497, abs=1e-3) and list(db.cs_dm[k]) == [-1, 0, 0]
    assert db.cs_degen_factor_elec[k] == 6 and db.cs_tot_prefactor[k] == pytest.approx(6 * 1.427752e22, rel=1e-6)
    rows = convert.check_against_dasp(extract, recipe, db)
    assert len(rows) == 2 * 35
    assert max(abs(math.log(r[5])) for r in rows) < 1e-4
    # doped's own concentrations (1000 K, mid-gap, Cd-rich = p1, Te-rich = p2) for the same defects
    with open(DOPED_CDTE, encoding='utf-8') as handle:
        doped = json.load(handle)
    names = [e['doped_name'] for e in doped['entries']]
    compared = 0
    for limit, point in (('Cd-CdTe', 'p1'), ('CdTe-Te', 'p2')):
        for entry in doped['entries']:
            if names.count(entry['doped_name']) > 1:  # doped's name is not unique for the two Te_i groups
                continue
            q = entry['charge']
            label = f"{DOPED_TO_DASP[entry['group']]}_{q:+d}" if q else f"{DOPED_TO_DASP[entry['group']]}_0"
            row = next(r for r in rows if r[0] == point and r[2] == label)
            assert row[3] == pytest.approx(doped['reference_concentrations']['limits'][limit][entry['doped_name']],
                                           rel=1e-4)
            compared += 1
    assert compared >= 2 * 25


def test_complex_from_name_and_binding_energy(example):
    recipe = _ready(example)
    assert recipe['complexes']['V_{Cd}-Cl_{Te}'] == {'constituents': ['V_{Cd}', 'Cl_{Te}'], 'proposed_from_name': True}
    db, _m, log, _x = convert.build(example, recipe)
    rows = convert.shared.complex_binding_energies(db, 'V_{Cd}-Cl_{Te}', 'V_{Cd}', 'Cl_{Te}')
    best = {r['complex']: r['binding_energy_eV'] for r in rows if r['lowest_pair']}
    # the example binds V_Cd^{2-} + Cl_Te^{+} by 0.5 eV into the 1- complex
    assert best['V_{Cd}-Cl_{Te}^{-1}'] == pytest.approx(0.5, abs=1e-5)
    d = db.defect_names.index('V_{Cd}-Cl_{Te}')
    assert db.defect_is_complex[d] and db.defect_constituents[d] == ['V_{Cd}', 'Cl_{Te}']
    assert any('neither V_{Cd} nor Cl_{Te} is mobile' in line for line in log)
    recipe['defects']['V_{Cd}']['D0_cm2_s'] = 1e-3
    recipe['defects']['V_{Cd}']['Em_eV'] = 1.1
    db, _m, log, _x = convert.build(example, recipe)
    assert not any('mobile' in line for line in log)
    assert db.cs_Do[db.cs_names.index('V_{Cd}^{-2}')] == 1e-3


def test_unreadable_name_gets_composition(example, tmp_path):
    folder = tmp_path / 'run'
    (folder / 'ddc').mkdir(parents=True)
    text = open(os.path.join(EXAMPLE, 'ddc', 'DefectParams.txt'), encoding='utf-8').read()
    (folder / 'ddc' / 'DefectParams.txt').write_text(text.replace('V_Cd1+Cl_Te1', 'complexA'), encoding='utf-8')
    for name in ('dasp.in', 'POSCAR'):
        (folder / name).write_text(open(os.path.join(EXAMPLE, name), encoding='utf-8').read(), encoding='utf-8')
    read = dasp_read.read_dasp(str(folder))
    assert read['point_sets'] == []
    recipe = convert.default_recipe(read)
    assert recipe['dasp_defects']['complexA']['status'] == 'unread'
    with pytest.raises(ValueError, match='Cd'):
        convert.build(read, recipe)
    recipe['chemical_potentials'].update(typed_p1_eV={'Cd': 0.0, 'Te': -1.251317, 'Cl': -1.5},
                                         typed_p2_eV={'Cd': -1.251317, 'Te': 0.0, 'Cl': -1.5})
    with pytest.raises(ValueError, match='complexA'):
        convert.build(read, recipe)
    recipe = convert.set_interpretation(read, recipe, 'complexA', kind='Complex', site='',
                                        element_changes={'Cd': -1, 'Te': -1, 'Cl': 1})
    _extract, recipe = convert.update(read, recipe)
    assert dict(convert.consistency(read, recipe))['complexA'] == pytest.approx(0, abs=1e-5)
    db, _m, _l, _x = convert.build(read, recipe)
    assert 'complexA' in db.defect_names
    assert convert.shared.complex_candidates(db, 'complexA')[0] == ['V_{Cd}', 'Cl_{Te}']


def test_files_and_rebuild(example, tmp_path):
    recipe = _ready(example)
    recipe['material']['vibent_T0'] = 200.0
    recipe['material']['carrier_mu300'] = [1000.0, 80.0]
    db, material, _log, _x = convert.build(example, recipe)
    assert material['eps_r'] == 9.13 and material['EgRef'] == pytest.approx(1.4986)
    assert material['NcRef'] == pytest.approx(2.086e17, rel=1e-3)
    dasp_read.save_dasp_read(tmp_path / 'CdTe_dasp_read.json', example)
    recipe['read_file'] = 'CdTe_dasp_read.json'
    convert.save_recipe(tmp_path / 'CdTe_dasp_recipe.json', recipe)
    save_defects(str(tmp_path / 'direct.json'), db, 'test')
    out = tmp_path / 'out'
    result = subprocess.run([sys.executable, '-m', 'pykroger.dasp_import', str(tmp_path / 'CdTe_dasp_recipe.json'),
                             str(out)], capture_output=True, text=True, check=True)
    assert 'largest deviation' in result.stdout
    rebuilt = load_defects(str(out / 'CdTe_defects.json'))
    direct = load_defects(str(tmp_path / 'direct.json'))
    assert list(rebuilt.cs_names) == list(direct.cs_names)
    assert np.allclose(rebuilt.cs_Eform, direct.cs_Eform)
    assert (out / 'CdTe.json').exists()
    assert convert.load_recipe(tmp_path / 'CdTe_dasp_recipe.json')['format'] == convert.RECIPE_FORMAT


@pytest.mark.gui
def test_converter_window(tmp_path):
    import pykroger.gui.widgets as widgets
    widgets.TESTING = True
    from pykroger.gui.dasp_window import DaspWindow
    window = DaspWindow(EXAMPLE)
    try:
        needs = [text for _tab, text in window.missing_items()]
        assert any('Chemical potential of Cl' in t for t in needs)
        assert any('proposed for V_{Cd}-Cl_{Te}' in t for t in needs)
        window.mu_fields['p1_Cl'].variable.set('-1.5x')
        assert 'Cl' in window.extract['host']['missing_chemical_potentials']
        window.mu_fields['p1_Cl'].variable.set('-1.5')
        window.mu_fields['p2_Cl'].variable.set('-1.5')
        assert window.extract['host']['missing_chemical_potentials'] == []
        assert not any('Chemical potential' in t for _tab, t in window.missing_items())
        window.name_tree.selection_set('V_Te1')
        window._show_name()
        window.name_fields['dm'].variable.set('[0 -1]')
        assert not window.apply_name() and 'give 3 numbers' in window.messages[-1][1]
        window.unit_tree.selection_set('V_Cd1')
        window._show_unit()
        window.defect_fields['D0_cm2_s'].set(1e-3)
        window.defect_fields['Em_eV'].set(1.1)
        assert window.apply_unit()
        window.complex_list.selection_set(0)
        window._show_complex()
        assert window.apply_complex()
        assert not any('proposed for' in t for _tab, t in window.missing_items())
        assert float(window.site_fields['i_Te_1'].text()) == pytest.approx(1.7133e23, rel=1e-3)
        for field, value in (('vibent_T0', 200), ('carrier_mu300', [1000, 80])):
            window.material_fields[field].set(value)
            window._material_changed(field)
        paths = window.save(str(tmp_path), 'CdTe')
        assert os.path.basename(paths[0]) == 'CdTe_defects.json' and any(p.endswith('CdTe.json') for p in paths)
        assert 'largest deviation' in window.result_text.get('1.0', 'end')
        reopened = DaspWindow(paths[-1])
        assert reopened.recipe['chemical_potentials']['typed_p1_eV'] == {'Cl': -1.5}
        assert reopened.recipe['defects']['V_{Cd}']['Em_eV'] == 1.1
        reopened.close()
    finally:
        window.close()


def test_example_is_current(tmp_path):
    """The committed example equals what make_cdte_example.py writes now."""
    script = os.path.join(HERE, 'reference', 'dasp', 'make_cdte_example.py')
    copy_dir = tmp_path / 'dasp'
    copy_dir.mkdir()
    (copy_dir / 'make_cdte_example.py').write_text(open(script, encoding='utf-8').read(), encoding='utf-8')
    (tmp_path / 'doped').mkdir()
    (tmp_path / 'doped' / 'CdTe_LZ_extract.json').write_text(open(DOPED_CDTE, encoding='utf-8').read(),
                                                             encoding='utf-8')
    subprocess.run([sys.executable, str(copy_dir / 'make_cdte_example.py')], check=True)
    for relative in ('ddc/DefectParams.txt', 'dasp.in', 'POSCAR', 'tsc/2d-figures/stable_recalc_2d.out'):
        made = (copy_dir / 'CdTe_example' / relative).read_text(encoding='utf-8')
        assert made == open(os.path.join(EXAMPLE, relative), encoding='utf-8').read(), relative
