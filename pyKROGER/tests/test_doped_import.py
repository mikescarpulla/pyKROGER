"""doped -> KROGER converter (pykroger.doped_import, pykroger.gui.doped_window).

The extracts in tests/reference/doped were read by read_doped from two
example files of the doped repository; they need no doped.  The window is
driven through its callbacks with `pytest --rungui` (needs tkinter and a
display, e.g. xvfb-run).  test_read_doped_example runs read_doped itself
when doped and a copy of the doped repository (DOPED_REPOSITORY) are present.
"""

import copy
import math
import os
import subprocess
import sys
import warnings

import numpy as np
import pytest

from pykroger.doped_import import convert
from pykroger.doped_import.extract import load_extract, save_extract
from pykroger.gui.typed_fields import read_value
from pykroger.io import load_defects, save_defects

HERE = os.path.dirname(__file__)
DOPED = os.path.join(HERE, 'reference', 'doped')


@pytest.fixture(scope='module')
def cdte():
    return load_extract(os.path.join(DOPED, 'CdTe_LZ_extract.json'))


@pytest.fixture(scope='module')
def cu2sise3():
    return load_extract(os.path.join(DOPED, 'Cu2SiSe3_extract.json'))


def _complete(recipe):
    recipe = copy.deepcopy(recipe)
    recipe['material']['vibent_T0'] = 200.0
    recipe['material']['carrier_mu300'] = [1000.0, 80.0]
    return recipe


def test_cdte_database_gives_dopeds_concentrations(cdte):
    recipe = convert.default_recipe(cdte)
    assert recipe['groups']['v_Cd']['kroger_name'] == 'V_{Cd}'
    assert recipe['groups']['Cd_i_Td_Te2.83']['kroger_name'] == 'Cd_{i,Te}'
    assert recipe['groups']['Te_i_Td_Te2.83_a']['kroger_name'] == 'Te_{i,Te,a}'
    db, material, log = convert.build(cdte, recipe)
    assert material is None and 'vibent_T0' in log[-1]
    assert db.site_names == ['Cd', 'Te', 'i_Td_Cd2.83', 'i_Td_Te2.83']
    k = db.cs_names.index('V_{Cd}^{0}')
    # doped LZ CdTe: 3.150 eV at EF = VBM, Cd and Te at their elemental references; g_orient 6
    assert db.cs_Eform[k] == pytest.approx(3.1497, abs=1e-3)
    assert db.cs_degen_factor_config[k] == 6 and db.cs_degen_factor_elec[k] == 1
    assert list(db.cs_dm[k]) == [-1, 0]
    rows = convert.check_against_doped(cdte, recipe, db)
    assert len(rows) == 58
    assert max(abs(math.log(r[5])) for r in rows) < 1e-6
    assert np.all(db.cs_Do == 0)


def test_split_groups_and_dopeds_cap(cu2sise3):
    recipe = convert.default_recipe(cu2sise3)
    # doped grouped the vacancies of the two Cu sites; KROGER gets one defect per site
    assert recipe['groups']['v_Cu_2 @Cu1']['kroger_name'] == 'V_{Cu1}'
    assert recipe['groups']['v_Cu_2 @Cu2']['kroger_name'] == 'V_{Cu2}'
    db, _material, _log = convert.build(cu2sise3, recipe)
    rows = convert.check_against_doped(cu2sise3, recipe, db)
    compared = [r for r in rows if not r[6]]
    assert len(compared) == 218 and sum(r[6] for r in rows) == 6
    assert max(abs(math.log(r[5])) for r in compared) < 1e-6
    assert 'caps' in convert.check_summary(rows)


def test_merging_groups_keeps_lowest_configuration(cdte):
    recipe = convert.default_recipe(cdte)
    recipe = convert.rename_unit(cdte, recipe, 'Te_i_Td_Te2.83_b', 'Te_{i,Te}')
    recipe = convert.rename_unit(cdte, recipe, 'Te_i_Td_Te2.83_a', 'Te_{i,Te}')
    assert recipe['defects']['Te_{i,Te}']['charges'] == [2, 1, 0, -1, -2]
    assert 'Te_{i,Te,a}' not in recipe['defects']
    db, _m, _l = convert.build(cdte, recipe)
    assert [db.cs_q[i] for i in range(db.num_cs) if db.cs_names[i].startswith('Te_{i,Te}')] == [2, 1, 0, -1, -2]
    rows = convert.check_against_doped(cdte, recipe, db)
    assert max(abs(math.log(r[5])) for r in rows) < 1e-6


def test_added_complex_from_binding_energies(cdte):
    recipe = convert.default_recipe(cdte)
    recipe['defects']['V_{Cd}']['D0_cm2_s'] = 1e-3
    recipe['defects']['V_{Cd}']['Em_eV'] = 1.2
    base, _m, _l = convert.build(cdte, recipe)
    pairs = convert.lowest_constituent_pairs(base, 'V_{Cd}', 'Te_{Cd}', [0, -1])
    assert pairs == [[0, 0], [-2, 1]]
    recipe['added_complexes'].append({'name': 'V_{Cd}-Te_{Cd}', 'constituents': ['V_{Cd}', 'Te_{Cd}'], 'charges': [0, -1],
                                      'constituent_charges': pairs, 'binding_energy_eV': [0.3, 0.4],
                                      'spin_degeneracy': 1.0, 'orientations': 4.0, 'D0_cm2_s': 0.0, 'Em_eV': 0.0})
    db, _m, log = convert.build(cdte, recipe)
    d = db.defect_names.index('V_{Cd}-Te_{Cd}')
    assert db.defect_is_complex[d] and db.defect_constituents[d] == ['V_{Cd}', 'Te_{Cd}']
    i = db.cs_names.index('V_{Cd}-Te_{Cd}^{-1}')
    E = db.cs_Eform[db.cs_names.index('V_{Cd}^{-2}')] + db.cs_Eform[db.cs_names.index('Te_{Cd}^{+1}')] - 0.4
    assert db.cs_Eform[i] == pytest.approx(E, abs=1e-12)
    assert list(db.cs_dm[i]) == [-2, 1] and list(db.cs_num_each_site[i])[:2] == [2, 0]
    assert db.cs_degen_factor_config[i] == 4
    rows = convert.complex_binding_energies(db, 'V_{Cd}-Te_{Cd}', 'V_{Cd}', 'Te_{Cd}')
    best = [r for r in rows if r['lowest_pair']]
    assert [round(r['binding_energy_eV'], 12) for r in best] == [0.3, 0.4]
    assert not any('mobile' in line for line in log)
    with pytest.raises(ValueError, match='do not add up'):
        bad = copy.deepcopy(recipe)
        bad['added_complexes'][0]['constituent_charges'] = [[0, 0], [0, 0]]
        convert.build(cdte, bad)


def test_complex_entry_from_doped_needs_constituents(cdte):
    extract = copy.deepcopy(cdte)
    vac = next(e for e in extract['entries'] if e['doped_name'] == 'v_Cd_-2')
    anti = next(e for e in extract['entries'] if e['doped_name'] == 'Te_Cd_+1')
    # a made-up complex entry, as a user-built doped DefectEntry would give it
    extract['entries'].append(dict(vac, doped_name='v_Cd+Te_Cd_-1', group='v_Cd+Te_Cd', charge=-1,
                                   E_abs_mu0_eV=vac['E_abs_mu0_eV'] + anti['E_abs_mu0_eV'] - 0.5,
                                   element_changes={'Cd': -2, 'Te': 1}, defect_type='Vacancy', site_class=None,
                                   orientational_degeneracy=4.0))
    recipe = convert.default_recipe(extract)
    assert recipe['complexes'] == {'v_Cd+Te_Cd': {'constituents': ['', '']}}
    db, _m, log = convert.build(extract, recipe)
    assert any('no constituents chosen' in line for line in log)
    assert convert.complex_candidates(db, 'v_Cd+Te_Cd') == [['V_{Cd}', 'Te_{Cd}']]
    rows = convert.complex_binding_energies(db, 'v_Cd+Te_Cd', 'V_{Cd}', 'Te_{Cd}')
    assert [r for r in rows if r['B'] == 'Te_{Cd}^{+1}'][0]['binding_energy_eV'] == pytest.approx(0.5, abs=1e-9)
    recipe['complexes']['v_Cd+Te_Cd']['constituents'] = ['V_{Cd}', 'Te_{Cd}']
    db, _m, log = convert.build(extract, recipe)
    d = db.defect_names.index('v_Cd+Te_Cd')
    assert db.defect_is_complex[d] and db.defect_constituents[d] == ['V_{Cd}', 'Te_{Cd}']
    assert any('neither V_{Cd} nor Te_{Cd} is mobile' in line for line in log)


def test_files_and_recipe_rebuild(cdte, tmp_path):
    from pykroger.d3rp.material_files import load_material, save_material
    recipe = _complete(convert.default_recipe(cdte))
    recipe['defects']['V_{Cd}']['D0_cm2_s'] = [1e-3, 2e-3, 3e-3]
    db, material, _log = convert.build(cdte, recipe)
    assert material['NcRef'] == pytest.approx(2.086e17, rel=1e-3) and material['eps_r'] == pytest.approx(9.13)
    assert material['num_sites'][:2] == pytest.approx([1.42775e22, 1.42775e22], rel=1e-4)
    path = tmp_path / 'CdTe_defects.json'
    save_defects(str(path), db, 'test')
    again = load_defects(str(path))
    assert again.cs_names == db.cs_names
    assert np.allclose(again.cs_tot_prefactor, db.cs_tot_prefactor) and np.allclose(again.cs_Do[:3], [1e-3, 2e-3, 3e-3])
    save_material(str(tmp_path / 'CdTe.json'), material, overwrite=True)
    assert load_material(str(tmp_path / 'CdTe.json'))['EgRef'] == pytest.approx(1.4986)
    save_extract(str(tmp_path / 'CdTe_doped_extract.json'), cdte)
    recipe['extract_file'] = 'CdTe_doped_extract.json'
    convert.save_recipe(str(tmp_path / 'CdTe_doped_recipe.json'), recipe)
    out = tmp_path / 'rebuilt'
    run = subprocess.run([sys.executable, '-m', 'pykroger.doped_import', str(tmp_path / 'CdTe_doped_recipe.json'), str(out)],
                         capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=os.path.join(HERE, '..', 'src')))
    assert run.returncode == 0, run.stderr
    rebuilt = load_defects(str(out / 'CdTe_defects.json'))
    assert np.allclose(rebuilt.cs_Eform, db.cs_Eform)


def test_rxns_generate_forms_the_complexes(cdte):
    from pykroger.constants import physical_constants
    from pykroger.kinetics.rxns import rxns_generate
    recipe = _complete(convert.default_recipe(cdte))
    recipe['defects']['V_{Cd}']['D0_cm2_s'] = 1e-3
    recipe['added_complexes'].append({'name': 'V_{Cd}-Te_{Cd}', 'constituents': ['V_{Cd}', 'Te_{Cd}'], 'charges': [0],
                                      'constituent_charges': [[0, 0]], 'binding_energy_eV': 0.3, 'orientations': 4.0})
    db, material, _log = convert.build(cdte, recipe)
    conditions = physical_constants()
    for key, value in material.items():
        if key not in ('format', 'name', 'description', 'sources'):
            conditions[key] = value
    conditions.T_anneal = 1000.0
    conditions.vib_ent_flag = 'Off'
    conditions.Boltz_or_FD_flag = 'Boltz'
    gen = dict(nu0_attempt=1e13, r_capture_cm=0.5e-7, coulomb_flag=1, complex_dissociation_flag='DetailedBalance',
               frenkel_flag='Off', B_rad=1e-11, relax_Ea=0.5, interband_k0=1e13, polaron_nu0=1e13,
               polaron_E_trap=[np.nan, np.nan], polaron_sigma=[np.nan, np.nan])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        rl = rxns_generate(db, conditions, gen)
    complexes = [n for n in rl['name'] if n.startswith('complex:')]
    assert complexes == ['complex: V_{Cd}^{0} + Te_{Cd}^{0} -> V_{Cd}-Te_{Cd}^{0}',
                         'complex: V_{Cd}^{-1} + Te_{Cd}^{+1} -> V_{Cd}-Te_{Cd}^{0}',
                         'complex: V_{Cd}^{-2} + Te_{Cd}^{+2} -> V_{Cd}-Te_{Cd}^{0}']


def test_typed_field_values():
    assert read_value('[2 1 0 -1]', 'integer_vector').tolist() == [2, 1, 0, -1]
    assert read_value('2:-1:-1', 'integer_vector').tolist() == [2, 1, 0, -1]
    assert read_value('[-2 0; -1 0]', 'matrix').tolist() == [[-2, 0], [-1, 0]]
    assert read_value('1e-3', 'nonnegative') == 1e-3
    assert read_value('Cl_{Te}-V_{Cd}', 'name') == 'Cl_{Te}-V_{Cd}'
    with pytest.raises(ValueError, match='whole numbers'):
        read_value('[1 0.5]', 'integer_vector')
    with pytest.raises(ValueError, match='no \\^'):
        read_value('V_{Cd}^{-2}', 'name')
    with pytest.raises(ValueError, match='give 3 numbers'):
        read_value('[1 2]', 'vector', count=3)
    with pytest.raises(ValueError, match='same number'):
        read_value('[1 2; 3]', 'matrix')
    with pytest.raises(ValueError, match='above zero'):
        read_value('0', 'positive')


@pytest.mark.skipif(not os.environ.get('DOPED_REPOSITORY'), reason='set DOPED_REPOSITORY to a doped clone')
def test_read_doped_example():
    pytest.importorskip('doped')
    from pykroger.doped_import.extract import read_doped
    extract = read_doped(os.path.join(os.environ['DOPED_REPOSITORY'], 'examples', 'CdTe',
                                      'CdTe_LZ_thermo_wout_meta.json.gz'))
    reference = load_extract(os.path.join(DOPED, 'CdTe_LZ_extract.json'))
    assert [e['doped_name'] for e in extract['entries']] == [e['doped_name'] for e in reference['entries']]
    assert np.allclose([e['E_abs_mu0_eV'] for e in extract['entries']], [e['E_abs_mu0_eV'] for e in reference['entries']])


@pytest.mark.gui
def test_converter_window(tmp_path):
    import pykroger.gui.widgets as widgets
    widgets.TESTING = True
    from pykroger.gui.doped_window import DopedWindow
    window = DopedWindow(os.path.join(DOPED, 'CdTe_LZ_extract.json'))
    try:
        needs = [text for _tab, text in window.missing_items()]
        assert 'Host material: vibent_T0' in needs and any('immobile' in t for t in needs)
        window.unit_tree.selection_set('v_Cd')
        window._show_unit()
        window.defect_fields['charges'].variable.set('[1 0.5]')
        assert not window.apply_unit() and 'whole numbers' in window.messages[-1][1]
        window._show_unit()
        window.defect_fields['D0_cm2_s'].set(1e-3)
        window.defect_fields['Em_eV'].set(1.2)
        assert window.apply_unit()
        assert window.recipe['defects']['V_{Cd}']['D0_cm2_s'] == 1e-3
        window.add_A.set('V_{Cd}')
        window.add_B.set('Te_{Cd}')
        window._propose_complex_name()
        assert window.add_fields['name'].text() == 'V_{Cd}-Te_{Cd}'
        window.add_fields['charges'].set([0, -1])
        window.fill_lowest_pairs()
        assert window.add_fields['constituent_charges'].text() == '[0 0; -2 1]'
        window.add_fields['binding_energy_eV'].set([0.3, 0.4])
        assert window.add_complex()
        window.complex_list.selection_set(0)
        window._show_complex()
        table = window.complex_fields['table']
        assert [table.item(i)['values'][3] for i in table.get_children()][0] in ('0.3000', 0.3)
        for field, value in (('vibent_T0', 200), ('carrier_mu300', [1000, 80])):
            window.material_fields[field].set(value)
            window._material_changed(field)
        paths = window.save(str(tmp_path), 'CdTe')
        assert os.path.basename(paths[0]) == 'CdTe_defects.json' and any(p.endswith('CdTe.json') for p in paths)
        reopened = DopedWindow(paths[-1])
        assert reopened.recipe['added_complexes'][0]['name'] == 'V_{Cd}-Te_{Cd}'
        reopened.close()
    finally:
        window.close()
