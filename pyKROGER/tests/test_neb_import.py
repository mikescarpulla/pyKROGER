"""NEB migration barriers into the converters (pykroger.neb_import, pykroger.gui.migration_tab).

The files in reference/neb were written by tools/make_neb_examples.py with each tool's own code (see the README
there): one real atomate2 run (ASE NEB with the EMT potential, a vacancy hop in fcc Cu) and the same images as a
pymatgen NEBAnalysis; emmet NebTaskDoc, NebPathwayResult and NebIntermediateImagesDoc documents and a
pymatgen-analysis-diffusion MigrationGraph made with those packages' classes from CdTe and LiF structures, with
made-up energies.  None of the tests needs atomate2, emmet or pymatgen.  The windows are driven through their
callbacks with `pytest --rungui`.
"""

import copy
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from pykroger.doped_import import convert
from pykroger.doped_import.extract import load_extract
from pykroger.neb_import import match, read

HERE = os.path.dirname(__file__)
NEB = os.path.join(HERE, 'reference', 'neb')
CU_JOB = os.path.join(NEB, 'atomate2_ase_emt_Cu_vacancy_job.json')
CU_ANALYSIS = os.path.join(NEB, 'pymatgen_NEBAnalysis_Cu_vacancy.json')
CDTE_VACANCY = os.path.join(NEB, 'atomate2_NebTaskDoc_CdTe_VCd.json')
CDTE_INTERSTITIAL = os.path.join(NEB, 'atomate2_NebPathwayResult_CdTe_Cdi.json')
CDTE_IMAGES_ONLY = os.path.join(NEB, 'atomate2_intermediate_images_CdTe.json')
LIF_GRAPH = os.path.join(NEB, 'diffusion_MigrationGraph_LiF.json.gz')
LIF_SUMMARY = os.path.join(NEB, 'diffusion_summary_LiF.json')
DOPED_CDTE = os.path.join(HERE, 'reference', 'doped', 'CdTe_LZ_extract.json')
DASP_CDTE = os.path.join(HERE, 'reference', 'dasp', 'CdTe_example')


@pytest.fixture(scope='module')
def cdte():
    return load_extract(DOPED_CDTE)


def _hop(path):
    hops = read.read_neb(path)['hops']
    assert len(hops) == 1
    return hops[0]


# --------------------------------------------------------------------------
# reading
# --------------------------------------------------------------------------

def test_atomate2_job_document():
    with open(CU_JOB, encoding='utf-8') as handle:
        output = json.load(handle)['output']
    hop = _hop(CU_JOB)
    assert hop['document_class'] == 'emmet NebResult'
    assert hop['forward_barrier_eV'] == pytest.approx(output['forward_barrier'])
    assert hop['reverse_barrier_eV'] == pytest.approx(output['reverse_barrier'])
    assert 'spline' in hop['barrier_origin']
    assert hop['energies_eV'] == pytest.approx(output['energies'])
    assert hop['highest_image_forward_eV'] == pytest.approx(max(output['energies']) - output['energies'][0])
    # a nearest-neighbour Cu jump: a / sqrt(2) = 2.55 A, relaxed a little toward the vacancy
    assert hop['moving_element'] == 'Cu' and hop['moving_distance_A'] == pytest.approx(2.53, abs=0.03)
    assert hop['supercell_composition'] == {'Cu': 31}
    assert hop['structure_charge'] is None
    assert 0.6 < read.hop_barrier(hop) < 0.9                # EMT vacancy migration in Cu


def test_jobstore_list_and_dict_of_documents(tmp_path):
    with open(CU_JOB, encoding='utf-8') as handle:
        document = json.load(handle)
    path = tmp_path / 'store.json'
    path.write_text(json.dumps([document, {'neb run 2': document['output']}]))
    hops = read.read_neb(str(path))['hops']
    assert len(hops) == 2 and len({h['hop_id'] for h in hops}) == 2
    assert hops[1]['label'] == '[1] neb run 2'


def test_nebanalysis_uses_highest_image():
    job = _hop(CU_JOB)
    hop = _hop(CU_ANALYSIS)
    assert hop['forward_barrier_eV'] is None and 'highest image' in hop['barrier_origin']
    assert read.hop_barriers(hop) == pytest.approx((job['highest_image_forward_eV'], job['highest_image_reverse_eV']))
    assert hop['moving_distance_A'] == pytest.approx(job['moving_distance_A'])


def test_vasp_task_document_charge():
    hop = _hop(CDTE_VACANCY)
    assert hop['document_class'] == 'emmet NebTaskDoc'
    assert hop['structure_charge'] == -2
    assert hop['forward_barrier_eV'] == pytest.approx(1.35, abs=1e-9)
    assert hop['moving_element'] == 'Cd' and hop['moving_distance_A'] == pytest.approx(6.48 / np.sqrt(2), rel=1e-6)
    assert hop['tags'] == ['CdTe', 'V_Cd', 'q=-2']


def test_intermediate_images_give_no_barrier():
    hop = _hop(CDTE_IMAGES_ONLY)
    assert hop['energies_include_endpoints'] is False
    assert read.hop_barrier(hop) is None
    assert any('intermediate images only' in note for note in hop['notes'])


def test_pathway_hop_is_asymmetric():
    hop = _hop(CDTE_INTERSTITIAL)
    assert hop['label'] == 'hop 0+1' and hop['tool'] == 'atomate2 ApproxNEB'
    assert hop['forward_barrier_eV'] == pytest.approx(0.745, abs=1e-6)
    assert hop['reverse_barrier_eV'] == pytest.approx(0.495, abs=1e-6)
    assert read.hop_barrier(hop) == pytest.approx(0.745, abs=1e-6)
    assert read.hop_barrier(hop, 'reverse') == pytest.approx(0.495, abs=1e-6)
    # the spline of emmet overshoots the highest image of the made-up path a little
    assert read.hop_barrier(hop, 'max', 'highest_image') == pytest.approx(0.7108, abs=1e-4)
    assert hop['moving_distance_A'] == pytest.approx(6.48 * np.sqrt(3) / 4, rel=1e-6)


@pytest.mark.parametrize('path', [LIF_GRAPH, LIF_SUMMARY])
def test_migration_graph(path):
    hop = _hop(path)
    assert hop['moving_element'] == 'Li'
    assert hop['hop_distance_A'] == pytest.approx(4.03 / np.sqrt(2), rel=1e-6)
    assert read.hop_barrier(hop) == pytest.approx(0.71)
    assert 'key "barrier"' in hop['barrier_origin']
    assert hop['element_changes'] == {'Li': 1}


def test_migration_graph_cost_is_not_a_barrier(tmp_path):
    with open(LIF_SUMMARY, encoding='utf-8') as handle:
        summary = json.load(handle)
    for item in summary['unique_hops']:
        item.pop('barrier')
        item['cost'] = item['hop_distance']
    path = tmp_path / 'summary.json'
    path.write_text(json.dumps(summary))
    hop = _hop(str(path))
    assert read.hop_barrier(hop) is None and 'not read as a barrier' in hop['notes'][0]


def test_not_an_neb_file(tmp_path):
    path = tmp_path / 'other.json'
    path.write_text('{"a": 1}')
    with pytest.raises(ValueError, match='no NEB result'):
        read.read_neb(str(path))


def test_extract_round_trip(tmp_path):
    extract = read.merge_neb_extracts([read.read_neb(CU_JOB), read.read_neb(CDTE_VACANCY), read.read_neb(CU_JOB)])
    assert len(extract['hops']) == 2
    path = tmp_path / 'neb_extract.json'
    read.save_neb_extract(str(path), extract)
    assert read.load_neb_extract(str(path)) == json.loads(json.dumps(extract))


# --------------------------------------------------------------------------
# matching and Em
# --------------------------------------------------------------------------

def test_element_changes():
    # an elemental host: 31 Cu atoms read as a vacancy in 32 or an interstitial in 30, so the user chooses
    assert [c for c, _o in match.element_change_options(_hop(CU_JOB), 'Cu')] == [{'Cu': 1}, {'Cu': -1}]
    changes, reason = match.hop_element_changes(_hop(CU_JOB), 'Cu')
    assert changes is None and reason == 'reads as Cu+1 or Cu-1 (choose the defect)'
    # 31 Cd + 32 Te: Cd -1 against 32 units or Te +1 against 31; the moving atom is Cd, so a Cd vacancy
    changes, origin = match.hop_element_changes(_hop(CDTE_VACANCY), 'CdTe')
    assert changes == {'Cd': -1} and '32 CdTe' in origin
    assert match.hop_element_changes(_hop(CDTE_INTERSTITIAL), 'CdTe')[0] == {'Cd': 1}
    assert match.hop_element_changes(_hop(LIF_SUMMARY), 'LiF')[0] == {'Li': 1}
    assert match.hop_element_changes(_hop(CU_JOB), 'Cl2Zn')[0] is None


def test_vacancy_hop_assigned_and_built(cdte):
    recipe = convert.default_recipe(cdte)
    neb = read.read_neb(CDTE_VACANCY)
    assert match.candidates(cdte, recipe, neb['hops'][0]) == ['V_{Cd}']
    recipe, log = match.with_migration(cdte, recipe, neb)
    assert 'V_{Cd} charge -2' in log[0] and 'D0 is still 0' in log[-1]
    assert recipe['migration']['assignments'] == [{'hop_id': neb['hops'][0]['hop_id'], 'defect': 'V_{Cd}',
                                                   'charges': [-2], 'direction': 'max'}]
    charges = recipe['defects']['V_{Cd}']['charges']
    assert recipe['defects']['V_{Cd}']['Em_eV'] == pytest.approx([1.35 if q == -2 else 0.0 for q in charges])
    assert match.hop_status(cdte, recipe, neb, neb['hops'][0]) == ''
    recipe['defects']['V_{Cd}']['D0_cm2_s'] = 1e-3
    db, _material, _log = convert.build(cdte, recipe)
    k = db.cs_names.index('V_{Cd}^{-2}')
    assert db.cs_Emigration[k] == pytest.approx(1.35) and db.cs_Do[k] == 1e-3
    assert db.cs_Emigration[db.cs_names.index('V_{Cd}^{0}')] == 0.0


def test_interstitial_hop_waits_then_two_sites(cdte):
    recipe = convert.default_recipe(cdte)
    neb = read.read_neb(CDTE_INTERSTITIAL)
    hop = neb['hops'][0]
    names = match.candidates(cdte, recipe, hop)
    assert sorted(names) == ['Cd_{i,Cd}', 'Cd_{i,Te}']
    recipe, log = match.with_migration(cdte, recipe, neb)
    assert log == [] and recipe['migration']['assignments'] == []
    assert match.hop_status(cdte, recipe, neb, hop).startswith('choose the defect: ')
    match.set_assignments(recipe, hop['hop_id'], [(name, [2, 1], 'max') for name in names])
    match.apply_migration(recipe, neb)
    for name in names:
        Em = dict(zip(recipe['defects'][name]['charges'], np.atleast_1d(recipe['defects'][name]['Em_eV'])))
        assert Em[2] == pytest.approx(0.745, abs=1e-6) and Em[1] == pytest.approx(0.745, abs=1e-6) and Em[0] == 0
    match.set_assignments(recipe, hop['hop_id'], [('Cd_{i,Te}', [2], 'forward'), ('Cd_{i,Cd}', [2], 'reverse')])
    match.set_barrier_source(recipe, 'highest_image')
    match.apply_migration(recipe, neb)
    Em = dict(zip(recipe['defects']['Cd_{i,Cd}']['charges'], recipe['defects']['Cd_{i,Cd}']['Em_eV']))
    assert Em[2] == pytest.approx(0.7108 - 0.25, abs=1e-4)


def test_highest_hop_of_a_charge_state_and_hand_edits(cdte):
    recipe = convert.default_recipe(cdte)
    neb = read.merge_neb_extracts([read.read_neb(CDTE_VACANCY), read.read_neb(CU_JOB)])
    vacancy, copper = (h['hop_id'] for h in neb['hops'])
    match.set_assignments(recipe, vacancy, [('V_{Cd}', [-2, -1], 'max')])
    match.set_assignments(recipe, copper, [('V_{Cd}', [-1], 'max')])          # any second hop, lower barrier
    match.apply_migration(recipe, neb)
    values = match.em_from_neb(recipe, neb)
    assert values[('V_{Cd}', -1)][0] == pytest.approx(1.35) and values[('V_{Cd}', -1)][1] == [vacancy, copper]
    assert match.hand_edited(recipe, neb) == []
    recipe['defects']['V_{Cd}']['Em_eV'] = 1.0
    assert sorted(match.hand_edited(recipe, neb)) == [('V_{Cd}', -2), ('V_{Cd}', -1)]
    with pytest.raises(ValueError):
        match.set_assignments(recipe, vacancy, [('V_{Cd}', [-2], 'sideways')])


def test_charge_not_kept_is_reported(cdte):
    recipe = convert.default_recipe(cdte)
    neb = read.read_neb(CDTE_VACANCY)
    recipe['defects']['V_{Cd}']['charges'] = [0, -1]
    recipe, _log = match.with_migration(cdte, recipe, neb)
    hop = neb['hops'][0]
    assert recipe['migration']['assignments'] == []
    assert match.hop_status(cdte, recipe, neb, hop) == 'choose the charge states of V_{Cd}'
    match.set_assignments(recipe, hop['hop_id'], [('V_{Cd}', [-2], 'max')])
    assert match.hop_status(cdte, recipe, neb, hop) == 'charge -2 is not kept for V_{Cd}'
    assert match.em_from_neb(recipe, neb) == {}


def test_command_line(tmp_path):
    out = tmp_path / 'hops.json'
    result = subprocess.run([sys.executable, '-m', 'pykroger.neb_import', CDTE_VACANCY, LIF_SUMMARY, '--host', 'CdTe',
                             '--extract', str(out)], capture_output=True, text=True, check=True,
                            env=dict(os.environ, PYTHONPATH=os.path.join(HERE, '..', 'src')))
    assert "element changes {'Cd': -1}" in result.stdout and 'wrote' in result.stdout
    assert len(read.load_neb_extract(str(out))['hops']) == 2


# --------------------------------------------------------------------------
# windows
# --------------------------------------------------------------------------

@pytest.mark.gui
def test_doped_window_migration_tab(tmp_path):
    import pykroger.gui.widgets as widgets
    widgets.TESTING = True
    from pykroger.gui.doped_window import DopedWindow
    window = DopedWindow(DOPED_CDTE)
    try:
        assert window.notebook.tab(window.tabs['migration'], 'text') == '4 Migration (NEB)'
        log = window.load_neb(CDTE_VACANCY)
        assert any('V_{Cd} charge -2' in line for line in log)
        log = window.load_neb(CDTE_INTERSTITIAL)
        assert len(window.hop_tree.get_children()) == 2
        needs = [text for tab, text in window.missing_items() if tab == 'migration']
        assert len(needs) == 1 and 'choose the defect' in needs[0]
        window.hop_tree.selection_set('1')
        window._show_hop()
        fields = window.hop_fields
        assert set(fields['names'][:2]) == {'Cd_{i,Cd}', 'Cd_{i,Te}'}
        fields['listbox'].selection_set(0)
        fields['charges'].variable.set('[2 5]')
        assert not window.apply_hop() and 'keeps the charge states' in window.messages[-1][1]
        fields = window.hop_fields
        fields['listbox'].selection_set(0)
        fields['listbox'].selection_set(1)
        fields['charges'].variable.set('[2]')
        assert window.apply_hop()
        assert not [t for tab, t in window.missing_items() if tab == 'migration']
        window.unit_tree.selection_set('v_Cd')
        window._show_unit()
        window.defect_fields['D0_cm2_s'].set(1e-3)
        assert window.apply_unit()
        for field, value in (('vibent_T0', 200), ('carrier_mu300', [1000, 80])):
            window.material_fields[field].set(value)
            window._material_changed(field)
        paths = window.save(str(tmp_path), 'CdTe')
        assert any(p.endswith('CdTe_neb_extract.json') for p in paths)
        db = window.db
        assert db.cs_Emigration[db.cs_names.index('V_{Cd}^{-2}')] == pytest.approx(1.35)
        assert db.cs_Emigration[db.cs_names.index('Cd_{i,Te}^{+2}')] == pytest.approx(0.745, abs=1e-6)
        reopened = DopedWindow(paths[-1])
        try:
            assert len(reopened.neb_extract['hops']) == 2
            assert len(reopened.recipe['migration']['assignments']) == 3
            assert len(reopened.hop_tree.get_children()) == 2
            reopened.set_barrier_source('highest_image')
            Em = dict(zip(reopened.recipe['defects']['Cd_{i,Te}']['charges'],
                          np.atleast_1d(reopened.recipe['defects']['Cd_{i,Te}']['Em_eV'])))
            assert Em[2] == pytest.approx(0.7108, abs=1e-4)
        finally:
            reopened.close()
    finally:
        window.close()


@pytest.mark.gui
def test_dasp_window_migration_tab(tmp_path):
    import pykroger.gui.widgets as widgets
    widgets.TESTING = True
    from pykroger.gui.dasp_window import DaspWindow
    window = DaspWindow(DASP_CDTE)
    try:
        assert window.notebook.tab(window.tabs['migration'], 'text') == '5 Migration (NEB)'
        log = window.load_neb(CDTE_VACANCY)
        assert any('V_{Cd} charge -2' in line for line in log)
        charges = window.recipe['defects']['V_{Cd}']['charges']
        assert window.recipe['defects']['V_{Cd}']['Em_eV'] == pytest.approx([1.35 if q == -2 else 0 for q in charges])
        path = window.save_recipe(str(tmp_path / 'CdTe_dasp_recipe.json'))
        reopened = DaspWindow(path)
        try:
            assert reopened.neb_extract is not None and reopened.recipe['migration']['assignments']
        finally:
            reopened.close()
    finally:
        window.close()


@pytest.mark.gui
def test_defect_program_window_migration_tab(tmp_path):
    import pykroger.gui.widgets as widgets
    widgets.TESTING = True
    from pykroger.gui.defect_import_window import DefectImportWindow
    fermi = os.path.join(HERE, 'reference', 'defect_programs', 'sc_fermi', 'input-fermi.dat')
    window = DefectImportWindow(fermi, program='sc_fermi', options={'formula': 'CdTe'})
    try:
        titles = [window.notebook.tab(t, 'text') for t in window.notebook.tabs()]
        assert any(t.endswith('Migration (NEB)') for t in titles)
        assert window.extract is not None
        log = window.load_neb(CDTE_VACANCY)
        assert len(window.hop_tree.get_children()) == 1
        assert any('V_{Cd} charge -2' in line for line in log)
        path = window.save_recipe(str(tmp_path / 'recipe.json'))
        reopened = DefectImportWindow(path)
        try:
            assert reopened.neb_extract is not None
            assert copy.deepcopy(reopened.recipe['migration']) == window.recipe['migration']
        finally:
            reopened.close()
    finally:
        window.close()
