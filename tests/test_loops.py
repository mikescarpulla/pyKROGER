"""Ports of the KROGER examples E13 (Ga2O3 pO2 x Sn loop) and E14 (CdTe stoichiometry loop)."""

import os

import numpy as np
import pytest

from conftest import needs_G_Ga2O3
from pykroger import EQ
from pykroger.io import load_json
from pykroger.loops import defect_groups_from_patterns, loop_calculation, loop_export, loop_extract
from pykroger.materials import cdte, ga2o3


@needs_G_Ga2O3
def test_E13_loop_ga2o3_pO2_and_Sn(tmp_path):
    conditions, defects = ga2o3.default_conditions(np.arange(1500, 999, -100))
    iSn = list(defects.element_names).index('Sn')
    conditions.fixed_conc_flag[iSn] = 1
    conditions.num_fixed_elements = 1
    conditions.indices_of_fixed_elements = [iSn]
    conditions.fixed_conc_values[iSn] = 3e18
    conditions.search_method_flag = 'Newton'
    loop_variables = [dict(name='pO2', units='atm', values=np.logspace(-8, 0, 5), apply=ga2o3.set_pO2),
                      dict(name='Sn total', units='cm^-3', values=[3e17, 3e18], field='fixed_conc_values', index=iSn)]
    options = dict(grouping=defect_groups_from_patterns(defects, ['V_Ga', 'V_Ga-V_O', 'V_O'],
                                                        [r'^V_\{Ga[^-]*$', r'^V_\{Ga.*-.*V_\{O', r'^V_\{O[^-]*$']),
                   fullquench_flag='On', save_file=str(tmp_path / 'loop.json'), quiet_flag='On')
    results = loop_calculation(conditions, defects, loop_variables, options)
    num_T = conditions.T_equilibrium.size
    assert results.equilibrium.cs.shape == (num_T, defects.num_cs, 5, 2)
    assert results.fullquench.groups.shape == (num_T, 3, 5, 2)
    assert np.all(results.ok)
    direct_conditions = ga2o3.set_pO2(conditions.copy(), defects, loop_variables[0]['values'][2])
    direct_conditions.fixed_conc_values[iSn] = 3e18
    direct = EQ(direct_conditions, defects)
    from_loop = results.equilibrium.defects[:, :, 2, 1]
    assert np.max(np.abs(from_loop - direct.defects) / np.maximum(direct.defects, 1e-300)) < 1e-10
    Sn_totals = results.equilibrium.elements[:, iSn, :, :]
    assert np.max(np.abs(Sn_totals / np.array([3e17, 3e18])[None, None, :] - 1)) < 1e-8
    curve = loop_extract(results, 'equilibrium', 'groups', 'V_Ga', 1, [0, 0, 1])
    surface = loop_extract(results, 'equilibrium', 'groups', 'V_Ga', [1, 0], [0, 0, 1])
    assert surface.data.shape[:2] == (5, num_T)
    assert np.max(np.abs(curve.data[:, 0] - surface.data[:, 0, 0])) == 0
    text_file = str(tmp_path / 'curve.txt')
    loop_export(curve, text_file)
    back = np.array([[float(v) for v in line.split('\t')] for line in open(text_file).read().splitlines()
                     if line and not line.startswith('%')])
    assert np.max(np.abs(back[:, 1] - curve.data[:, 0]) / curve.data[:, 0]) < 1e-7
    loop_export(surface, str(tmp_path / 'surface.json'))
    assert np.array_equal(load_json(str(tmp_path / 'surface.json')).data, surface.data)
    saved = load_json(options['save_file'])
    assert np.array_equal(saved.equilibrium.cs, results.equilibrium.cs)


def test_E14_loop_cdte_stoichiometry(tmp_path):
    conditions, defects = cdte.default_conditions([1173, 1073])
    values = 0.5 + np.linspace(-0.2e-4, 2e-4, 23)
    loop_variables = [dict(name='x_Te', units='[Te]/([Te]+[Cd])', values=values, apply=cdte.set_stoichiometry)]
    results = loop_calculation(conditions, defects, loop_variables,
                               dict(fullquench_flag='On', save_file=str(tmp_path / 'loop.mat'), quiet_flag='On'))
    assert np.all(results.ok)
    names = results.item_names.elements
    Cd = results.equilibrium.elements[:, names.index('Cd'), :]
    Te = results.equilibrium.elements[:, names.index('Te'), :]
    assert np.max(np.abs(Te / (Te + Cd) - values[None, :])) < 1e-12
    V_Cd = loop_extract(results, 'equilibrium', 'defects', 'V_{Cd}', 1, [0, 0]).data[:, 0]
    V_Te = loop_extract(results, 'equilibrium', 'defects', 'V_{Te}', 1, [0, 0]).data[:, 0]
    EF = loop_extract(results, 'equilibrium', 'carriers', 'EF', 1, [0, 0]).data[:, 0]
    assert np.all(np.diff(V_Cd) > 0)
    assert np.all(np.diff(V_Te) < 0)
    assert EF[-1] < EF[0]
    reference = EQ(conditions, defects)
    iCd, iTe = names.index('Cd'), names.index('Te')
    x_Te_rich = reference.element_totals[:, iTe] / (reference.element_totals[:, iTe] + reference.element_totals[:, iCd])
    assert np.all((x_Te_rich > values[0]) & (x_Te_rich < values[-1]))
    assert os.path.exists(tmp_path / 'loop.mat')


def test_outputs_write_files(tmp_path):
    from pykroger import FQ
    from pykroger.outputs import plot_outputs, save_equilibrium_outputs, save_fullquench_outputs, save_names
    import matplotlib
    matplotlib.use('Agg')
    conditions, defects = cdte.default_conditions([1173, 1073, 973])
    save_names(conditions, 'run', str(tmp_path))
    conditions.save_files_flag = 'All'
    a = EQ(conditions, defects)
    f = FQ(a, conditions, defects)
    save_equilibrium_outputs(a, conditions, defects)
    save_fullquench_outputs(f, a, conditions, defects)
    conditions.EgRef = 1.5
    figures = plot_outputs(a, f, conditions, defects)
    assert len(figures) == 6
    written = sorted(os.listdir(tmp_path))
    assert 'run_equilib_dark_sol_all_defects' in written and 'run_fullquench_dark_sol.json' in written
    header = open(tmp_path / 'run_equilib_dark_sol_all_chargestates').readline().rstrip('\r\n').split('\t')
    assert header[0] == 'T_equilibrium (K)' and header[-1] == defects.cs_names[-1]
