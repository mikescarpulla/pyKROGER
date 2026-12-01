"""The KROGER windows (stage 4).  The expression reader, the data sets and
plot_extracted run headless; the windows are driven through their callbacks
with `pytest --rungui` (needs tkinter and a display, e.g. xvfb-run on Linux)."""

import contextlib
import io
import os
import warnings

import numpy as np
import pytest

from conftest import have_G
from pykroger.gui.values import evaluate, gui_values, times_text, values_text
from pykroger.struct import Struct

warnings.simplefilter('ignore')


def test_gui_values_reads_matlab_expressions():
    assert np.array_equal(evaluate('2100:-200:500'), np.arange(2100, 499, -200))
    assert np.allclose(evaluate('logspace(-8, 0, 5)'), np.logspace(-8, 0, 5))
    assert np.allclose(evaluate('0.5 + (-2:2)*1e-5'), 0.5 + np.arange(-2, 3) * 1e-5)
    assert np.array_equal(evaluate('[1 -2]'), [1, -2])
    assert np.array_equal(evaluate('[1 - 2]'), [-1])
    assert np.array_equal(evaluate('[1e16, 1e17; 1e18]'), [1e16, 1e17, 1e18])
    assert np.array_equal(evaluate('[1:3 5]'), [1, 2, 3, 5])
    assert evaluate('-2^2')[0] == -4 and evaluate('2^-1')[0] == 0.5
    assert np.allclose(evaluate('10.^(1:3)'), [10, 100, 1000])
    assert np.array_equal(evaluate('3*[1 1]'), [3, 3])
    assert gui_values('', 'x', 'optional').size == 0
    assert gui_values('[]', 'x', 'optional').size == 0
    with pytest.raises(ValueError, match='Did you mean 2100:-100:500'):
        gui_values('2100:100:500', 'Temperatures (K)')
    with pytest.raises(ValueError, match='counts up in steps of 1'):
        gui_values('2100:500', 'Temperatures (K)')
    with pytest.raises(ValueError, match='needs one number'):
        gui_values('[1 2]', 'Quench T (K)', 'one')
    with pytest.raises(ValueError, match='cannot read'):
        gui_values('abc', 'Nd')
    with pytest.raises(ValueError, match='not finite'):
        gui_values('1/0', 'Nd')
    assert values_text(np.arange(2100, 499, -200)) == '2100:-200:500'
    assert times_text(np.logspace(-6, 3, 19)) == 'logspace(-6, 3, 19)'
    assert np.allclose(evaluate(times_text(np.logspace(-6, 3, 19))), np.logspace(-6, 3, 19))


def _extracted(data, axes, items, separate=True, **extra):
    extracted = Struct(data=np.asarray(data, dtype=float), axis_names=[a[0] for a in axes], axis_units=[a[1] for a in axes],
                       axis_values=[np.asarray(a[2], dtype=float) for a in axes], fixed_names=['T'], fixed_values=[300.0],
                       separate_items=separate, label='test', units='cm^-3', **extra)
    extracted['items'] = list(items)
    return extracted


def test_plot_extracted_draws_every_kind_of_data_set():
    import matplotlib
    matplotlib.use('Agg', force=True)
    from matplotlib.figure import Figure

    from pykroger.gui.plot_extracted import plot_extracted
    figure = Figure()
    x = np.linspace(1, 10, 5)
    # a value, curves (one negative everywhere, one with zeros), an equilibrium partner, a histogram, surfaces
    axes = plot_extracted(figure, _extracted([[3.5]], [], ['a']), {})
    assert '3.5' in axes.texts[0].get_text()
    data = np.column_stack([x, -x, np.where(x > 5, x, 0), x * 2])
    axes = plot_extracted(figure, _extracted(data, [('x', 'K', x)], ['a', 'b', 'c', 'a (ambient equilibrium)']),
                          {'log_data': True, 'reverse_x': True})
    labels = [t.get_text() for t in axes.get_legend().get_texts()]
    assert labels[1].endswith('(negative: magnitude shown)') and axes.get_lines()[3].get_linestyle() == '--'
    assert np.array_equal(axes.get_lines()[3].get_color(), axes.get_lines()[0].get_color())
    assert axes.xaxis_inverted() and axes.get_yscale() == 'log'
    hist = _extracted(x, [('radius', 'nm', x)], ['p'], separate=False, bin_lower=x - 0.5, bin_upper=x + 0.5)
    axes = plot_extracted(figure, hist, {'log_data': True})
    assert len(axes.get_lines()[0].get_xdata()) == 2 * x.size
    surface = np.random.default_rng(0).uniform(1, 10, (5, 3, 2))
    axes = plot_extracted(figure, _extracted(surface, [('x', '', x), ('y', '', [1, 2, 3])], ['a', 'b']), {'log_data': True})
    assert axes.name == '3d'
    axes = plot_extracted(figure, _extracted(np.zeros((5, 1)), [('x', 'K', x)], ['zero']), {'log_data': True})
    assert any('nothing to draw' in t.get_text() for t in axes.texts)


def test_data_sets_of_a_kinetic_run_and_a_D3RP1D_run():
    from pykroger.d3rp import D3RP1D
    from pykroger.d3rp.common import set_solver_defaults
    from pykroger.gui import data
    from pykroger.kinetics import SQ
    from pykroger.materials import cdte
    with contextlib.redirect_stdout(io.StringIO()):
        conditions, defects, rxns, precips = cdte.kinetic_setup(True)
    precips = data.size_grid(precips, [10, 1e5, 1.5])
    run = conditions.copy()
    run.SQ_time = [0, 20]
    run.SQ_T = [900, 700]
    run.SQ_t_out = np.linspace(0, 20, 5)
    run.ambient_mu_function = 'D3RP_constant_ambient_mu'
    run.SQ_ambient = np.array([-0.9, 0])
    run.SQ_slab_thickness = 0.01
    run.SQ_k2_extra = 0
    run.fixed_element_names = []
    run.fixed_element_concs = []
    run.SQ_init_precips = data.seed_cells(defects, run, rxns, precips, 900, 1e12, 100)
    sol = SQ(run, defects, rxns, precips)
    for quantity in range(7):
        if quantity == 3:
            continue
        items = data.kinetic_quantity_items(sol, quantity)
        extracted = data.curves(sol, quantity, [0], 0, quantity <= 2)
        assert extracted.data.shape[0] == len(sol.t) and items
    rows = data.kinetic_element_rows(sol)
    assert [sol.element_names[k] for k in rows] == data.kinetic_quantity_items(sol, 3)
    extracted = data.histogram(sol.precips_size_grid, np.asarray(sol.z)[:, -1], 0, 0, 2, ['t'], [20])
    assert extracted.bin_lower.size == extracted.data.size
    sources = data.generation_sources([['frenkel', 'V_{Cd}^{-2} + Cd_{i,Cd}^{+2}', '', 1e10, 0, 5], ['', '', '', 0, 0, 0]])
    assert len(sources) == 1 and sources[0].species == ['V_{Cd}^{-2}', 'Cd_{i,Cd}^{+2}'] and np.array_equal(sources[0].time, [0, 5])
    assert data.optical_transitions([['a', 'b'], ['', '']])[0].occupied == 'a'

    anneal = conditions.copy()
    set_solver_defaults(anneal)
    anneal.solver.verbose = 0
    anneal.update(T_anneal=900, init_mode='fullquench', T_init=1173, ambient_mu_function='D3RP_constant_ambient_mu',
                  ambient_init=[-0.9, 0], ambient_left=[-0.9, 0], ambient_right=[-0.9, 0], fixed_element_names=[],
                  fixed_element_concs=[], thickness_um=2, mesh_h0_nm=1, mesh_ratio=1.3, mesh_hmax_um=0.5, symmetry_flag='On',
                  EFs_ref='bulk', EFs_left_eV=0, EFs_right_eV=0, surface_exchange_flag='Dirichlet', surface_velocity_cm_s=1,
                  surface_growth_flag='Off', t_out=np.logspace(-6, -3, 4))
    with contextlib.redirect_stdout(io.StringIO()):
        result = D3RP1D(anneal, defects, rxns, precips)
    names = list(defects.element_names)
    for quantity in range(11):
        items = data.d3rp_quantity_items(result, names, quantity)
        if quantity == 7:
            extracted = data.size_distribution(result, 0, 3, 1.0, 1, 0)
        elif quantity >= 8:
            extracted = data.time_series(result, names, quantity, [0], 0.5)
        else:
            extracted = data.profiles(result, names, quantity, list(range(min(2, len(items)))), 2)
        assert np.all(np.isfinite(extracted.data[extracted.data != 0])) and items


# ---------------------------------------------------------------- the windows

@pytest.fixture(scope='module')
def tk_root():
    tkinter = pytest.importorskip('tkinter')
    try:
        root = tkinter.Tk()
    except tkinter.TclError:
        pytest.skip('no display')
    root.withdraw()
    from pykroger.gui import widgets
    widgets.TESTING = True
    yield root
    widgets.TESTING = False
    root.destroy()


def _quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def _set(field, text):
    from pykroger.gui.widgets import set_text
    set_text(field, text)


@pytest.mark.gui
def test_main_window_problem_save_open_and_workspace(tk_root, tmp_path):
    from pykroger.gui import workspace
    from pykroger.gui.main_window import MainWindow
    window = MainWindow(tk_root)
    window.material_menu.set('CdTe')
    window.on_material()
    assert window.database_menu.get() == 'CdTe_Intuon_natives.json'
    _quiet(window.on_load_problem)
    assert window.defects.num_defects == len(window.defect_list.items) == len(window.defect_list.selected())
    _set(window.pattern_edit, '^Te')
    window.on_remove_matching()
    excluded = window.excluded_names()
    assert excluded and all(name.startswith('Te') for name in excluded)
    conditions, settings = window.current_problem()
    for name in excluded:
        k = list(window.defects.defect_names).index(name)
        assert conditions.fixed_defects[k] == 1 and conditions.fixed_defects_concentrations[k] == 0
    path = str(tmp_path / 'problem.json')
    window.on_save_problem(path)
    window.on_select_all()
    window.on_load_saved_problem(path)
    assert window.excluded_names() == excluded and window.material_menu.get() == 'CdTe'
    window.on_to_workspace()
    assert workspace['defects'] is window.defects
    window.on_from_workspace()
    assert window.is_workspace() and window.excluded_names() == excluded
    window.material_menu.set('CdTe')
    window.on_material()
    _set(window.temperature_edit, '2100:100:500')
    window.on_load_problem()
    assert 'Did you mean' in window.status_text.cget('text')
    window.close()


@pytest.mark.gui
def test_equilibrium_window_and_loop_viewer(tk_root, tmp_path):
    from pykroger.gui.equilibrium_window import EquilibriumWindow
    from pykroger.gui.main_window import MainWindow
    main = MainWindow(tk_root)
    main.material_menu.set('CdTe')
    main.on_material()
    _set(main.temperature_edit, '1173:-100:773')
    _quiet(main.on_load_problem)
    window = main.on_calculation(1)
    assert isinstance(window, EquilibriumWindow)
    _set(window.file_row.edit, str(tmp_path / 'eq.json'))
    _quiet(window.on_run)
    assert window.status_text.cget('text').startswith('Done'), window.status_text.cget('text')
    viewer = window.viewer
    assert viewer.results.T.size == 5 and set(viewer.stage_menu.cget('values')) == {'equilibrium', 'fullquench'}
    viewer.stage_menu.set('fullquench')
    viewer.on_table_change()
    viewer.table_menu.set('defects')
    viewer.on_table_change()
    viewer.on_plot()
    assert viewer.extracted.data.shape == (5, len(viewer.item_list.selected()))
    viewer.on_save('.txt', str(tmp_path / 'curve.txt'))
    viewer.on_save('.json', str(tmp_path / 'curve.json'))
    assert os.path.getsize(tmp_path / 'curve.txt') > 0
    main.close()
    window.close()
    viewer.close()


@pytest.mark.gui
def test_sweep_window_two_variables_and_surface(tk_root, tmp_path):
    from pykroger.gui.main_window import MainWindow
    main = MainWindow(tk_root)
    main.material_menu.set('CdTe')
    main.on_material()
    _quiet(main.on_load_problem)
    sweep = main.on_calculation(2)
    assert sweep.rows[0].kind.get() == '[Te]/([Te]+[Cd])'
    _set(sweep.rows[0].values, '0.5 + (-1:1)*1e-5')
    sweep.rows[1].kind.set('donor density Nd')
    sweep.on_kind(1)
    _set(sweep.rows[1].values, '[1e15 1e17]')
    sweep.fullquench_var.set(0)
    _set(sweep.file_row.edit, str(tmp_path / 'sweep.json'))
    _quiet(sweep.on_run)
    viewer = sweep.viewer
    assert viewer.results.equilibrium.cs.shape[2:] == (3, 2)
    assert viewer.dimension_rows[1].role.get() == 'x axis'
    viewer.dimension_rows[2].role.set('y axis')
    viewer.on_plot()
    assert viewer.extracted.data.shape[:2] == (3, 2) and viewer.plot.figure.axes[0].name == '3d'
    viewer.dimension_rows[2].role.set('held at')
    viewer.dimension_rows[2].value.set(viewer.dimension_rows[2].value.cget('values')[1])
    viewer.sum_var.set(1)
    viewer.on_plot()
    assert viewer.extracted.data.shape == (3, 1)
    viewer.dimension_rows[0].role.set('x axis')
    viewer.on_plot()
    assert any(kind == 'error' for kind, _ in viewer.messages)
    main.close()
    sweep.close()
    viewer.close()


@pytest.mark.gui
@pytest.mark.skipif(not have_G('Ga2O3_ls', 'O2_gv', 'Ga_ls'), reason='G functions for Ga2O3 not found')
def test_settings_panel_constraints_ga2o3(tk_root, tmp_path):
    from pykroger.gui.main_window import MainWindow
    main = MainWindow(tk_root)
    _set(main.temperature_edit, '1500 1300')
    _quiet(main.on_load_problem)
    window = main.on_calculation(0)
    panel = window.panel
    panel.variable_menu.set('pO2 (atm)')
    panel.on_variable()
    _set(panel.variable_edit, '1e-2')
    names = [row[0] for row in panel.element_table.get_data()]
    k = names.index('Sn')
    panel.element_table.set_cell(k, 1, True)
    panel.element_table.set_cell(k, 2, 1e18)
    conditions, description = panel.apply(window.conditions, window.defects)
    assert 'pO2 = 0.01' in description and '[Sn] = 1e+18' in description
    assert conditions.fixed_conc_flag[list(window.defects.element_names).index('Sn')] == 1
    _set(window.file_row.edit, str(tmp_path / 'sn.json'))
    _quiet(window.on_run)
    viewer = window.viewer
    Sn = list(viewer.results.item_names.elements).index('Sn')
    assert np.allclose(viewer.results.equilibrium.elements[:, Sn], 1e18, rtol=1e-6)
    main.close()
    window.close()
    viewer.close()


@pytest.mark.gui
def test_kinetics_windows_SQ_with_precipitates_and_DK(tk_root, tmp_path):
    from pykroger.gui.main_window import MainWindow
    from pykroger.gui.open_results import open_results
    main = MainWindow(tk_root)
    main.material_menu.set('CdTe')
    main.on_material()
    _quiet(main.on_load_problem)
    sq = _quiet(main.on_calculation, 3)
    assert sq.precips_var.get() == 1 and sq.kinetic_defects is not None
    _set(sq.time_edit, '[0 20]')
    _set(sq.temperature_edit, '[900 700]')
    _set(sq.output_edit, '6')
    _set(sq.slab_edit, '0.01')
    _set(sq.grid_edit, '10 1e5 1.5')
    _set(sq.seed_density_edit, '1e12')
    _set(sq.seed_size_edit, '100')
    _set(sq.file_edit, str(tmp_path / 'sq.json'))
    _quiet(sq.on_run)
    assert sq.status_text.cget('text').startswith('Done'), sq.status_text.cget('text')
    for quantity in range(8):
        sq.quantity_menu.set(sq.quantity_menu.cget('values')[quantity])
        sq.on_quantity()
        sq.equilibrium_var.set(int(quantity <= 2))
        sq.on_plot()
        assert sq.extracted is not None and not sq.messages, (quantity, sq.messages)
    reopened = _quiet(open_results, str(tmp_path / 'sq.json'))
    assert reopened.sol is not None and reopened.time_edit.get() == '[0 20]'
    dk = _quiet(main.on_calculation, 4)
    _set(dk.time_edit, '[0 10]')
    _set(dk.temperature_edit, '[600 600]')
    _set(dk.output_edit, '5')
    dk.precips_var.set(0)
    dk.init_menu.set('fullquench')
    dk.source_table.set_cell(0, 0, 'frenkel')
    dk.source_table.set_cell(0, 1, 'V_{Cd}^{-2} + Cd_{i,Cd}^{+2}')
    dk.source_table.set_cell(0, 3, 1e12)
    dk.source_table.set_cell(0, 5, 5)
    _set(dk.file_edit, str(tmp_path / 'dk.json'))
    _quiet(dk.on_run)
    assert dk.status_text.cget('text').startswith('Done'), dk.status_text.cget('text')
    dk.quantity_menu.set('Generation rates')
    dk.on_quantity()
    dk.on_plot()
    assert dk.extracted.label == 'generation rates' and np.max(dk.extracted.data) == pytest.approx(1e12)
    for window in (main, sq, reopened, dk):
        window.close()


@pytest.mark.gui
def test_D3RP_window_run_and_analysis(tk_root, tmp_path):
    from pykroger.gui.main_window import MainWindow
    from pykroger.gui.open_results import open_results
    main = MainWindow(tk_root)
    main.material_menu.set('CdTe')
    main.on_material()
    _quiet(main.on_load_problem)
    window = _quiet(main.on_calculation, 5)
    _set(window.anneal_edit, '900')
    _set(window.times_edit, 'logspace(-6, -3, 4)')
    _set(window.ambient_init_edit, '[-0.9 0]')
    _set(window.ambient_left_edit, '[-0.9 0]')
    _set(window.ambient_right_edit, '[-0.9 0]')
    _set(window.thickness_edit, '2')
    _set(window.ratio_edit, '1.3')
    _set(window.hmax_edit, '0.5')
    _set(window.grid_edit, '10 1e5 1.5')
    _set(window.seed_density_edit, '1e12')
    _set(window.seed_size_edit, '100')
    _set(window.file_edit, str(tmp_path / 'd3rp.json'))
    _quiet(window.on_run)
    assert window.status_text.cget('text').startswith('Done'), window.status_text.cget('text')
    for quantity in range(11):
        window.quantity_menu.set(window.quantity_menu.cget('values')[quantity])
        window.on_quantity()
        _set(window.depth_edit, '0.5')
        window.on_plot()
        assert window.extracted is not None and not window.messages, (quantity, window.messages)
    window.on_save('.txt', str(tmp_path / 'profile.txt'))
    reopened = _quiet(open_results, str(tmp_path / 'd3rp.json'))
    assert reopened.result is not None and reopened.thickness_edit.get() == '2'
    for item in (main, window, reopened):
        item.close()
