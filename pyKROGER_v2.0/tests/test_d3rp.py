"""KROGER.D3RP1D and the quasi-Fermi-level engine (stage 3): comparison with Octave
runs of the MATLAB code (tools/reference_scripts/d3rp_*.m), the database
builders, and the examples E11, E12, E19-E21."""

import contextlib
import io
import os
import runpy
import sys
import warnings

import numpy as np
import pytest
import scipy.sparse as sparse

from conftest import have_G, max_rel, reference
from pykroger.carriers import carrier_degeneracy
from pykroger.kinetics import (kinetic_network, precips_at_T, precips_attach, precips_rates, precips_rates_columns,
                               precips_setup, precips_sink_strength, precips_sink_strength_columns)

warnings.simplefilter('ignore')
EXAMPLES = os.path.join(os.path.dirname(__file__), '..', 'examples')
needs_G_D3RP = pytest.mark.skipif(not have_G('Ga2O3_ls', 'O2_gv', 'Ga_ls'), reason='G functions for Ga2O3, O2, Ga not found')


def _quiet(function, *args):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args)


def _ga2o3():
    from pykroger.d3rp import ga2o3
    conditions, defects, rxns = _quiet(ga2o3.setup)
    conditions.solver.verbose = 0
    return conditions, defects, rxns


def _cdte_precipitates(thickness_um, mesh_hmax_um, t_out):
    from pykroger.d3rp.common import set_solver_defaults
    from pykroger.materials import cdte
    conditions, defects, rxns, precips = _quiet(cdte.kinetic_setup, True)
    conditions.T_anneal = 900
    conditions.init_mode = 'fullquench'
    conditions.T_init = 1173
    conditions.ambient_mu_function = 'D3RP_constant_ambient_mu'
    conditions.ambient_init = [-0.9, 0]
    conditions.ambient_left = [-0.9, 0]
    conditions.ambient_right = [-0.9, 0]
    conditions.fixed_element_names = []
    conditions.fixed_element_concs = []
    set_solver_defaults(conditions)
    conditions.solver.verbose = 0
    conditions.thickness_um = thickness_um
    conditions.mesh_h0_nm = 1
    conditions.mesh_ratio = 1.15
    conditions.mesh_hmax_um = mesh_hmax_um
    conditions.symmetry_flag = 'On'
    conditions.EFs_ref = 'bulk'
    conditions.EFs_left_eV = 0
    conditions.EFs_right_eV = 0
    conditions.surface_exchange_flag = 'Dirichlet'
    conditions.surface_velocity_cm_s = 1
    conditions.surface_growth_flag = 'Off'
    conditions.t_out = t_out
    precips.N_explicit = 20
    precips.N_max = 1e7
    precips.bin_ratio = 1.5
    m0 = kinetic_network(defects, conditions, conditions.T_anneal, rxns)
    cells0 = precips_setup(precips, m0, defects)[0]
    seed = np.zeros(cells0.nz)
    seed[(cells0.cell_a <= 1000) & (cells0.cell_b >= 1000)] = 1e12
    conditions.precips_init_cells = seed
    conditions.precips_k2_other = 0
    return conditions, defects, rxns, precips


def _concentrations(a, b, floor=1e8):
    return max_rel(np.asarray(a)[np.abs(b) > floor], np.asarray(b)[np.abs(b) > floor])


@needs_G_D3RP
def test_d3rp_ga2o3_against_matlab():
    from pykroger.d3rp import D3RP1D
    ref = reference('d3rp_ga2o3')
    conditions, defects, rxns = _ga2o3()
    conditions.thickness_um = 10
    conditions.mesh_hmax_um = 0.5
    conditions.t_out = np.logspace(-9, 0, 10)
    sol = _quiet(D3RP1D, conditions, defects, rxns)
    assert sol.nsteps == ref.nsteps
    assert abs(sol.E_ref - ref.E_ref) < 1e-13
    assert max_rel(sol.c_bulk_init, ref.c_bulk_init) < 1e-12
    assert _concentrations(sol.prof[0].C, ref.C0) < 1e-12
    for k in (5, 8, 11):
        P = sol.prof[k - 1]
        assert np.array_equal(P.x_um, ref[f'x{k}_um'])
        # 3e-8: with the December 2026 database the largest difference (1.4e-8 at
        # t = 1 s) is one trace complex, Sn_Ga-V_O3^+ at 1e10 cm^-3, in the first
        # surface cell; the rest agree to a few 1e-12
        assert _concentrations(P.C, ref[f'C{k}']) < 3e-8
        assert _concentrations(P.Cfam, ref[f'Cfam{k}']) < 3e-8
        assert np.max(np.abs(P.psi - ref[f'psi{k}'])) < 1e-10
        assert np.max(np.abs(P.EFn - ref[f'EFn{k}'])) < 1e-10
    assert np.max(np.abs(sol.growth_L_nm - ref.growth_L_nm)) < 1e-10
    assert np.max(np.abs(sol.growth_balance_error)) < 1e-6 * np.max(np.abs(sol.areal_fam))
    assert _concentrations(sol.element_totals, ref.element_totals, 1e-3) < 1e-8


@needs_G_D3RP
def test_d3rp_ga2o3_floating_robin_mediated_against_matlab():
    from pykroger.d3rp import D3RP1D
    ref = reference('d3rp_ga2o3_asymmetric')
    conditions, defects, rxns = _ga2o3()
    conditions.thickness_um = 4
    conditions.mesh_hmax_um = 0.25
    conditions.ambient_right = 1e-3
    conditions.EFs_right_eV = 0.8
    conditions.surface_exchange_flag = 'Robin'
    conditions.surface_velocity_cm_s = 1e-2
    conditions.surface_growth_flag = 'Off'
    conditions.mediated_diffusion_flag = 'On'
    defects.cs_diffusion_mediator_name = list(defects.cs_diffusion_mediator_name)
    for k, name in enumerate(defects.cs_names):
        if name.startswith('Sn_{Ga}^'):
            defects.cs_diffusion_mediator_name[k] = 'V_{Ga2}'
            defects.cs_Do[k] = 0.1
            defects.cs_Emigration[k] = 1.0
    conditions.t_out = np.logspace(-9, -2, 8)
    sol = _quiet(D3RP1D, conditions, defects, rxns)
    assert not sol.symmetric
    assert sol.nsteps == ref.nsteps
    assert abs(sol.EFs_right - ref.EFs_right) < 1e-13
    for k in (4, 9):
        P = sol.prof[k - 1]
        # 1e-6 and 1e-8 V: with the December 2026 database (Lee et al.'s V_Ga
        # diffusivity, 20 times faster) the V_Ga in-diffusion front is at ~1 um at
        # 1e-2 s, where MATLAB and Python (same steps) differ by up to 2.6e-7 in
        # concentration and 4e-9 V in psi; elsewhere they agree to ~1e-13
        assert _concentrations(P.C, ref[f'C{k}']) < 1e-6
        assert np.max(np.abs(P.psi - ref[f'psi{k}'])) < 1e-8
    assert np.max(np.abs(sol.vR - ref.vR)) < 1e-12
    # 1e-9: the same front gives 2.5e-10 at 1e-2 s
    assert np.max(np.abs(sol.sigma_R - ref.sigma_R)) < 1e-9 * np.max(np.abs(ref.sigma_R))
    assert np.max(np.abs(sol.Q_total)) < 1e-6 * np.max(np.abs(ref.sigma_R))


def test_d3rp_cdte_precipitates_against_matlab():
    from pykroger.d3rp import D3RP1D
    ref = reference('d3rp_cdte_precipitates')
    conditions, defects, rxns, precips = _cdte_precipitates(20, 2, np.logspace(-6, 1, 8))
    sol = _quiet(D3RP1D, conditions, defects, rxns, precips)
    # the adaptive step controllers of the two codes part after a few hundred
    # steps (408 Python vs 411 MATLAB steps with the 2019 constants, 406 for both
    # with the 2010 ones), so the step counts agree to 1%, not exactly
    assert abs(sol.nsteps - ref.nsteps) <= 0.01 * ref.nsteps
    for k in (5, 9):
        P = sol.prof[k - 1]
        assert _concentrations(P.Cfam, ref[f'Cfam{k}']) < 1e-6
        assert _concentrations(P.C, ref[f'C{k}']) < 1e-3
        assert max_rel(P.precips_number[:, 0], ref[f'precips_number{k}']) < 1e-6
        assert max_rel(P.precips_units[:, 0], ref[f'precips_units{k}']) < 1e-5
        assert max_rel(P.precips_mean_radius_nm[:, 0], ref[f'precips_mean_radius_nm{k}']) < 1e-6
    # 1e-7: the element totals carry the conservation error of each step's path (6e-8 apart)
    assert max_rel(sol.element_totals, ref.element_totals, 1e-3 * np.max(np.abs(ref.element_totals))) < 1e-7


@needs_G_D3RP
def test_qfl_steady_state_against_matlab():
    from pykroger.constants import physical_constants
    from pykroger.d3rp import ga2o3
    from pykroger.d3rp.qfl import qfl_steady_state
    from pykroger.defects_db import defects_db_load
    from pykroger.kinetics import rxns_load
    ref = reference('d3rp_qfl_ga2o3')
    conditions = physical_constants()
    defects = defects_db_load(ga2o3.DEFECT_DATABASE)
    for set_conditions in (ga2o3.set_material_conditions, ga2o3.set_thermo_conditions, ga2o3.set_kinetic_conditions,
                           ga2o3.set_qfl_conditions):
        set_conditions(conditions)
    rxns = _quiet(rxns_load, ga2o3.RXNS_DATABASE, defects, conditions)
    qfl = qfl_steady_state(conditions, defects, rxns)
    big = ref.C > 1e-10
    assert max_rel(qfl.C[big], ref.C[big]) < 1e-11
    assert max_rel(qfl.Cfam_target, ref.Cfam_target) < 1e-13
    assert np.all(np.abs(qfl.U_SRH - ref.U_SRH) <= 1e-10 * np.maximum(np.abs(ref.U_SRH), ref.U_SRH_roundoff))
    assert max_rel(qfl.U_rad, ref.U_rad) < 1e-12
    assert np.array_equal(qfl.rate_rxns_index + 1, ref.rate_rxns_index)
    assert np.array_equal(qfl.iterations, ref.iterations)
    assert qfl.n_frozen_reactions == ref.n_frozen_reactions
    assert np.max(np.abs(qfl.Q - ref.Q)) < 1e-12 * np.max(np.abs(ref.Q))


def test_ga2o3_database_builders_reproduce_the_stored_databases():
    from pykroger.d3rp import ga2o3
    from pykroger.io import load_defects, load_rxns
    built = ga2o3.build_database()
    stored = load_defects(ga2o3.DEFECT_DATABASE)
    for key, value in built.items():
        assert key in stored, key
        if isinstance(value, np.ndarray) and value.dtype.kind in 'fiub':
            assert np.array_equal(value, np.asarray(stored[key]), equal_nan=True), key
        elif key == 'cs_formation_vibrational_entropy':
            assert all((a is None or np.size(a) == 0) and (b is None or np.size(b) == 0) for a, b in zip(value, stored[key])), key
        else:
            assert list(np.ravel(np.asarray(value, dtype=object))) == list(np.ravel(np.asarray(stored[key], dtype=object))), key
    rxns = _quiet(ga2o3.build_reactions, built)
    stored_rxns = load_rxns(ga2o3.RXNS_DATABASE)
    for key, value in rxns.items():
        if key == 'creation_date':
            continue
        other = stored_rxns[key]
        if isinstance(value, np.ndarray) and value.dtype.kind in 'fiub':
            assert np.array_equal(value, np.asarray(other), equal_nan=value.dtype.kind == 'f'), key
        else:
            assert list(np.ravel(np.asarray(value, dtype=object))) == list(np.ravel(np.asarray(other, dtype=object))), key


def test_precips_rates_columns_equal_the_pointwise_rates():
    from pykroger.materials import cdte
    conditions, defects, rxns, precips = _quiet(cdte.kinetic_setup, True)
    precips.N_explicit = 20
    precips.N_max = 1e7
    precips.bin_ratio = 1.5
    m = kinetic_network(defects, conditions, 900, rxns)
    cells = precips_setup(precips, m, defects)
    data = precips_at_T(cells, precips, m, conditions, 900)
    model = precips_attach(m, cells, data)
    rng = np.random.default_rng(1)
    J = 4
    lnc = np.log(10 ** rng.uniform(5, 18, (model.Ns_network, J)))
    z = 10 ** rng.uniform(0, 12, (model.precips_index.size, J))
    delta, ddelta = carrier_degeneracy(lnc[model.icar] - model.lnN[model.icar][:, None], model.car_is_band, model.car_degen,
                                       conditions)
    kbb = precips_sink_strength_columns(cells, data, z, 1e8)
    Fc, Fz, Gc, Gz, rows, cols, values = precips_rates_columns(cells, data, model, lnc, delta, ddelta, z, kbb, True)
    assert np.any(cells[0].mono_nu > 0) and np.any(cells[0].pair_nu > 0)
    for j in range(J):
        kb1 = precips_sink_strength(cells, data, z[:, j], 1e8)
        assert abs(kb1 / kbb[j] - 1) < 1e-14
        out = precips_rates(cells, data, model, lnc[:, j], delta[:, j], ddelta[:, j], z[:, j], kb1, True)
        dense = sparse.bmat([[out[2], out[3]], [out[4], out[5]]]).toarray()
        columns = sparse.csr_matrix((values[:, j], (rows, cols)), shape=dense.shape).toarray()
        assert np.max(np.abs(columns - dense)) <= 1e-14 * np.max(np.abs(dense))
        for a, b in ((Fc[:, j], out[0]), (Fz[:, j], out[1]), (Gc[:, j], out[7]), (Gz[:, j], out[8])):
            assert np.max(np.abs(a - b)) <= 1e-14 * np.max(np.abs(b))


def _run_example(name):
    if EXAMPLES not in sys.path:
        sys.path.insert(0, EXAMPLES)
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        runpy.run_path(os.path.join(EXAMPLES, name), run_name='__main__')
    text = output.getvalue()
    assert '[PASS]' in text and '[FAIL]' not in text, text
    return text


def test_E19_diffusion_direction():
    _run_example('E19_diffusion_direction_Ga2O3.py')


@needs_G_D3RP
def test_E20_vacancy_diffusion_vs_experiments():
    _run_example('E20_vacancy_diffusion_vs_experiments.py')


def test_E21_vibrational_entropy_tables():
    _run_example('E21_vibrational_entropy_tables.py')


@pytest.mark.slow
@needs_G_D3RP
def test_E11_long_time_vs_KROGER_equilibrium():
    _run_example('E11_D3RP_long_time_vs_KROGER_equilibrium.py')


@pytest.mark.slow
def test_E12_CdTe_denuded_zone():
    _run_example('E12_D3RP_CdTe_denuded_zone.py')
