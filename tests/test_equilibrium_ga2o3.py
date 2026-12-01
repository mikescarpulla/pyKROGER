"""Ports of the KROGER examples E01-E04 (beta-Ga2O3, Varley database) plus a
comparison with MATLAB/Octave results of the same problem."""

import numpy as np
import pytest

from conftest import max_rel, needs_G_Ga2O3, reference
from pykroger import EQ, FQ
from pykroger.vibrational import defect_vibrational_TdS

pytestmark = needs_G_Ga2O3


def test_default_problem_against_matlab(ga2o3_default):
    conditions, defects = ga2o3_default
    ref = reference('ga2o3_default')
    a = EQ(conditions, defects)
    f = FQ(a, conditions, defects)
    assert np.max(np.abs(a.EFn - ref.EFn)) < 1e-12
    assert max_rel(a.cs, ref.cs, floor=1e-30) < 1e-10
    assert max_rel(a.carrier_conc, ref.carrier_conc) < 1e-12
    assert max_rel(a.stoich, ref.stoich) < 1e-14
    assert np.array_equal(a.newton_iterations, ref.newton_iterations)
    assert np.max(np.abs(f.EFn - ref.fullquench_EFn)) < 1e-12
    assert max_rel(f.cs, ref.fullquench_cs, floor=1e-30) < 1e-9
    assert max_rel(a.dG_defects, ref.dG_defects) < 1e-12


@pytest.mark.parametrize('Na', [0, 1e17])
def test_E01_bracketed_newton_vs_grid_fzero(ga2o3_default, Na):
    conditions, defects = ga2o3_default
    c = conditions.copy()
    c.Na = Na
    c.EF_solver_flag = 'grid_fzero'
    a = EQ(c, defects)
    c.EF_solver_flag = 'bracketed_newton'
    b = EQ(c, defects)
    assert np.max(np.abs(a.EFn - b.EFn)) < 1e-9
    assert np.max(np.abs(b.charge_bal_err) / (b.n + b.p + c.Na)) < 1e-8
    c.EF_solver_flag = 'grid_fzero'
    fa = FQ(b, c, defects)
    c.EF_solver_flag = 'bracketed_newton'
    fb = FQ(b, c, defects)
    assert np.max(np.abs(fa.EFn - fb.EFn)) < 1e-9


def test_E01_fixed_defect_with_site_blocking(ga2o3_default):
    conditions, defects = ga2o3_default
    c = conditions.copy()
    c.site_blocking_flag = 'On_Infinite'
    c.fixed_defects[19] = 1
    c.num_fixed_defects = 1
    c.fixed_defects_concentrations = np.zeros(defects.num_defects)
    c.fixed_defects_concentrations[19] = 1e17
    c.EF_solver_flag = 'grid_fzero'
    a = EQ(c, defects)
    c.EF_solver_flag = 'bracketed_newton'
    b = EQ(c, defects)
    assert np.max(np.abs(a.EFn - b.EFn)) < 1e-9
    assert max_rel(b.defects[:, 19], np.full(b.defects.shape[0], 1e17)) < 1e-12


def _reference_with_dopants(conditions, defects):
    el = list(defects.element_names)
    iFe = el.index('Fe')
    iSn = el.index('Sn')
    conditions = conditions.copy()
    conditions.muT_equilibrium[:, iSn] = -5.7
    conditions.muT_equilibrium[:, iFe] = -5.9
    ref = EQ(conditions, defects)
    totals = ref.cs @ np.asarray(defects.cs_dm)
    return conditions, ref, totals, iFe, iSn


def test_E02_fixed_composition_newton(ga2o3_default):
    conditions, defects = ga2o3_default
    conditions, ref, tot, iFe, iSn = _reference_with_dopants(conditions, defects)
    el = list(defects.element_names)
    iGa = el.index('Ga')
    iO = el.index('O')
    a_host = np.zeros(defects.num_elements)
    a_host[iGa] = -1.5
    a_host[iO] = 1
    delta = tot @ a_host

    c1 = conditions.copy()
    c1.muT_equilibrium[:, [iFe, iSn]] = -30
    c1.fixed_conc_flag[[iFe, iSn]] = 1
    c1.num_fixed_elements = 2
    c1.indices_of_fixed_elements = [iFe, iSn]
    c1.fixed_conc_values = np.zeros(defects.num_elements)
    c1.fixed_conc_values[iFe] = tot[0, iFe]
    c1.fixed_conc_values[iSn] = tot[0, iSn]
    c1.search_method_flag = 'Newton'
    s1 = EQ(c1, defects)
    tot1 = s1.cs @ np.asarray(defects.cs_dm)
    assert abs(s1.EFn[0] - ref.EFn[0]) < 1e-10
    assert np.max(np.abs(s1.mu[0, [iSn, iFe]] - ref.mu[0, [iSn, iFe]])) < 1e-10
    assert np.max(np.abs(tot1[:, [iSn, iFe]] / tot[0, [iSn, iFe]] - 1)) < 1e-8

    c2 = c1.copy()
    c2.fixed_composition_flag = 'On'
    c2.fixed_composition_A = a_host
    c2.fixed_composition_b = delta
    c2.fixed_composition_host_coeffs = np.zeros(defects.num_elements)
    c2.fixed_composition_host_coeffs[iGa] = 2
    c2.fixed_composition_host_coeffs[iO] = 3
    c2.fixed_conc_flag[:] = 0
    c2.num_fixed_elements = 0
    c2.indices_of_fixed_elements = []
    c2.muT_equilibrium[:, [iFe, iSn]] = ref.mu[:, [iFe, iSn]]
    c2.muT_equilibrium[:, [iGa, iO]] = ref.mu[:, [iGa, iO]] + 0.7 * np.array([-1.5, 1])
    s2 = EQ(c2, defects)
    assert np.max(np.abs(s2.EFn - ref.EFn)) < 1e-9
    assert np.max(np.abs(s2.mu[:, [iGa, iO]] - ref.mu[:, [iGa, iO]])) < 1e-9

    c3 = c2.copy()
    c3.fixed_conc_flag[[iFe, iSn]] = 1
    c3.num_fixed_elements = 2
    c3.indices_of_fixed_elements = [iFe, iSn]
    c3.muT_equilibrium[:, [iFe, iSn]] = -30
    for field in ('T_equilibrium', 'kBT_equilibrium', 'EgT_equilibrium', 'EcT_equilibrium', 'EvT_equilibrium',
                  'NcT_equilibrium', 'NvT_equilibrium'):
        c3[field] = conditions[field][:1]
    c3.num_T_equilibrium = 1
    c3.muT_equilibrium = c3.muT_equilibrium[:1, :]
    c3.fixed_composition_b = delta[0]
    s3 = EQ(c3, defects)
    assert abs(s3.EFn[0] - ref.EFn[0]) < 1e-9
    assert np.max(np.abs(s3.mu[0, [iGa, iO, iFe, iSn]] - ref.mu[0, [iGa, iO, iFe, iSn]])) < 1e-9


def test_E03_fallback_and_feasibility(ga2o3_default):
    conditions, defects = ga2o3_default
    conditions, ref, tot, iFe, iSn = _reference_with_dopants(conditions, defects)
    c1 = conditions.copy()
    c1.muT_equilibrium[:, [iFe, iSn]] = -30
    c1.fixed_conc_flag[[iFe, iSn]] = 1
    c1.num_fixed_elements = 2
    c1.indices_of_fixed_elements = [iFe, iSn]
    c1.fixed_conc_values = np.zeros(defects.num_elements)
    c1.fixed_conc_values[iFe] = tot[0, iFe]
    c1.fixed_conc_values[iSn] = tot[0, iSn]
    c1.search_method_flag = 'Newton'
    c1.newton_maxit = 2
    s1 = EQ(c1, defects)
    assert np.all(s1.newton_fallbacks == 1)
    assert abs(s1.EFn[0] - ref.EFn[0]) < 1e-9
    assert np.max(np.abs(s1.mu[0, [iSn, iFe]] - ref.mu[0, [iSn, iFe]])) < 1e-9

    c2 = c1.copy()
    c2.newton_maxit = 100
    c2.fixed_conc_values[iFe] = -1e15
    with pytest.raises(ValueError):
        EQ(c2, defects)

    c3 = conditions.copy()
    c3.muT_equilibrium[:, [iFe, iSn]] = -30
    c3.fixed_conc_flag[iFe] = 1
    c3.num_fixed_elements = 1
    c3.indices_of_fixed_elements = [iFe]
    c3.fixed_conc_values = np.zeros(defects.num_elements)
    c3.fixed_conc_values[iFe] = 1e16
    c3.search_method_flag = 'Newton'
    c3.fixed_composition_flag = 'On'
    A = np.zeros(defects.num_elements)
    A[iFe] = 1
    A[iSn] = -2
    c3.fixed_composition_A = A
    c3.fixed_composition_b = 2e16
    with pytest.raises(ValueError):
        EQ(c3, defects)
    c3.fixed_composition_b = 0
    s3 = EQ(c3, defects)
    tot3 = s3.cs @ np.asarray(defects.cs_dm)
    assert np.max(np.abs(tot3[:, iSn] / 5e15 - 1)) < 1e-8


def test_E04_vibrational_entropy_fraction():
    from conftest import have_G
    from pykroger.materials import ga2o3
    if not have_G('Ga2O3_ls', 'O2_gv'):
        pytest.skip('no G functions')
    conditions, defects = ga2o3.default_conditions([1500, 1000])
    a = EQ(conditions, defects)
    fa = FQ(a, conditions, defects)
    c = conditions.copy()
    c.vibent_f_S = 1
    b = EQ(c, defects)
    fb = FQ(b, c, defects)
    assert np.array_equal(a.cs, b.cs)
    assert np.array_equal(fa.cs, fb.cs)
    c0 = conditions.copy()
    c0.vibent_f_S = 0
    z = EQ(c0, defects)
    fz = FQ(z, c0, defects)
    co = conditions.copy()
    co.vib_ent_flag = 'Off'
    o = EQ(co, defects)
    fo = FQ(o, co, defects)
    assert np.max(np.abs(z.cs - o.cs) / np.maximum(o.cs, 1e-300)) <= 1e-12
    assert np.max(np.abs(fz.cs - fo.cs) / np.maximum(fo.cs, 1e-300)) <= 1e-12
    T = conditions.T_equilibrium[0]
    kBT = conditions.kB * T
    ch = conditions.copy()
    ch.vibent_f_S = 0.5
    full = defect_vibrational_TdS(defects, conditions, kBT, T)
    half = defect_vibrational_TdS(defects, ch, kBT, T)
    assert np.max(np.abs(half - 0.5 * full)) < 1e-14
    f_S_list = np.linspace(0, 1, 11)
    EF_list = np.zeros((f_S_list.size, 2))
    for k, f_S in enumerate(f_S_list):
        ch.vibent_f_S = f_S
        EF_list[k, :] = EQ(ch, defects).EFn
    assert np.max(np.abs(np.concatenate([EF_list[0] - z.EFn, EF_list[-1] - a.EFn]))) < 1e-10
    assert np.max(np.abs(np.diff(EF_list, axis=0))) < 0.05
