"""Kinetic models (stage 2): comparison with Octave runs of the MATLAB code and
ports of the KROGER examples E05-E10, E15, E16, E18 (E17 needs the dbt optics package)."""

import warnings

import numpy as np
import pytest

from conftest import max_rel, needs_G_Ga2O3, reference
from pykroger.carriers import carrier_degeneracy
from pykroger.kinetics import (DK, SQ, DK_generation_source, ambient_mu_table, kinetic_equilibrium, kinetic_fullquench,
                               kinetic_network, kinetic_network_at_T, precips_at_T, precips_initial, precips_rates,
                               precips_setup, precips_size_distribution)
from pykroger.loops import loop_export
from pykroger.struct import Struct

warnings.simplefilter('ignore')


@pytest.fixture(scope='module')
def ga2o3_kinetic():
    from conftest import have_G
    if not have_G('Ga2O3_ls', 'O2_gv', 'Ga_ls'):
        pytest.skip('G functions for Ga2O3 not found')
    from pykroger.d3rp import ga2o3
    return ga2o3.setup()


@pytest.fixture(scope='module')
def cdte_kinetic():
    from pykroger.materials import cdte
    return cdte.kinetic_setup(False), cdte.kinetic_setup(True)


@needs_G_Ga2O3
def test_ga2o3_network_against_matlab(ga2o3_kinetic):
    conditions, defects, rxns = ga2o3_kinetic
    ref = reference('kinetics_ga2o3')
    m = kinetic_network(defects, conditions, 1273.15, rxns)
    for field in ('g', 'lnN', 'D', 'D_axes', 'D_depth'):
        assert max_rel(m[field], ref[field]) < 1e-14, field
    assert np.max(np.abs(m.rx.lkf - ref.lkf)) < 1e-12
    assert np.max(np.abs(m.rx.lkb - ref.lkb)) < 1e-12
    assert np.array_equal(m.rx.src + 1, ref.src)
    from pykroger.d3rp import ga2o3
    mu = ga2o3.ambient_mu(1273.15, 1, conditions, defects)
    iSn = defects.element_names.index('Sn')
    mu[iSn] = np.nan
    absent = np.isnan(mu)
    absent[iSn] = False
    mu[absent] = -np.inf
    eq = kinetic_equilibrium(m, conditions, 1273.15, mu, [iSn], [1e18])
    assert max_rel(eq.c, ref.eq_c, floor=1e-300) < 1e-12
    assert abs(eq.EF - ref.eq_EF) < 1e-12
    Cfam = np.array([eq.c[members].sum() for members in m.fam_members])
    fq = kinetic_fullquench(kinetic_network(defects, conditions, 700, rxns), conditions, 700, Cfam)
    assert max_rel(fq.c, ref.fq_c, floor=1e-300) < 1e-12


@needs_G_Ga2O3
def test_E05_network_at_T(ga2o3_kinetic):
    conditions, defects, rxns = ga2o3_kinetic
    m0 = kinetic_network(defects, conditions, 1273.15, rxns)
    for T in (500, 900, 1700):
        m1 = kinetic_network_at_T(m0, defects, conditions, T)
        m2 = kinetic_network(defects, conditions, T, rxns)
        for a, b in ((m1, m2), (m1.rx, m2.rx)):
            for key, value in b.items():
                if isinstance(value, np.ndarray) and value.dtype.kind == 'f' and key in a and np.shape(a[key]) == value.shape:
                    ok = np.isfinite(value) & np.isfinite(a[key])
                    assert np.array_equal(np.isfinite(value), np.isfinite(a[key])), key
                    if ok.any():
                        assert np.max(np.abs(value[ok] - a[key][ok]) / np.maximum(np.abs(value[ok]), 1e-300)) < 1e-12, key


@needs_G_Ga2O3
def test_E06_SQ_limits(ga2o3_kinetic):
    conditions, defects, rxns = ga2o3_kinetic
    ref = reference('kinetics_ga2o3')
    conditions = conditions.copy()
    conditions.SQ_mu_T = np.linspace(400, 1300, 46)
    conditions.SQ_mu = ambient_mu_table(conditions.SQ_mu_T, 1, conditions, defects)
    rA = rxns.copy()
    keep = np.array([c in ('SRH_e', 'SRH_h', 'band_to_band', 'self_trapping', 'polaron_recombination') for c in rA.rxn_category])
    rA.open_rxns = rA.open_rxns & keep
    cA = conditions.copy()
    cA.SQ_time = [0, 1000]
    cA.SQ_T = [1273.15, 700]
    cA.SQ_t_out = np.linspace(0, 1000, 11)
    cA.SQ_slab_thickness = np.inf
    s = SQ(cA, defects, rA, None)
    m = kinetic_network(defects, cA, 700, rA)
    fq = kinetic_fullquench(m, cA, 700, s.Cfam[:, 0])
    big = fq.c > 1e5
    # the Newton tolerance (1e-10 on turnover-scaled residuals) bounds the drift; MATLAB passes 1e-10 here
    assert np.max(np.abs(s.Cfam[:, -1] - s.Cfam[:, 0]) / np.maximum(s.Cfam[:, 0], 1)) < 1e-9
    assert np.max(np.abs(s.c[big, -1] - fq.c[big]) / fq.c[big]) < 1e-4
    assert abs(s.EF[-1] - fq.EF) < 1e-5
    big = ref.A_c > 1e5
    assert np.max(np.abs(s.c[big] - ref.A_c[big]) / ref.A_c[big]) < 1e-7
    cB = conditions.copy()
    cB.SQ_time = [0, 1000]
    cB.SQ_T = [1273.15, 1000]
    cB.SQ_t_out = [0, 1, 10, 100, 1000]
    cB.SQ_slab_thickness = 1e-6
    s = SQ(cB, defects, rxns, None)
    assert abs(s.EF[-1] - s.EF_equilibrium[-1]) < 1e-3
    big = ref.B_c > 1e5
    assert np.max(np.abs(s.c[big] - ref.B_c[big]) / ref.B_c[big]) < 1e-9
    m = kinetic_network(defects, cB, 1000, rxns)
    d = np.abs(np.log(s.c[:, -1] / s.c_equilibrium[:, -1]))
    d[~(s.c_equilibrium[:, -1] > 1e8)] = 0
    mobile = np.zeros(m.Ns, dtype=bool)
    for members in m.fam_members:
        mobile[members] = np.any(m.D[members] > 0)
    assert np.max(d[mobile]) < 0.05


def test_cdte_network_and_precipitates_against_matlab(cdte_kinetic):
    (conditions, d0, r0, precips), (_, d1, r1, _) = cdte_kinetic
    ref = reference('kinetics_cdte')
    assert r0.rxn_names == ref.r0_names
    assert r1.num_rxns == ref.r1_count
    assert np.array_equal(d1.cs_Eform, ref.d1_cs_Eform)
    m = kinetic_network(d0, conditions, 900, r0)
    assert np.max(np.abs(m.rx.lkf - ref.lkf)) < 1e-12
    assert np.max(np.abs(m.rx.lkb - ref.lkb)) < 1e-12
    eq = kinetic_equilibrium(m, conditions, 900, [-0.8, -0.1], [], [])
    assert max_rel(eq.c, ref.eq_c, floor=1e-300) < 1e-12
    cells = precips_setup(precips, m, d0)
    data = precips_at_T(cells, precips, m, conditions, 900)
    assert np.array_equal(cells[0].cell_a, ref.cell_a) and np.array_equal(cells[0].cell_b, ref.cell_b)
    small = cells[0].face_x < 1e4   # (x+1)^(2/3) - x^(2/3) cancels at large x: only round-off differs there
    assert max_rel(data[0].face_h[small], ref.face_h_table[small]) < 1e-12
    for field in ('lA', 'lB', 'lK', 'lKb'):
        assert max_rel(data[0][field], ref[field]) < 1e-13
    z = precips_initial(cells, precips, m, conditions, 900, eq.c)
    assert max_rel(z, ref.z_initial, floor=1e-300) < 1e-12
    z2 = 1e8 * np.exp(0.3 * np.sin(1.7 * np.arange(1, cells[0].nz + 1)))
    lnc2 = np.log(eq.c) + 0.2 * np.sin(2.3 * np.arange(1, eq.c.size + 1))
    delta, ddelta = carrier_degeneracy((lnc2[m.icar] - m.lnN[m.icar])[:, None], m.car_is_band, m.car_degen, conditions)
    Fc, Fz, Jcc, Jcz, Jzc, Jzz, _, _, _ = precips_rates(cells, data, m, lnc2, delta[:, 0], ddelta[:, 0], z2, 1e3, True)
    assert np.max(np.abs(Fc - ref.Fc)) / np.max(np.abs(ref.Fc)) < 1e-10
    assert np.max(np.abs(Fz - ref.Fz)) / np.max(np.abs(ref.Fz)) < 1e-6
    for name, value in (('Jcc', Jcc), ('Jcz', Jcz), ('Jzc', Jzc)):
        assert np.max(np.abs(value.toarray() - ref[name])) / np.max(np.abs(ref[name])) < 1e-9, name


def test_E07_precipitate_rates(cdte_kinetic):
    (conditions, defects, rxns, precips), _ = cdte_kinetic
    T = 900
    m = kinetic_network(defects, conditions, T, rxns)
    eq = kinetic_equilibrium(m, conditions, T, np.array([-0.9, 0]) + np.array([0.1, -0.1]), [], [])
    cells = precips_setup(precips, m, defects)
    data = precips_at_T(cells, precips, m, conditions, T)
    e = cells[0]
    z = precips_initial(cells, precips, m, conditions, T, eq.c)
    lnc = np.log(eq.c)
    delta, ddelta = carrier_degeneracy((lnc[m.icar] - m.lnN[m.icar])[:, None], m.car_is_band, m.car_degen, conditions)
    _, _, _, _, _, _, aux, _, _ = precips_rates(cells, data, m, lnc, delta[:, 0], ddelta[:, 0], z, 1e3, False)
    ok = (z[:-1] > 1e-200) & (z[1:] > 1e-200)
    unit = ok & (e.face_h == 1)
    assert np.max(np.abs(aux[0].J_net[unit]) / aux[0].J_gross[unit]) < 1e-12
    z2 = 1e8 * np.exp(0.3 * np.sin(1.7 * np.arange(1, e.nz + 1)))
    lnc2 = lnc + 0.2 * np.sin(2.3 * np.arange(1, lnc.size + 1))
    d2, dd2 = carrier_degeneracy((lnc2[m.icar] - m.lnN[m.icar])[:, None], m.car_is_band, m.car_degen, conditions)
    Fc, Fz, Jcc, Jcz, Jzc, Jzz, _, Gc, Gz = precips_rates(cells, data, m, lnc2, d2[:, 0], dd2[:, 0], z2, 1e3, True)
    units_rate = e.units @ Fz + np.sum(Fc[e.mono] * e.mono_sgn)
    assert abs(units_rate) / np.max(np.abs(Fz * e.units)) < 1e-12
    assert abs(m.q @ Fc) / np.max(np.abs(Fc)) < 1e-12
    rows = np.concatenate([np.arange(m.Ns), m.Ns + np.flatnonzero(e.cell_b - e.cell_a == 0)])
    G = np.concatenate([Gc, Gz]) + 1e-300
    worst = 0.0
    for j in list(e.mono) + [m.ih]:
        h = 1e-3
        lp = lnc2.copy()
        lp[j] += h
        lm = lnc2.copy()
        lm[j] -= h
        dp, _ = carrier_degeneracy((lp[m.icar] - m.lnN[m.icar])[:, None], m.car_is_band, m.car_degen, conditions)
        dm, _ = carrier_degeneracy((lm[m.icar] - m.lnN[m.icar])[:, None], m.car_is_band, m.car_degen, conditions)
        Fcp, Fzp = precips_rates(cells, data, m, lp, dp[:, 0], dd2[:, 0], z2, 1e3, False)[:2]
        Fcm, Fzm = precips_rates(cells, data, m, lm, dm[:, 0], dd2[:, 0], z2, 1e3, False)[:2]
        numeric = np.concatenate([Fcp - Fcm, Fzp - Fzm]) / (2 * h)
        analytic = np.concatenate([Jcc[:, j].toarray().ravel(), Jzc[:, j].toarray().ravel()])
        worst = max(worst, np.max(np.abs(numeric[rows] - analytic[rows]) / G[rows]))
    assert worst < 1e-5
    worst = 0.0
    for j in (0, 1, 9, e.nexp - 1, e.nexp, e.nexp + 4, e.nz - 2, e.nz - 1):
        h = z2[j]
        z3 = z2.copy()
        z3[j] += h
        Fc3, Fz3 = precips_rates(cells, data, m, lnc2, d2[:, 0], dd2[:, 0], z3, 1e3, False)[:2]
        numeric = np.concatenate([Fc3 - Fc, Fz3 - Fz]) / h
        analytic = np.concatenate([Jcz[:, j].toarray().ravel(), Jzz[:, j].toarray().ravel()])
        worst = max(worst, np.max(np.abs(numeric - analytic)) / max(np.max(np.abs(analytic)), 1e-300))
    assert worst < 1e-10


def _E08_conditions(cdte_kinetic):
    (conditions, defects, rxns, precips), _ = cdte_kinetic
    conditions = conditions.copy()
    conditions.DK_mu_T = 300
    conditions.DK_mu = [-0.9, 0]
    m0 = kinetic_network(defects, conditions, 1173, rxns)
    eq0 = kinetic_equilibrium(m0, conditions, 1173, conditions.DK_mu, [], [])
    cells0 = precips_setup(precips, m0, defects)
    seed = np.zeros(cells0[0].nz)
    seed[np.flatnonzero((cells0[0].cell_a <= 1000) & (cells0[0].cell_b >= 1000))] = 1e12
    conditions.DK_init = 'user'
    conditions.DK_init_c = eq0.c
    conditions.DK_init_precips = seed
    conditions.DK_time = [0, 1e-6, 1e5]
    conditions.DK_T = [1173, 900, 900]
    conditions.DK_slab_thickness = np.inf
    conditions.DK_t_out = np.concatenate([[0], np.logspace(-6, 5, 45)])
    conditions.DK_dT_max = 20
    return conditions, defects, rxns, precips, cells0


def test_E08_Te_precipitates_closed_900K(cdte_kinetic):
    conditions, defects, rxns, precips, cells0 = _E08_conditions(cdte_kinetic)
    s = DK(conditions, defects, rxns, precips)
    ref = reference('kinetics_cdte')
    iTe = s.element_names.index('Te')
    Te = s.element_totals_defects[iTe] + s.element_totals_precips[iTe]
    assert np.max(np.abs(Te - Te[0])) / abs(Te[0]) < 1e-7
    iTi = s.fam_names.index('Te_{I,split}')
    Teq = s.c_equilibrium[[n.startswith('Te_{I') for n in s.names], -1].sum()
    m9 = kinetic_network(defects, conditions, 900, rxns)
    data = precips_at_T(cells0, precips, m9, conditions, 900)
    kT = conditions.kB * 900
    GT = np.exp((2 / 3) * data[0].A1g * s.precips_mean_size[0, -1] ** (-1 / 3) / kT)
    assert abs(np.log(s.Cfam[iTi, -1] / (Teq * GT))) < 0.1
    assert s.precips_number[0, -1] / s.precips_number[0, 1] < 0.1
    assert np.max(np.abs(s.EF - ref.E08_EF)) < 1e-9
    # ripening over 1e5 s amplifies round-off differences of the size functions at 1e8 atoms
    assert max_rel(s.precips_number[0], ref.E08_precips_number) < 1e-3


@pytest.mark.slow
def test_E09_Te_precipitates_on_cooling(cdte_kinetic):
    (conditions, defects, rxns, precips), _ = cdte_kinetic
    conditions = conditions.copy()
    conditions.SQ_mu_T = 300
    conditions.SQ_mu = [-0.9, 0]
    Te_i_end = []
    units_end = []
    for L, with_precips in ((2e-4, True), (0.2, True), (0.2, False)):
        c = conditions.copy()
        c.SQ_time = [0, 873]
        c.SQ_T = [1173, 300]
        c.SQ_slab_thickness = L
        c.SQ_t_out = np.linspace(0, 873, 98)
        c.DK_equilibrium_flag = 'On'
        s = SQ(c, defects, rxns, precips if with_precips else None)
        Te_i_end.append(s.Cfam[s.fam_names.index('Te_{I,split}'), -1])
        units_end.append(s.precips_units[0, -1] if with_precips else 0.0)
    assert units_end[0] / Te_i_end[2] < 1e-3
    assert Te_i_end[1] / Te_i_end[2] < 0.99


def test_E10_negative_U_intermediates(cdte_kinetic):
    (conditions, d0, r0, _), (_, d1, r1, _) = cdte_kinetic
    new = sorted(set(d1.cs_names) - set(d0.cs_names))
    assert len(new) == 2
    for T in (600, 900, 1173):
        m0 = kinetic_network(d0, conditions, T, r0)
        m1 = kinetic_network(d1, conditions, T, r1)
        e0 = kinetic_equilibrium(m0, conditions, T, [-0.9, 0], [], [])
        e1 = kinetic_equilibrium(m1, conditions, T, [-0.9, 0], [], [])
        assert abs(e1.EF - e0.EF) < 2e-3
    ref = reference('kinetics_cdte')
    deviations = []
    for d, r in ((d0, r0), (d1, r1)):
        c = conditions.copy()
        c.SQ_mu_T = 300
        c.SQ_mu = [0, -0.9]
        c.SQ_time = [0, 500]
        c.SQ_T = [1173, 673]
        c.SQ_slab_thickness = 0.2
        c.SQ_t_out = [0, 500]
        s = SQ(c, d, r, None)
        m = kinetic_network(d, c, 673, r)
        fq = kinetic_fullquench(m, c, 673, s.Cfam[:, -1])
        members = m.fam_members[m.fam_names.index('V_{Te}')]
        big = fq.c[members] > 1e-6 * fq.c[members].sum()
        deviations.append(np.max(np.abs(s.c[members[big], -1] / fq.c[members[big]] - 1)))
    assert deviations[1] < 1e-3
    big = ref.E10_c[:, -1] > 1e3
    assert max_rel(s.c[big, -1], ref.E10_c[big, -1]) < 1e-9


def test_E15_precipitate_size_distribution(cdte_kinetic, tmp_path):
    _, (conditions, defects, rxns, precips) = cdte_kinetic
    c = conditions.copy()
    c.SQ_time = [0, 27.3]
    c.SQ_T = [1173, 900]
    c.SQ_t_out = np.linspace(0, 27.3, 28)
    c.ambient_mu_function = 'D3RP_constant_ambient_mu'
    c.SQ_mu_T = [900, 1173]
    c.SQ_mu = ambient_mu_table(c.SQ_mu_T, [-0.9, 0], c, defects)
    c.SQ_slab_thickness = 0.2
    cells = precips_setup(precips, kinetic_network(defects, c, 1173, rxns), defects)
    seed = np.zeros(cells[0].nz)
    seed[np.flatnonzero((cells[0].cell_a <= 1000) & (cells[0].cell_b >= 1000))[0]] = 1e10
    c.SQ_init_precips = seed
    s = SQ(c, defects, rxns, precips)
    distribution = precips_size_distribution(s.precips_size_grid, s.z[:, -1])
    assert abs(distribution.number_total / s.precips_number[0, -1] - 1) < 1e-12
    assert abs(distribution.units_total / s.precips_units[0, -1] - 1) < 1e-12
    widths = distribution.radius_upper_nm - distribution.radius_lower_nm
    assert abs(np.sum(distribution.number_per_nm * widths) / distribution.number_total - 1) < 1e-12
    histogram = Struct(data=distribution.number_per_cell, axis_names=['radius'], axis_units=['nm'],
                       axis_values=[distribution.radius_center_nm], bin_lower=distribution.radius_lower_nm,
                       bin_upper=distribution.radius_upper_nm, fixed_names=['T'], fixed_values=[s.T[-1]],
                       separate_items=False, label='Te precipitates per size cell', units='cm^-3')
    histogram['items'] = [distribution.name]
    path = str(tmp_path / 'histogram.txt')
    loop_export(histogram, path)
    lines = [line for line in open(path).read().splitlines() if line and not line.startswith('%')]
    assert len(lines) == distribution.number_per_cell.size


def test_E16_radiation_damage(cdte_kinetic):
    _, (conditions, defects, rxns, _) = cdte_kinetic
    c = conditions.copy()
    c.DK_time = [0, 1e4]
    c.DK_T = 300
    c.DK_mu_T = 300
    c.DK_mu = [-0.9, 0]
    c.DK_slab_thickness = np.inf
    c.DK_init = 'equilibrium'
    c.DK_t_out = np.concatenate([[0], np.logspace(-3, 2, 21), np.logspace(2.05, 4, 15)])
    c.DK_equilibrium_flag = 'Off'
    dark = DK(c, defects, rxns)
    relevant = dark.c[:, 0] > 1
    assert np.max(np.abs(dark.c[relevant] / dark.c[relevant, :1] - 1)) < 1e-6
    c.DK_generation = [DK_generation_source('Cd Frenkel pairs', ['V_{Cd}^{-2}', 'Cd_{i,Te}^{+2}'], [1, 1], [0, 100], [1e15, 1e15])]
    s = DK(c, defects, rxns)
    pairs = 1e15 * 100
    assert np.max(np.abs(s.element_totals_defects - s.element_totals_defects[:, :1])) / pairs < 1e-8
    assert np.max(np.abs(s.q @ s.c) / (s.c[0] + s.c[1])) < 1e-8
    iV = s.fam_names.index('V_{Cd}')
    i100 = int(np.argmin(np.abs(s.t - 100)))
    start, peak, end = s.Cfam[iV, 0], s.Cfam[iV, i100], s.Cfam[iV, -1]
    assert start / peak < 1 and (end - start) / (peak - start) < 1
    inside = (s.t > 0) & (s.t < 100)
    assert np.max(np.abs(s.generation_rates[0, inside] / 1e15 - 1)) < 1e-12
    ref = reference('kinetics_cdte')
    big = ref.E16_c > 1e3
    assert np.max(np.abs(s.c[big] - ref.E16_c[big]) / ref.E16_c[big]) < 1e-5


def test_E18_implantation(cdte_kinetic):
    _, (conditions, defects, rxns, precips) = cdte_kinetic
    c = conditions.copy()
    c.DK_time = [0, 1.1e4]
    c.DK_T = 900
    c.DK_mu_T = 900
    c.DK_mu = [-0.9, 0]
    c.DK_slab_thickness = np.inf
    c.DK_init = 'equilibrium'
    c.DK_equilibrium_flag = 'Off'
    c.DK_t_out = np.concatenate([[0], np.logspace(-2, 3, 26), 1000 + np.logspace(0, 4, 13)])
    cells = precips_setup(precips, kinetic_network(defects, c, 900, rxns), defects)
    seed = np.zeros(cells[0].nz)
    seed[np.flatnonzero((cells[0].cell_a <= 1000) & (cells[0].cell_b >= 1000))[0]] = 1e12
    c.DK_init_precips = seed
    dose = 1e17
    c.DK_generation = [DK_generation_source('Te implant', ['Te_{I,split}^{0}'], [1], [0, 1000], [dose / 1000, dose / 1000])]
    s = DK(c, defects, rxns, precips)
    iTe = s.element_names.index('Te')
    iCd = s.element_names.index('Cd')
    Te = s.element_totals_defects[iTe] + s.element_totals_precips[iTe]
    Cd = s.element_totals_defects[iCd] + s.element_totals_precips[iCd]
    assert abs((Te[-1] - Te[0]) / dose - 1) < 1e-6
    assert np.max(np.abs(Cd - Cd[0])) / dose < 1e-8
    ie = s.names.index('e^{-}')
    ih = s.names.index('h^{+}')
    assert np.max(np.abs(s.q @ s.c) / (s.c[ie] + s.c[ih])) < 1e-6
    assert 1 - (s.element_totals_precips[iTe, -1] - s.element_totals_precips[iTe, 0]) / dose < 0.1
