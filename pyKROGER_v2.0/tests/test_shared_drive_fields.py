"""The temperature, defect generation and light time table of the 0D kinetics
(KROGER.DK) use the fields the 1D solvers read: T_anneal (with
T_anneal_times_s for a history), defect_generation, light_times_s and
light_factors.  The old names (DK_T, DK_generation, DK_light_time,
DK_light_intensity) give the same results, with a note that points to the
shared name; DK_T wins over T_anneal, which the material setups also set."""

import warnings

import numpy as np
import pytest

from pykroger import solver_choice
from pykroger.kinetics import DK, SQ, DK_generation_source
from pykroger.kinetics import dk as dk_module
from pykroger.struct import Struct


@pytest.fixture(scope='module')
def cdte():
    from pykroger.materials import cdte
    return cdte.kinetic_setup(False)


def _base(conditions, T_old=None):
    c = conditions.copy()
    c.DK_time = [0, 1e3]
    c.DK_mu_T = 300
    c.DK_mu = [-0.9, 0]
    c.DK_slab_thickness = np.inf
    c.DK_init = 'equilibrium'
    c.DK_equilibrium_flag = 'Off'
    c.DK_t_out = np.concatenate([[0], np.logspace(-3, 3, 19)])
    return c


def _quiet_DK(c, defects, rxns):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', FutureWarning)
        return DK(c, defects, rxns)


def test_defect_generation_and_temperature_match_the_old_names(cdte):
    conditions, defects, rxns, _ = cdte
    old = _base(conditions)
    old.DK_T = 300
    old.DK_generation = [DK_generation_source('Cd Frenkel pairs', ['V_{Cd}^{-2}', 'Cd_{i,Te}^{+2}'], [1, 1],
                                              [0, 100], [1e15, 1e15])]
    with pytest.warns(FutureWarning, match='defect_generation'):
        s_old = DK(old, defects, rxns)
    new = _base(conditions)
    new.T_anneal = 300
    # zero outside [0, 100] s in the old table: a step to 0 at 100 s in the shared one
    new.defect_generation = dict(name='Cd Frenkel pairs', species=['V_{Cd}^{-2}', 'Cd_{i,Te}^{+2}'],
                                 rate_cm3_s=1e15, times_s=[0, 100, 100], factors=[1, 1, 0])
    with warnings.catch_warnings():
        warnings.simplefilter('error', FutureWarning)
        s_new = DK(new, defects, rxns)
    assert np.array_equal(s_old.t, s_new.t)
    big = s_old.c > 1e-6 * s_old.c.max()
    assert np.max(np.abs(s_new.c[big] / s_old.c[big] - 1)) < 1e-12
    assert np.allclose(s_new.generation_rates, s_old.generation_rates, rtol=1e-14, atol=0)


def test_temperature_history_matches_DK_T(cdte):
    conditions, defects, rxns, _ = cdte
    old = _base(conditions)
    old.DK_mu_T = [500, 700]
    old.DK_mu = [[-0.9, 0], [-0.9, 0]]
    old.DK_T = [700, 500]
    s_old = _quiet_DK(old, defects, rxns)
    new = _base(conditions)
    new.DK_mu_T = [500, 700]
    new.DK_mu = [[-0.9, 0], [-0.9, 0]]
    new.T_anneal_times_s = [0, 1e3]
    new.T_anneal = [700, 500]
    with warnings.catch_warnings():
        warnings.simplefilter('error', FutureWarning)
        s_new = DK(new, defects, rxns)
    # DK_T wins over a T_anneal of the setup
    both = old.copy()
    both.T_anneal = 300.0
    with pytest.warns(FutureWarning, match='T_anneal_times_s'):
        s_both = DK(both, defects, rxns)
    assert np.array_equal(s_both.c, s_old.c)
    assert np.array_equal(s_old.T, s_new.T)
    big = s_old.c > 1e-6 * s_old.c.max()
    assert np.max(np.abs(s_new.c[big] / s_old.c[big] - 1)) < 1e-12


def test_one_name_per_effect_and_no_depth_in_0D(cdte):
    conditions, defects, rxns, _ = cdte
    c = _base(conditions)
    c.T_anneal = 300
    c.defect_generation = dict(species=['V_{Cd}^{-2}', 'Cd_{i,Te}^{+2}'], rate_cm3_s=1e15)
    c.DK_generation = [DK_generation_source('pairs', ['V_{Cd}^{-2}', 'Cd_{i,Te}^{+2}'], [1, 1], [], 1e15)]
    with pytest.raises(ValueError, match='defect generation once'):
        _quiet_DK(c, defects, rxns)
    c = _base(conditions)
    c.T_anneal = 300
    c.defect_generation = dict(species=['V_{Cd}^{-2}', 'Cd_{i,Te}^{+2}'], rate_cm3_s=1e15, x_from_um=0, x_to_um=1)
    with pytest.raises(ValueError, match='no depth'):
        _quiet_DK(c, defects, rxns)
    c = _base(conditions)
    c.T_anneal = 300
    c.defect_generation = dict(species=['Cd_{i,Te}^{+2}'], rate_cm3_s=1e15)
    with pytest.raises(ValueError, match='net charge'):
        _quiet_DK(c, defects, rxns)


def test_light_tables():
    # the shared light table is held at its end values; the old one is zero outside
    held = Struct(on=True, time=np.array([0.0, 10.0, 10.0]), intensity=np.array([1.0, 1.0, 0.25]), held=True)
    old = Struct(on=True, time=np.array([0.0, 10.0]), intensity=np.array([1.0, 1.0]), held=False)
    assert [dk_module._intensity(held, t) for t in (-1, 0, 5, 10, 11)] == [1.0, 1.0, 1.0, 1.0, 0.25]
    assert [dk_module._intensity(old, t) for t in (-1, 0, 5, 10, 11)] == [0.0, 1.0, 1.0, 1.0, 0.0]


def test_solver_choice_reads_the_shared_fields():
    assert solver_choice(Struct(DK_time=[0, 1e4], T_anneal=300.0)).name == '0D.TR'
    assert solver_choice(Struct(DK_time=[0, 1e4], T_anneal_times_s=[0, 1e4],
                                T_anneal=[600.0, 300.0])).name == '0D.TD'
    assert solver_choice(Struct(DK_time=[0, 1e4], T_anneal=300.0,
                                defect_generation=dict(species=['a', 'b'], rate_cm3_s=1.0))).name == '0D.TR'
    assert solver_choice(Struct(DK_time=[0, 1e4], T_anneal=300.0,
                                defect_generation=dict(species=['a', 'b'], rate_cm3_s=1.0, times_s=[0, 1, 1],
                                                       factors=[1, 1, 0]))).name == '0D.TD'
    assert solver_choice(Struct(DK_time=[0, 1e4], T_anneal=300.0, light_times_s=[0, 1, 1],
                                light_factors=[1, 1, 0])).name == '0D.TD'


def test_SQ_runs_on_the_shared_temperature(cdte):
    conditions, defects, rxns, _ = cdte
    c = conditions.copy()
    c.SQ_time = [0, 100]
    c.SQ_T = [600, 300]
    c.SQ_mu_T = [300, 600]
    c.SQ_mu = [[-0.9, 0], [-0.9, 0]]
    c.SQ_slab_thickness = 1e-2
    with warnings.catch_warnings():
        warnings.simplefilter('error', FutureWarning)
        s = SQ(c, defects, rxns)
    assert s.T[0] == 600 and s.T[-1] == 300
