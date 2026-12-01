import numpy as np

from conftest import max_rel, reference
from pykroger import EQ, FQ
from pykroger.materials import cdte, gan


def test_cdte_default_against_matlab():
    ref = reference('cdte_default')
    conditions, defects = cdte.default_conditions([1173, 1073])
    a = EQ(conditions, defects)
    f = FQ(a, conditions, defects)
    assert np.max(np.abs(a.EFn - ref.EFn)) < 1e-12
    assert max_rel(a.cs, ref.cs, floor=1e-30) < 1e-12
    assert max_rel(a.stoich, ref.stoich) < 1e-14
    assert np.max(np.abs(f.EFn - ref.fullquench_EFn)) < 1e-12
    for k, x in enumerate(ref.x_Te):
        s = EQ(cdte.set_stoichiometry(conditions.copy(), defects, x), defects)
        assert np.max(np.abs(s.EFn - ref[f'loop_EFn_{k + 1}'])) < 1e-12
        assert max_rel(s.defects, ref[f'loop_defects_{k + 1}']) < 1e-11
        assert np.max(np.abs(s.mu - ref[f'loop_mu_{k + 1}'])) < 1e-12


def test_gan_runs_and_balances_charge():
    conditions, defects = gan.default_conditions()
    a = EQ(conditions, defects)
    f = FQ(a, conditions, defects)
    assert np.all(np.isfinite(a.EFn)) and np.all(np.isfinite(f.EFn))
    charged = np.abs(np.asarray(defects.cs_q))[None, :] * a.cs
    assert np.max(np.abs(a.charge_bal_err) / (a.n + a.p + charged.sum(axis=1))) < 1e-12
