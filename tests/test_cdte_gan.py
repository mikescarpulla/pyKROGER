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


def test_chargestate_analysis():
    from pykroger.chargestates import chargestate_analysis
    r = chargestate_analysis([-3, -2, -1, 0, 1, 2, 3], [3.3, 3.2, 2.4, 2.0, 2.5, 3.0, 2.8], plot=False)
    assert np.allclose(r.minCTL, [[0, 3, -4 / 15, 2.0], [-1, 0, 0.4, 2.0], [-3, -1, 0.45, 1.95]])
    assert list(r.qMinVec) == [-3, -1, 0, 3]


def test_defects_db_select_and_json_roundtrip(tmp_path):
    from pykroger.defects_db import defects_db_select
    from pykroger.io import load_defects, save_defects
    d = load_defects('CdTe_Intuon_natives.json')
    s = defects_db_select(d, [d.defect_names[i] for i in (0, 1, 2, 4)])
    assert s.num_defects == 4 and s.num_cs == 10
    assert list(s.cs_indices_lo) == [0, 3, 5, 8] and list(s.cs_indices_hi) == [2, 4, 7, 9]
    for k in range(4):
        members = [s.cs_names[i] for i in range(s.cs_indices_lo[k], s.cs_indices_hi[k] + 1)]
        assert all(name.startswith(s.defect_names[k] + '^') for name in members)
    path = tmp_path / 'selected.json'
    save_defects(str(path), s)
    back = load_defects(str(path))
    assert back.cs_names == s.cs_names and np.array_equal(back.cs_Eform, s.cs_Eform)
