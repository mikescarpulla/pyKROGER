"""The optional Ga_i^2+ and Ga_i^+1 of the Ag_TID_sim v12 database builder
(problems/ag_tid_sim/ag_tid_sim_v12_make_problem.py, add_frenkel_defects with
gallium_interstitial_charges=(3, 2, 1), and add_gallium_interstitial_capture).

- the default (3,) gives the saved v12 defect database unchanged;
- with (3, 2, 1) Ga_i is one defect of three charge states, at Varley's levels
  ((3+/2+) 4.38 eV and (2+/+) 3.97 eV above the VBM, from the formation
  energies of Ga2O3_Varley_all_defects_new_092724.json), only 3+ mobile;
- the four capture reactions: electrons 1e-15 cm2 (attractive), holes
  1e-18 cm2 (repulsive), detailed balance.
"""

import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PROBLEM = os.path.join(HERE, '..', 'problems', 'ag_tid_sim')
sys.path.insert(0, PROBLEM)

import ag_tid_sim_v12_make_problem as v12  # noqa: E402
from pykroger.io import load_defects  # noqa: E402

VARLEY = os.path.join(HERE, '..', 'src', 'pykroger', 'data', 'Ga2O3', 'Ga2O3_Varley_all_defects_new_092724.json')


def _source(name):
    with open(os.path.join(PROBLEM, name)) as handle:
        return json.load(handle)


def test_default_is_v12():
    made = v12.add_frenkel_defects(_source('Ag_TID_sim_v11_defects.json'))
    assert made['defects'] == _source('Ag_TID_sim_v12_defects.json')['defects']


def test_three_states_at_varley_levels():
    db = v12.add_frenkel_defects(_source('Ag_TID_sim_v11_defects.json'), (3, 2, 1))['defects']
    assert db['cs_names'][2:] == ['Ga_{i}^{+3}', 'Ga_{i}^{+2}', 'Ga_{i}^{+1}', 'V_{Ga}^{-3}']
    assert db['defect_names'] == ['X_{trap}', 'Ga_{i}', 'V_{Ga}']
    assert db['cs_indices_lo'] == [1, 3, 6] and db['cs_indices_hi'] == [2, 5, 6]
    assert db['cs_ID'] == [1, 1, 2, 2, 2, 3]
    assert db['cs_Do'][2:] == [3.2e-3, 0.0, 0.0, 3.0e-3]
    varley = load_defects(VARLEY)
    k = list(varley.defect_names).index('Ga_{i}')
    E = {int(varley.cs_q[j]): float(varley.cs_Eform[j])
         for j in range(int(varley.cs_indices_lo[k]), int(varley.cs_indices_hi[k]) + 1)}
    assert db['cs_Eform'][3] - db['cs_Eform'][2] == pytest.approx(E[2] - E[3], abs=1e-12)
    assert db['cs_Eform'][4] - db['cs_Eform'][3] == pytest.approx(E[1] - E[2], abs=1e-12)
    assert db['cs_Eform'][2] == -9.0


def test_capture_reactions():
    defects = v12.add_frenkel_defects(_source('Ag_TID_sim_v11_defects.json'), (3, 2, 1))
    rx = v12.add_gallium_interstitial_capture(_source('Ag_TID_sim_v11_rxns.json'), defects)['rxns']
    assert rx['num_rxns'] == 9
    assert all(len(v) == 9 for v in rx.values() if isinstance(v, list))
    assert rx['reactants'][5:] == [[3, -1], [4, -2], [4, -1], [5, -2]]
    assert rx['products'][5:] == [[4], [3], [5], [4]]
    assert rx['sigma'][5:] == [1e-15, 1e-18, 1e-15, 1e-18]
    assert set(rx['kb_mode'][5:]) == {'DetailedBalance'}


def test_refuses_other_states():
    with pytest.raises(ValueError):
        v12.add_frenkel_defects(_source('Ag_TID_sim_v11_defects.json'), (3, 1))
