"""Writes version 8 of the Ag_TID_sim problem (Ag_TID_sim_v8_problem.json).

Made from version 7 (Ag_TID_sim_v7_problem.json, ag_tid_sim_v7_make_problem.py)
with this change and nothing else:

- the ion's electron-hole pairs are added over the whole 9 um, from the
  Schottky contact to the back (v7: from 1 um)

Everything else as v7: STH1 level 0.69 eV above Ev, immobile STH1, band holes
leaving the Schottky contact at 10 cm/s, Schottky reverse leakage at every
output, 0.1 nm contact cells, outputs every 30 s to 1 h.  The databases are the
v3 ones (Ag_TID_sim_defects.json, Ag_TID_sim_v3_rxns.json).  Run with
ag_tid_sim_v8_run.py, or with KROGER (problems/Ag_TID_sim/Ag_TID_sim_v8_run.m,
the same file).
MATLAB twin: KROGER/problems/Ag_TID_sim/Ag_TID_sim_v8_make_problem.m
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src'))

from pykroger.d3rp.problem import load_problem, save_problem  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

# the change from version 7
PAIRS_FROM_UM = 0


def main():
    problem, _folder = load_problem(os.path.join(HERE, 'Ag_TID_sim_v7_problem.json'))
    problem.name = 'Ag_TID_sim_v8'
    problem.description = (
        'Ag_TID_sim_v7 with the ion pairs added over the whole 9 um (from the Schottky contact to the back): STH1 level 0.69 eV above Ev, immobile STH1, Schottky-contact velocities 1e7 (e-), 10 (h+) and 0 cm/s (STH1), self-trapping at 1e12 s^-1, STH1 + e- at sigma = 1e-21 cm2, Schottky reverse leakage (thermionic + WKB tunneling) at every output, 0.1 nm contact cells, outputs every 30 s to 1 h; beta-Ga2O3 Schottky diode (7 um at 1e16 cm^-3 on 2 um at 5e18 cm^-3, 300 K) ramped to -100 V in 1 s and struck at t = 1 s by a heavy ion (5e18 cm^-3 electron-hole pairs from 0 to 9 um), then held at -100 V to t = 1e6 s')
    problem.stages[1].add_at_start.x_from_um = PAIRS_FROM_UM
    save_problem(os.path.join(HERE, 'Ag_TID_sim_v8_problem.json'), problem)
    print(f'Saved {os.path.join(HERE, "Ag_TID_sim_v8_problem.json")}')


if __name__ == '__main__':
    main()
