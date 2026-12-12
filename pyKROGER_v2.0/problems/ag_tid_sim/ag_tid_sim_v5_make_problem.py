"""Writes version 5 of the Ag_TID_sim problem (Ag_TID_sim_v5_problem.json).

Made from version 3 (Ag_TID_sim_v3_problem.json, ag_tid_sim_v3_make_problem.py)
with one change: the surface recombination velocity of band holes at the
Schottky contact is 0.1 cm/s (v1-v4: 10 cm/s).  Everything else is v3: STH1
mobility 1e-5 cm2/Vs, Schottky-contact velocities 1e7 (e-) and 1 cm/s (STH1),
self-trapping 1e12 s^-1, STH1 + e- at sigma = 1e-21 cm2, no midgap defect,
and the v3 databases (Ag_TID_sim_defects.json, Ag_TID_sim_v3_rxns.json).  Run
with ag_tid_sim_v5_run.py, or with KROGER (problems/Ag_TID_sim/Ag_TID_sim_v5_run.m,
the same file).
MATLAB twin: KROGER/problems/Ag_TID_sim/Ag_TID_sim_v5_make_problem.m
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src'))

from pykroger.d3rp.problem import load_problem, save_problem  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

# the change from version 3
SCHOTTKY_HOLE_VELOCITY_CM_S = 0.1


def main():
    problem, _folder = load_problem(os.path.join(HERE, 'Ag_TID_sim_v3_problem.json'))
    hole = list(problem.material.carrier_names).index('h^{+}')
    problem.name = 'Ag_TID_sim_v5'
    problem.description = (
        'Ag_TID_sim_v3 with the band-hole surface recombination velocity at the Schottky contact at 0.1 cm/s: '
        'STH1 mobility 1e-5 cm2/Vs, Schottky-contact velocities 1e7 (e-), 0.1 (h+) and 1 cm/s (STH1), '
        'self-trapping at 1e12 s^-1, STH1 + e- at sigma = 1e-21 cm2; beta-Ga2O3 Schottky diode (7 um at 1e16 '
        'cm^-3 on 2 um at 5e18 cm^-3, 300 K) ramped to -100 V in 1 s and struck at t = 1 s by a heavy ion '
        '(5e18 cm^-3 electron-hole pairs through the structure), then held at -100 V to t = 1e6 s')
    problem.boundary_conditions.carrier_surface_velocity_left_cm_s[hole] = SCHOTTKY_HOLE_VELOCITY_CM_S
    save_problem(os.path.join(HERE, 'Ag_TID_sim_v5_problem.json'), problem)
    print(f'Saved {os.path.join(HERE, "Ag_TID_sim_v5_problem.json")}')


if __name__ == '__main__':
    main()
