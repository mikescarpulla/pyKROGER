"""Writes version 2 of the Ag_TID_sim problem (Ag_TID_sim_v2_problem.json).

Made from version 1 (Ag_TID_sim_problem.json) with these changes and nothing
else:

- STH1 mobility 1e-5 cm2/Vs (v1: 0.01 cm2/Vs; its diffusivity follows by the
  Einstein relation)
- surface recombination velocities at the Schottky contact: 1e7 cm/s for
  e-, 10 cm/s for h+ (unchanged) and 1 cm/s for STH1 (v1: 10, 10, 0)
- self-trapping h+ -> STH1 1000 times slower: kf = 1e9 s^-1 (v1: 1e12
  s^-1); the reverse rate still follows from detailed balance, so it is 1000
  times slower too

The defect database is the v1 one (Ag_TID_sim_defects.json); the reaction
database is the v1 one with the self-trapping rate changed, written as
Ag_TID_sim_v2_rxns.json.  Run with ag_tid_sim_v2_run.py, or with KROGER
(problems/Ag_TID_sim/Ag_TID_sim_v2_run.m, the same file).
MATLAB twin: KROGER/problems/Ag_TID_sim/Ag_TID_sim_v2_make_problem.m
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src'))

from pykroger.d3rp.problem import load_problem, save_problem  # noqa: E402
from pykroger.io import DATABASE_MATRIX_FIELDS, read_kroger_json, write_kroger_json  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

# the changes from version 1
STH_MOBILITY_CM2_VS = 1e-5
SCHOTTKY_VELOCITY_ELECTRON_CM_S = 1e7
SCHOTTKY_VELOCITY_STH_CM_S = 1
SELF_TRAPPING_SLOWDOWN = 1000


def main():
    # reaction database: v1 with self-trapping 1000 times slower (the file's
    # own 1-based layout is kept: read and written as KROGER JSON)
    source = read_kroger_json(os.path.join(HERE, 'Ag_TID_sim_rxns.json'))
    rxns = source.rxns
    self_trapping = rxns.rxn_category.index('self_trapping')
    rxns.k0[self_trapping] = rxns.k0[self_trapping] / SELF_TRAPPING_SLOWDOWN
    rxns.notes[self_trapping] = (f'Ag_TID_sim_v2: kf = {rxns.k0[self_trapping]:g} s^-1, '
                                 f'{SELF_TRAPPING_SLOWDOWN:g} times slower than Ag_TID_sim')
    source.description = ('Ag_TID_sim_v2 reaction database (Ag_TID_sim_v2_make_problem.m): '
                          'Ag_TID_sim_rxns.json with self-trapping 1000 times slower')
    write_kroger_json(os.path.join(HERE, 'Ag_TID_sim_v2_rxns.json'), source, DATABASE_MATRIX_FIELDS)
    print(f'Self-trapping h+ -> STH1: kf = {rxns.k0[self_trapping]:g} s^-1')

    # problem: v1 with the new mobility, surface velocities and reaction file
    problem, _folder = load_problem(os.path.join(HERE, 'Ag_TID_sim_problem.json'))
    carrier_names = list(problem.material.carrier_names)
    electron = carrier_names.index('e^{-}')
    sth = carrier_names.index('STH_{1}^{+1}')
    problem.name = 'Ag_TID_sim_v2'
    problem.description = (
        'Ag_TID_sim with STH1 mobility 1e-5 cm2/Vs, Schottky-contact surface recombination velocities '
        '1e7 (e-), 10 (h+) and 1 cm/s (STH1), and self-trapping h+ -> STH1 at 1e9 s^-1: beta-Ga2O3 '
        'Schottky diode (7 um at 1e16 cm^-3 on 2 um at 5e18 cm^-3, 300 K) ramped to -100 V in 1 s and '
        'struck at t = 1 s by a heavy ion (5e18 cm^-3 electron-hole pairs through the structure), then '
        'held at -100 V to t = 1e6 s')
    problem.rxns_file = 'Ag_TID_sim_v2_rxns.json'
    problem.material.carrier_mu300[sth] = STH_MOBILITY_CM2_VS
    problem.boundary_conditions.carrier_surface_velocity_left_cm_s[electron] = SCHOTTKY_VELOCITY_ELECTRON_CM_S
    problem.boundary_conditions.carrier_surface_velocity_left_cm_s[sth] = SCHOTTKY_VELOCITY_STH_CM_S
    save_problem(os.path.join(HERE, 'Ag_TID_sim_v2_problem.json'), problem)
    print(f'Saved {os.path.join(HERE, "Ag_TID_sim_v2_problem.json")}')


if __name__ == '__main__':
    main()
