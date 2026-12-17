"""Writes version 3 of the Ag_TID_sim problem (Ag_TID_sim_v3_problem.json).

Made from version 2 (Ag_TID_sim_v2_problem.json, ag_tid_sim_v2_make_problem.py)
with these changes and nothing else:

- self-trapping h+ -> STH1 back to its version 1 rate (1e12 s^-1, read from
  Ag_TID_sim_rxns.json; v2: 1e9 s^-1); the reverse rate still follows from
  detailed balance
- STH1 + e- -> 0 capture cross section 1e-21 cm2 (v1 and v2: 1e-18 cm2)

It keeps the version 2 STH1 mobility (1e-5 cm2/Vs) and Schottky-contact
surface recombination velocities (1e7, 10 and 1 cm/s for e-, h+, STH1).  The
defect database is the v1 one (Ag_TID_sim_defects.json); the reaction
database is written as Ag_TID_sim_v3_rxns.json.  Run with
ag_tid_sim_v3_run.py, or with KROGER (problems/Ag_TID_sim/Ag_TID_sim_v3_run.m,
the same file).
MATLAB twin: KROGER/problems/Ag_TID_sim/Ag_TID_sim_v3_make_problem.m
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src'))

from pykroger.d3rp.problem import load_problem, save_problem  # noqa: E402
from pykroger.io import DATABASE_MATRIX_FIELDS, read_kroger_json, write_kroger_json  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

# the change from version 2 (the self-trapping rate is read from version 1)
STH_CAPTURE_SIGMA_CM2 = 1e-21


def main():
    # reaction database: v2 with the v1 self-trapping rate and the new cross
    # section (the file's own 1-based layout is kept: read and written as
    # KROGER JSON)
    version_one = read_kroger_json(os.path.join(HERE, 'Ag_TID_sim_rxns.json'))
    source = read_kroger_json(os.path.join(HERE, 'Ag_TID_sim_v2_rxns.json'))
    rxns = source.rxns
    self_trapping = rxns.rxn_category.index('self_trapping')
    polaron_recombination = rxns.rxn_category.index('polaron_recombination')
    rxns.k0[self_trapping] = version_one.rxns.k0[self_trapping]
    rxns.notes[self_trapping] = f'Ag_TID_sim_v3: kf = {rxns.k0[self_trapping]:g} s^-1, the Ag_TID_sim (v1) rate'
    rxns.sigma[polaron_recombination] = STH_CAPTURE_SIGMA_CM2
    rxns.notes[polaron_recombination] = f'Ag_TID_sim_v3: sigma = {STH_CAPTURE_SIGMA_CM2:g} cm2'
    source.description = ('Ag_TID_sim_v3 reaction database (Ag_TID_sim_v3_make_problem.m): Ag_TID_sim_v2_rxns.json '
                          'with self-trapping back at the v1 rate and STH1 + e- at sigma = 1e-21 cm2')
    write_kroger_json(os.path.join(HERE, 'Ag_TID_sim_v3_rxns.json'), source, DATABASE_MATRIX_FIELDS)
    print(f'Self-trapping h+ -> STH1: kf = {rxns.k0[self_trapping]:g} s^-1; '
          f'STH1 + e-: sigma = {rxns.sigma[polaron_recombination]:g} cm2')

    # problem: v2 with the new reaction file
    problem, _folder = load_problem(os.path.join(HERE, 'Ag_TID_sim_v2_problem.json'))
    problem.name = 'Ag_TID_sim_v3'
    problem.description = (
        'Ag_TID_sim with STH1 mobility 1e-5 cm2/Vs, Schottky-contact surface recombination velocities '
        '1e7 (e-), 10 (h+) and 1 cm/s (STH1), self-trapping h+ -> STH1 at 1e12 s^-1 and STH1 + e- at '
        'sigma = 1e-21 cm2: beta-Ga2O3 Schottky diode (7 um at 1e16 cm^-3 on 2 um at 5e18 cm^-3, 300 K) '
        'ramped to -100 V in 1 s and struck at t = 1 s by a heavy ion (5e18 cm^-3 electron-hole pairs '
        'through the structure), then held at -100 V to t = 1e6 s')
    problem.rxns_file = 'Ag_TID_sim_v3_rxns.json'
    save_problem(os.path.join(HERE, 'Ag_TID_sim_v3_problem.json'), problem)
    print(f'Saved {os.path.join(HERE, "Ag_TID_sim_v3_problem.json")}')


if __name__ == '__main__':
    main()
