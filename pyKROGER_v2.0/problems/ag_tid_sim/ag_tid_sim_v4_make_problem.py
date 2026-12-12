"""Writes version 4 of the Ag_TID_sim problem (Ag_TID_sim_v4_problem.json).

Made from version 3 (Ag_TID_sim_v3_problem.json, ag_tid_sim_v3_make_problem.py)
with these changes and nothing else:

- the anonymous midgap defect is acceptor-like, A_{mid} (0/-1), with its level
  where the v1-v3 donor-like D_{mid} (+1/0) had it (midgap at 300 K); it is
  still immobile and made of the fictitious element X
- 1e15 cm^-3 of it in both layers (fixed total of X; v1-v3: 0)
- its capture cross sections: 1e-21 cm2 for e- on A^0 and 1e-15 cm2 for h+ on
  A^- (emission by detailed balance); it has no reaction with STH1

The band hole mobility stays 1 cm2/Vs (as in v1-v3), the STH1 mobility 1e-5
cm2/Vs, the Schottky-contact velocities 1e7, 10 and 1 cm/s (e-, h+, STH1),
self-trapping 1e12 s^-1 and STH1 + e- at sigma = 1e-21 cm2.  The databases are
written as Ag_TID_sim_v4_defects.json (from the v1 defect database) and
Ag_TID_sim_v4_rxns.json (from the v3 reaction database: its two SRH reactions
use the same chargestate slots, A^0 + e- -> A^- and A^- + h+ -> A^0).  Run with
ag_tid_sim_v4_run.py, or with KROGER (problems/Ag_TID_sim/Ag_TID_sim_v4_run.m,
the same file).
MATLAB twin: KROGER/problems/Ag_TID_sim/Ag_TID_sim_v4_make_problem.m
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src'))

from pykroger.d3rp.problem import load_problem, save_problem  # noqa: E402
from pykroger.io import DATABASE_MATRIX_FIELDS, read_kroger_json, write_kroger_json  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

# the changes from version 3
TRAP_DENSITY_CM3 = 1e15
ELECTRON_CAPTURE_SIGMA_CM2 = 1e-21
HOLE_CAPTURE_SIGMA_CM2 = 1e-15
RENAMED = {'D_{mid}': 'A_{mid}', 'D_{mid}^{+1}': 'A_{mid}^{0}', 'D_{mid}^{0}': 'A_{mid}^{-1}'}


def main():
    # defect database: the v1 donor turned into an acceptor at the same level
    source = read_kroger_json(os.path.join(HERE, 'Ag_TID_sim_defects.json'))
    defects = source.defects
    level = defects.cs_Eform[1] - defects.cs_Eform[0]
    neutral = defects.cs_Eform[1]
    defects.defect_names = [RENAMED['D_{mid}']]
    defects.cs_names = [RENAMED['D_{mid}^{+1}'], RENAMED['D_{mid}^{0}']]
    defects.cs_q = np.array([0.0, -1.0])
    defects.cs_Eform = np.array([neutral, neutral + level])
    source.description = ('Ag_TID_sim_v4 defect database (Ag_TID_sim_v4_make_problem.m): the midgap acceptor '
                          'A_{mid} (0/-1) at the level of the v1 donor')
    write_kroger_json(os.path.join(HERE, 'Ag_TID_sim_v4_defects.json'), source, DATABASE_MATRIX_FIELDS)
    print(f'A_{{mid}} (0/-1) level {level:.4f} eV on the absolute scale')

    # reaction database: v3 with the acceptor's names and cross sections
    source = read_kroger_json(os.path.join(HERE, 'Ag_TID_sim_v3_rxns.json'))
    rxns = source.rxns
    names = list(rxns.rxn_names)
    for old in ('D_{mid}^{+1}', 'D_{mid}^{0}', 'D_{mid}'):
        names = [n.replace(old, RENAMED[old]) for n in names]
    rxns.rxn_names = names
    for field in ('reactant_names', 'product_names'):
        rxns[field] = [[RENAMED.get(n, n) for n in row] for row in rxns[field]]
    electron_capture = rxns.rxn_category.index('SRH_e')
    hole_capture = rxns.rxn_category.index('SRH_h')
    rxns.sigma[electron_capture] = ELECTRON_CAPTURE_SIGMA_CM2
    rxns.sigma[hole_capture] = HOLE_CAPTURE_SIGMA_CM2
    rxns.notes[electron_capture] = f'Ag_TID_sim_v4: sigma = {ELECTRON_CAPTURE_SIGMA_CM2:g} cm2'
    rxns.notes[hole_capture] = f'Ag_TID_sim_v4: sigma = {HOLE_CAPTURE_SIGMA_CM2:g} cm2'
    rxns.defects_file = 'Ag_TID_sim_v4_defects.json'
    source.description = ('Ag_TID_sim_v4 reaction database (Ag_TID_sim_v4_make_problem.m): Ag_TID_sim_v3_rxns.json '
                          'for the midgap acceptor A_{mid}, sigma 1e-21 cm2 (e-) and 1e-15 cm2 (h+)')
    write_kroger_json(os.path.join(HERE, 'Ag_TID_sim_v4_rxns.json'), source, DATABASE_MATRIX_FIELDS)
    print('\n'.join(rxns.rxn_names))

    # problem: v3 with the new databases and 1e15 cm^-3 of the acceptor
    problem, _folder = load_problem(os.path.join(HERE, 'Ag_TID_sim_v3_problem.json'))
    problem.name = 'Ag_TID_sim_v4'
    problem.description = (
        'Ag_TID_sim_v3 with 1e15 cm^-3 of a midgap acceptor A_{mid} (0/-1; sigma 1e-21 cm2 for e-, 1e-15 cm2 '
        'for h+, no reaction with STH1): STH1 mobility 1e-5 cm2/Vs, Schottky-contact surface recombination '
        'velocities 1e7 (e-), 10 (h+) and 1 cm/s (STH1), self-trapping at 1e12 s^-1, STH1 + e- at sigma = '
        '1e-21 cm2; beta-Ga2O3 Schottky diode (7 um at 1e16 cm^-3 on 2 um at 5e18 cm^-3, 300 K) ramped to '
        '-100 V in 1 s and struck at t = 1 s by a heavy ion (5e18 cm^-3 electron-hole pairs through the '
        'structure), then held at -100 V to t = 1e6 s')
    problem.defects_file = 'Ag_TID_sim_v4_defects.json'
    problem.rxns_file = 'Ag_TID_sim_v4_rxns.json'
    problem.initial_conditions.fixed_element_concs = TRAP_DENSITY_CM3
    for layer in problem.layers:
        layer.fixed_element_concs = TRAP_DENSITY_CM3
    save_problem(os.path.join(HERE, 'Ag_TID_sim_v4_problem.json'), problem)
    print(f'Saved {os.path.join(HERE, "Ag_TID_sim_v4_problem.json")}')


if __name__ == '__main__':
    main()
