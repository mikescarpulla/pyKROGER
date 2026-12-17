"""Runs version 4 of the Ag_TID_sim problem (Ag_TID_sim_v4_problem.json) with pyKROGER.D3RP1D-TD.

Ag_TID_sim (ag_tid_sim_run.py) with STH1 mobility 1e-5 cm2/Vs,
Schottky-contact surface recombination velocities 1e7 (e-), 10 (h+) and 1
cm/s (STH1), self-trapping h+ -> STH1 at 1e12 s^-1, STH1 + e- at sigma =
1e-21 cm2, and 1e15 cm^-3 of a midgap acceptor A_{mid} (sigma 1e-21 cm2 for
e-, 1e-15 cm2 for h+) (ag_tid_sim_v4_make_problem.py).  Edit the JSON file to change the problem;
KROGER (MATLAB) runs the same file (problems/Ag_TID_sim/Ag_TID_sim_v4_run.m).
Saves each stage as Ag_TID_sim_v4_stage<k>.json (pyKROGER JSON: D3RP_sol,
conditions, problem) and prints the carriers left in the diode after the
strike.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src'))

from pykroger.d3rp.problem import run_problem  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    results, _conditions, _defects, _rxns = run_problem(os.path.join(HERE, 'Ag_TID_sim_v4_problem.json'),
                                                       save_prefix=os.path.join(HERE, 'Ag_TID_sim_v4'))
    strike = results[1]
    names = list(strike.names)
    columns = [names.index(name) for name in ('e^{-}', 'h^{+}', 'STH_{1}^{+1}')]
    print(f'\n{"t - 1 s (s)":>12} {"e- (cm^-2)":>12} {"h+ (cm^-2)":>12} {"STH1 (cm^-2)":>12}')
    for k in range(0, len(strike.t), 10):
        P = strike.prof[k]
        areal = np.trapezoid(P.C, P.x_um * 1e-4, axis=0)
        print(f'{strike.t[k]:12.3e} ' + ' '.join(f'{areal[c]:12.3e}' for c in columns))


if __name__ == '__main__':
    main()
