"""Runs the Ag_TID_sim problem (Ag_TID_sim_problem.json) with pyKROGER.D3RP1D-TD.

A beta-Ga2O3 Schottky diode (7 um at 1e16 cm^-3 on 2 um at 5e18 cm^-3, 300 K)
ramped to -100 V in 1 s and struck at t = 1 s by a heavy ion (5e18 cm^-3
electron-hole pairs through the structure), then held at -100 V to t = 1e6 s.
Edit the JSON file to change the problem; KROGER (MATLAB) runs the same file
(problems/Ag_TID_sim/Ag_TID_sim_run.m).  Saves each stage as
Ag_TID_sim_stage<k>.json (pyKROGER JSON: D3RP_sol, conditions, problem) and
prints the carriers left in the diode after the strike.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src'))

from pykroger.d3rp.problem import run_problem  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    results, _conditions, _defects, _rxns = run_problem(os.path.join(HERE, 'Ag_TID_sim_problem.json'),
                                                       save_prefix=os.path.join(HERE, 'Ag_TID_sim'))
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
