"""Runs version 7 of the Ag_TID_sim problem (Ag_TID_sim_v7_problem.json) with pyKROGER.D3RP1D-TD.

Ag_TID_sim_v6 with the STH1 level 0.69 eV above Ev, band holes leaving the
Schottky contact at 10 cm/s, the ion pairs added from 10 nm below the contact,
Schottky reverse leakage at every output, 0.1 nm contact cells and outputs
every 30 s to 1 h (ag_tid_sim_v7_make_problem.py).  Edit the JSON file to
change the problem; KROGER (MATLAB) runs the same file
(problems/Ag_TID_sim/Ag_TID_sim_v7_run.m).  Saves each stage as
Ag_TID_sim_v7_stage<k>.json and prints the carriers left in the diode and the
reverse leakage after the strike.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src'))

from pykroger.d3rp.problem import run_problem  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    results, _conditions, _defects, _rxns = run_problem(os.path.join(HERE, 'Ag_TID_sim_v7_problem.json'),
                                                       save_prefix=os.path.join(HERE, 'Ag_TID_sim_v7'))
    strike = results[1]
    names = list(strike.names)
    columns = [names.index(name) for name in ('e^{-}', 'h^{+}', 'STH_{1}^{+1}')]
    print(f'\n{"t - 1 s (s)":>12} {"e- (cm^-2)":>12} {"h+ (cm^-2)":>12} {"STH1 (cm^-2)":>12}')
    for k in range(0, len(strike.t), 10):
        P = strike.prof[k]
        areal = np.trapezoid(P.C, P.x_um * 1e-4, axis=0)
        print(f'{strike.t[k]:12.3e} ' + ' '.join(f'{areal[c]:12.3e}' for c in columns))
    leakage = strike.schottky_leakage
    late = np.where(np.asarray(leakage.t) >= 30, np.asarray(leakage.J), 0.0)
    peak = int(np.argmax(late))
    print(f'\nReverse leakage before the strike {results[0].schottky_leakage.J[-1]:.3e} A/cm2; '
          f'peak {leakage.J[peak]:.3e} A/cm2 at {leakage.t[peak] / 60:.1f} min after the strike')


if __name__ == '__main__':
    main()
