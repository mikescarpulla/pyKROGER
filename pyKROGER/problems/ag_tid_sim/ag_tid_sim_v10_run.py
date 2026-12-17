"""Runs version 10 of the Ag_TID_sim problem (Ag_TID_sim_v10_problem.json) with pyKROGER.D3RP1D-TD.

Ag_TID_sim_v8 with velocity saturation, contact velocities derived from
thermionic emission, tunneling fed back into the solver and a series
resistance (ag_tid_sim_v10_make_problem.py).  Edit the JSON file to change the
problem; KROGER (MATLAB) runs the same file
(problems/Ag_TID_sim/Ag_TID_sim_v10_run.m).  Saves each stage as
Ag_TID_sim_v10_stage<k>.json and prints the carriers left in the diode, the
tunneling current coupled in the solver against the post-processed one, the
contact field and the voltage across the diode after the strike.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src'))

from pykroger.d3rp.problem import run_problem  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    results, _conditions, _defects, _rxns = run_problem(os.path.join(HERE, 'Ag_TID_sim_v10_problem.json'),
                                                       save_prefix=os.path.join(HERE, 'Ag_TID_sim_v10'))
    strike = results[1]
    names = list(strike.names)
    columns = [names.index(name) for name in ('e^{-}', 'h^{+}', 'STH_{1}^{+1}')]
    print(f'\n{"t - 1 s (s)":>12} {"e- (cm^-2)":>12} {"h+ (cm^-2)":>12} {"STH1 (cm^-2)":>12}')
    for k in range(0, len(strike.t), 10):
        P = strike.prof[k]
        areal = np.trapezoid(P.C, P.x_um * 1e-4, axis=0)
        print(f'{strike.t[k]:12.3e} ' + ' '.join(f'{areal[c]:12.3e}' for c in columns))
    # the solver's tunneling current at the output times (electrons from the metal > 0)
    leakage = strike.schottky_leakage
    step_times = np.asarray(strike.currents.t, dtype=float).ravel()
    tunneling = np.asarray(strike.currents.J_tunneling, dtype=float).ravel()
    device = np.asarray(strike.currents.V_device, dtype=float).ravel()
    print(f'\n{"t - 1 s (s)":>12} {"coupled A/cm2":>14} {"post A/cm2":>14} {"field MV/cm":>12} {"V_device V":>12}')
    for k in range(0, len(leakage.t), 5):
        j = int(np.argmin(np.abs(step_times - leakage.t[k])))
        print(f'{leakage.t[k]:12.3e} {-tunneling[j]:14.4e} {leakage.J_tunnel[k]:14.4e} '
              f'{leakage.field_V_cm[k] / 1e6:12.3f} {device[j]:12.3f}')


if __name__ == '__main__':
    main()
