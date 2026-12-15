"""Runs version 11 of the Ag_TID_sim problem (Ag_TID_sim_v11_problem.json) with pyKROGER.D3RP1D-TD.

Ag_TID_sim_v10 with a donor-like electron trap X_{trap} at Ec - 0.80 eV
(2e15 cm^-3), started from the steady state under the ion beam at -100 V
(solver 1D.SS), then the beam is switched off at -100 V
(ag_tid_sim_v11_make_problem.py).  Edit the JSON file to change the problem;
KROGER (MATLAB) runs the same file (problems/Ag_TID_sim/Ag_TID_sim_v11_run.m).
Saves each stage as Ag_TID_sim_v11_stage<k>.json and prints how the steady
state was found, the occupied traps and the leakage current under the beam
and after it: the current at the Schottky face of each output profile (the
mean over the faces, result.currents.J_total, carries the round-off of the
n+ layer, about 1e-5 A/cm2, so it does not resolve smaller currents).
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src'))

from pykroger.d3rp.problem import run_problem  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    results, _conditions, _defects, _rxns = run_problem(os.path.join(HERE, 'Ag_TID_sim_v11_problem.json'),
                                                       save_prefix=os.path.join(HERE, 'Ag_TID_sim_v11'))
    beam, closed = results
    info = beam.steady_state
    print(f'\nSteady state under the beam: {info.method}, {info.newton_iterations} Newton iterations, '
          f'{info.lambda_steps} drive steps, largest scaled residual {info.relative_residual:.1e}')
    names = list(beam.names)
    occupied = names.index('X_{trap}^{0}')
    print(f'\n{"t (s)":>12} {"J (A/cm2)":>14} {"X0 (cm^-2)":>12}')
    for result, label in ((beam, 'beam on'), (closed, 'beam off')):
        print(label)
        for k in range(len(result.t)):
            if label == 'beam off' and k % 5:
                continue
            P = result.prof[k]
            schottky_face = np.asarray(P.J_total, dtype=float).ravel()[0]
            areal = np.trapezoid(P.C[:, occupied], P.x_um * 1e-4)
            print(f'{result.t[k]:12.3e} {schottky_face:14.4e} {areal:12.4e}')


if __name__ == '__main__':
    main()
