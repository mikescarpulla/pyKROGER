"""Runs version 12 of the Ag_TID_sim problem (Ag_TID_sim_v12_problem.json) with pyKROGER.D3RP1D-TD.

Ag_TID_sim_v11 with Frenkel pairs made by the beam and the Ga interstitials
that reach the Schottky contact turned into interface states
(ag_tid_sim_v12_make_problem.py).  Also runs version 13 (Ga interstitials
turned into interface dipoles, ag_tid_sim_v13_make_problem.py) when called
with the argument v13.  KROGER (MATLAB) runs the same files
(problems/Ag_TID_sim/Ag_TID_sim_v12_run.m).  Saves each stage as
Ag_TID_sim_<version>_stage<k>.json and prints the leakage current at the
Schottky face, the interface densities, the dipole step and the Ga balance
(Ga_i - V_Ga in the bulk plus the Ga held at the interface, cm^-2).
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src'))

from pykroger.d3rp.problem import run_problem  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def summary(results, defects):
    names = list(results[0].names)
    gallium = list(defects.element_names).index('Ga')
    interstitial = names.index('Ga_{i}^{+3}')
    print(f'\n{"stage":>5} {"t from shutter close (s)":>24} {"J Schottky (A/cm2)":>19} {"Ga_i (cm^-2)":>13} '
          f'{"sheet (cm^-2)":>14} {"dipole (V)":>11} {"Ga total (cm^-2)":>17}')
    shutter = results[-1].stage_start_s
    for k, result in enumerate(results):
        states = result.get('interface_states', None)
        for j in range(len(result.t)):
            if k < len(results) - 1 and j != len(result.t) - 1:
                continue
            if k == len(results) - 1 and result.t[j] < 1.0 and j % 6:
                continue
            P = result.prof[j]
            schottky_face = np.asarray(P.J_total, dtype=float).ravel()[0]
            areal = np.trapezoid(np.asarray(P.C)[:, interstitial], np.asarray(P.x_um) * 1e-4)
            sheet = dipole = 0.0
            if states is not None and 'sheet_species_density_cm2' in states:
                sheet = float(np.sum(np.asarray(states.sheet_species_density_cm2)[:, j]))
                dipole = float(np.ravel(states.dipole_step_V)[j])
            total = float(np.asarray(result.element_totals)[gallium, j])
            t = result.stage_start_s + result.t[j] - shutter
            print(f'{k + 1:5d} {t:24.4e} {schottky_face:19.4e} {areal:13.4e} {sheet:14.4e} {dipole:11.4e} {total:17.4e}')


def main(version='v12'):
    results, _conditions, defects, _rxns = run_problem(os.path.join(HERE, f'Ag_TID_sim_{version}_problem.json'),
                                                      save_prefix=os.path.join(HERE, f'Ag_TID_sim_{version}'),
                                                      accept_warnings=True)
    summary(results, defects)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'v12')
