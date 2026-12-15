"""Writes beam-strength scans of stage 1 of the Ag_TID_sim v12 family
(Ag_TID_sim_v12g<k>_problem.json): the steady state at -100 V under
the beam with the generation rate scaled by a factor.

The generation rate of version 11 (1.71e13 cm^-3 s^-1) was a guess set to
give the measured 1e-6 A/cm2 with the beam on (Mike, Dec 15: "We initially
guessed a per generation number"; "let's just look at ratios").  Here it is
set instead so that the beam-on current is about 100 times the pre-strike
dark current (Ag_TID_sim_v12dark), as measured.  Results (Schottky-face
current / 1.16e-11 A/cm2): 1.1x at 1e-3, 1.3x at 3e-3, 4.6x at 0.03, 18x at
0.1, 250x at 0.3, 8.5e4x at 1; 0.2 gives 74x (ag_tid_sim_v13_ratio_make_problem.py).
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def write(version, label, factor):
    name = f'Ag_TID_sim_{version}g{label}'
    with open(os.path.join(HERE, f'Ag_TID_sim_{version}_problem.json')) as handle:
        problem = json.load(handle)
    stage = problem['stages'][0]
    stage['light_photon_flux_cm2_s'] = stage['light_photon_flux_cm2_s'] * factor
    stage['name'] = f'steady state under the beam at -100 V, generation x {factor:g}'
    problem['stages'] = [stage]
    problem['name'] = name
    problem['description'] = f'Ag_TID_sim_{version} stage 1 with the generation rate times {factor:g}'
    with open(os.path.join(HERE, f'{name}_problem.json'), 'w') as handle:
        json.dump(problem, handle, indent=1)
    print(f'saved {name}_problem.json')


if __name__ == '__main__':
    # arguments: version label factor, e.g. v12 4 0.1
    write(sys.argv[1], sys.argv[2], float(sys.argv[3]))
