"""Writes the pre-strike dark references of the Ag_TID_sim v12 family
(Ag_TID_sim_v12dark_problem.json).

Each is stage 1 of its version (the steady state at -100 V) with the beam
off: the dark reverse current before the strike, the reference for the
ratios beam-on/pre, peak/pre and late/pre (Mike, Dec 15: "let's just look at
ratios"; measured about 100, 1.5e4 and 400).  It serves v12, v13 and the v13
dipole runs: no Ga_i exists before the beam, so their interfaces do nothing
in the dark.
"""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    for version in ('v12',):
        name = f'Ag_TID_sim_{version}dark'
        with open(os.path.join(HERE, f'Ag_TID_sim_{version}_problem.json')) as handle:
            problem = json.load(handle)
        stage = problem['stages'][0]
        stage['name'] = 'steady state in the dark at -100 V (before the strike)'
        stage['light_photon_flux_cm2_s'] = 0.0
        problem['stages'] = [stage]
        problem['name'] = name
        problem['description'] = f'Ag_TID_sim_{version} stage 1 with the beam off: the pre-strike dark current'
        with open(os.path.join(HERE, f'{name}_problem.json'), 'w') as handle:
            json.dump(problem, handle, indent=1)
        print(f'saved {name}_problem.json')


if __name__ == '__main__':
    main()
