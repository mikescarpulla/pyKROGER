"""Writes the dipole-strength sweep of version 13 of the Ag_TID_sim problem
(Ag_TID_sim_v13d<k>_problem.json, k = 1 to 4).

Version 13 (ag_tid_sim_v13_make_problem.py) lowered the Schottky barrier by
only 14 mV by 1e4 s after the shutter closed: 8.5e10 cm^-2 of Ga dipoles at
0.16 V per 1e12 cm^-2 (charge 3e, separation 0.3 nm, eps_r 1).  Matching the
measured level at the end (about 4e-6 A/cm2) needs about 0.32 eV.  Mike,
Dec 15: "rerun the version 13 with a larger dipole term".

The step is q q_d n d/(eps0 eps_r): only the product q_d d/eps_r matters, so
the sweep scales the separation d with q_d = 3 and eps_r = 1 kept, by 10,
20, 25 and 30 times version 13 (d = 3, 6, 7.5 and 9 nm).  These are
effective dipole strengths, not physical separations: a Ga ion and its image
in the metal are a few tenths of a nm apart.  Everything else as version 13.

Run each with ag_tid_sim_v12_run.py v13d1 (... v13d4), or with KROGER
(problems/Ag_TID_sim/Ag_TID_sim_v12_run.m with problem_version = 'v13d1').
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ag_tid_sim_v12_make_problem as v12  # noqa: E402
import ag_tid_sim_v13_make_problem as v13  # noqa: E402

STRENGTH_FACTORS = [10, 20, 25, 30]


def main():
    base_separation_nm = v13.DIPOLE_SEPARATION_NM
    for k, factor in enumerate(STRENGTH_FACTORS, start=1):
        v13.DIPOLE_SEPARATION_NM = base_separation_nm * factor
        v12.build(f'v13d{k}', v13.dipole_interface,
                  f'Ag_TID_sim_v13 with a dipole strength q_d d/eps_r {factor} times larger (charge 3e, separation '
                  f'{v13.DIPOLE_SEPARATION_NM:g} nm, eps_r 1, an effective value): '
                  f'{0.163 * factor:.2f} V lowering per 1e12 cm^-2 of Ga dipoles')
    v13.DIPOLE_SEPARATION_NM = base_separation_nm


if __name__ == '__main__':
    main()
