"""Writes version 13 of the Ag_TID_sim problem at a beam generation rate set
by ratio, for several dipole strengths (Ag_TID_sim_v13r<k>_problem.json).

The generation rate of version 11 (1.71e13 cm^-3 s^-1) was a guess set to
match the measured 1e-6 A/cm2 with the beam on (Mike, Dec 15: "We initially
guessed a per generation number"; "let's just look at ratios").  Here it is
GENERATION_FACTOR times that, so that the beam-on current is about 100 times
the model's own pre-strike dark current (Ag_TID_sim_v12dark: 1.16e-11 A/cm2;
the scan ag_tid_sim_v12_beam_scan_make_problem.py gave 18x at 0.1 and 250x
at 0.3).  The runs are scored as beam-on/pre, peak/pre and late/pre against
the measured 100, 1.5e4 and 400.

The dipole strength q_d d/eps_r is STRENGTH_FACTORS times that of version 13
(charge 3e, eps_r 1, separation 0.3 nm times the factor; effective values,
Mike: "rerun the version 13 with a larger dipole term").  A lasting 400x
needs a lowering of about kT ln 400 = 0.155 eV.  Everything else as
version 13 (ag_tid_sim_v13_make_problem.py).

Run each with ag_tid_sim_v12_run.py v13r1 (... v13r4).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ag_tid_sim_v12_make_problem as v12  # noqa: E402
import ag_tid_sim_v13_make_problem as v13  # noqa: E402
from pykroger.d3rp.problem import load_problem, save_problem  # noqa: E402

GENERATION_FACTOR = 0.2
STRENGTH_FACTORS = [1, 10, 15, 20]


def main():
    base_separation_nm = v13.DIPOLE_SEPARATION_NM
    for k, factor in enumerate(STRENGTH_FACTORS, start=1):
        version = f'v13r{k}'
        v13.DIPOLE_SEPARATION_NM = base_separation_nm * factor
        v12.build(version, v13.dipole_interface,
                  f'Ag_TID_sim_v13 with the beam generation rate times {GENERATION_FACTOR:g} (beam-on about 100x the '
                  f'dark current) and the dipole strength q_d d/eps_r times {factor} (charge 3e, separation '
                  f'{v13.DIPOLE_SEPARATION_NM:g} nm, eps_r 1, an effective value)')
        path = os.path.join(v12.HERE, f'Ag_TID_sim_{version}_problem.json')
        problem, _folder = load_problem(path)
        for stage in problem.stages:
            if stage.get('light_photon_flux_cm2_s', 0):
                stage.light_photon_flux_cm2_s = stage.light_photon_flux_cm2_s * GENERATION_FACTOR
        save_problem(path, problem)
    v13.DIPOLE_SEPARATION_NM = base_separation_nm


if __name__ == '__main__':
    main()
