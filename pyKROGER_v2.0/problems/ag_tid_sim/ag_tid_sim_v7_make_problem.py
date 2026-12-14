"""Writes version 7 of the Ag_TID_sim problem (Ag_TID_sim_v7_problem.json).

Made from version 6 (Ag_TID_sim_v6_problem.json, ag_tid_sim_v6_make_problem.py)
with these changes and nothing else:

- STH1 level 0.69 eV above Ev (v1-v6: 0.4 eV): STH1 detrap (and so hop toward
  the contact by detrapping and drift of the freed hole) about 6e4 times more
  slowly
- band-hole surface recombination velocity at the Schottky contact 10 cm/s
  (v5, v6: 0.1 cm/s)
- the ion's electron-hole pairs are added from 10 nm below the contact to the
  back (v1-v6: from the contact; v7 first version, December 13 2026: from
  1 um), so that the pairs reach through the whole depletion layer without a
  very high current at the contact
- Schottky reverse leakage is computed for every output
  (pykroger.d3rp.schottky: tunneling mass 0.3 m0, eps_r 10 for image-force
  lowering, A* = 36 A/cm2/K2)
- mesh: first cells 0.1 nm at the contacts (v1-v6: 1 nm), to resolve the barrier
- stage 2 output times: also every 30 s to 1 h after the strike

With the pairs from 1 um (first version) the leakage rose to a peak about
16 min after the strike and fell over the next ~10 min: the trapped holes left
in the depletion layer hopped slowly toward the contact and raised the field
at the interface as they approached; once they landed in the ~0.4 nm layer at
the interface their field was confined next to the metal and the leakage fell
back.  The databases are the v3 ones
(Ag_TID_sim_defects.json, Ag_TID_sim_v3_rxns.json).  Run with
ag_tid_sim_v7_run.py, or with KROGER (problems/Ag_TID_sim/Ag_TID_sim_v7_run.m,
the same file).
MATLAB twin: KROGER/problems/Ag_TID_sim/Ag_TID_sim_v7_make_problem.m
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src'))

from pykroger.d3rp.problem import load_problem, save_problem  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

# the changes from version 6
STH_LEVEL_EV = 0.69
SCHOTTKY_HOLE_VELOCITY_CM_S = 10
PAIRS_FROM_UM = 0.01
TUNNELING_MASS = 0.3
IMAGE_FORCE_EPS_R = 10
RICHARDSON_A_CM2K2 = 36
CONTACT_CELL_NM = 0.1
EXTRA_OUTPUT_TIMES_S = np.arange(30, 3601, 30)


def main():
    problem, _folder = load_problem(os.path.join(HERE, 'Ag_TID_sim_v6_problem.json'))
    carrier_names = list(problem.material.carrier_names)
    hole = carrier_names.index('h^{+}')
    sth = carrier_names.index('STH_{1}^{+1}')
    problem.name = 'Ag_TID_sim_v7'
    problem.description = (
        'Ag_TID_sim_v6 with the STH1 level 0.69 eV above Ev, band holes leaving the Schottky contact at 10 cm/s, the '
        'ion pairs added from 10 nm below the contact, Schottky reverse leakage (thermionic + WKB tunneling) at every '
        'output, 0.1 nm contact cells and outputs every 30 s to 1 h: immobile STH1, Schottky-contact velocities 1e7 '
        '(e-), 10 (h+) and 0 cm/s (STH1), self-trapping at 1e12 s^-1, STH1 + e- at sigma = 1e-21 cm2; beta-Ga2O3 '
        'Schottky diode (7 um at 1e16 cm^-3 on 2 um at 5e18 cm^-3, 300 K) ramped to -100 V in 1 s and struck at '
        't = 1 s by a heavy ion (5e18 cm^-3 electron-hole pairs from 0.01 to 9 um), then held at -100 V to t = 1e6 s')
    problem.material.carrier_dE[sth] = STH_LEVEL_EV
    problem.boundary_conditions.carrier_surface_velocity_left_cm_s[hole] = SCHOTTKY_HOLE_VELOCITY_CM_S
    problem.boundary_conditions.schottky_tunneling_mass = TUNNELING_MASS
    problem.boundary_conditions.schottky_ifl_eps_r = IMAGE_FORCE_EPS_R
    problem.boundary_conditions.schottky_richardson_A_cm2K2 = RICHARDSON_A_CM2K2
    problem.mesh.mesh_h0_nm = CONTACT_CELL_NM
    strike = problem.stages[1]
    strike.add_at_start.x_from_um = PAIRS_FROM_UM
    strike.output_times_s = np.unique(np.concatenate([np.asarray(strike.output_times_s, float), EXTRA_OUTPUT_TIMES_S]))
    save_problem(os.path.join(HERE, 'Ag_TID_sim_v7_problem.json'), problem)
    print(f'Saved {os.path.join(HERE, "Ag_TID_sim_v7_problem.json")}')


if __name__ == '__main__':
    main()
