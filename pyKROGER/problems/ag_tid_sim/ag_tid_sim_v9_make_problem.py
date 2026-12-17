"""Writes version 9 of the Ag_TID_sim problem (Ag_TID_sim_v9_problem.json).

Made from version 7 (Ag_TID_sim_v7_problem.json, ag_tid_sim_v7_make_problem.py)
with these changes and nothing else (the self-consistent Schottky barrier
current of README_D3RP.md):

- velocity saturation of every carrier (Caughey-Thomas,
  pykroger.d3rp.ga2o3.velocity_saturation): electrons v_sat = 1e7 cm/s from
  Ghosh and Singisetti, J. Appl. Phys. 122, 035702 (2017),
  doi:10.1063/1.4986174, with beta = 2 (a placeholder: none is published for
  beta-Ga2O3); holes and STH1 1e6 cm/s, beta = 1 (placeholders)
- schottky_thermionic_emission_contact = true: the velocities of the band
  electrons and holes at the Schottky contact are derived from thermionic
  emission over the image-force lowered barrier (v7: 1e7 and 10 cm/s given
  by hand; those entries are now NaN)
- schottky_tunneling_feedback = true: the electrons that tunnel through the
  barrier enter the solver at their exit points and their current is part of
  the total current (v7: the leakage was only post-processed)
- series resistance 1 ohm in every stage (v7: 0), on the device area of
  1 cm2, so the circuit limits the tunneling current

Everything else as v7.  Run with ag_tid_sim_v9_run.py, or with KROGER
(problems/Ag_TID_sim/Ag_TID_sim_v9_run.m, the same file).
MATLAB twin: KROGER/problems/Ag_TID_sim/Ag_TID_sim_v9_make_problem.m
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src'))

from pykroger.d3rp.ga2o3 import velocity_saturation  # noqa: E402
from pykroger.d3rp.problem import load_problem, save_problem  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

# the changes from version 7
SERIES_RESISTANCE_OHM = 1
DEVICE_AREA_CM2 = 1


def main():
    problem, _folder = load_problem(os.path.join(HERE, 'Ag_TID_sim_v7_problem.json'))
    carrier_names = list(problem.material.carrier_names)
    electron = carrier_names.index('e^{-}')
    hole = carrier_names.index('h^{+}')
    problem.name = 'Ag_TID_sim_v9'
    problem.description = (
        'Ag_TID_sim_v7 with the self-consistent Schottky contact: velocity saturation (electrons 1e7 cm/s, Ghosh and Singisetti 2017; holes and STH1 1e6 cm/s, placeholders), band-carrier contact velocities derived from thermionic emission over the image-force lowered barrier, tunneling through the barrier fed back into the solver, series resistance 1 ohm on 1 cm2; ion pairs added from 10 nm below the contact')
    vsat, beta = velocity_saturation(carrier_names)
    problem.material.carrier_vsat_cm_s = vsat
    problem.material.carrier_vsat_beta = beta
    problem.boundary_conditions.schottky_thermionic_emission_contact = True
    velocity = [float(value) for value in problem.boundary_conditions.carrier_surface_velocity_left_cm_s]
    velocity[electron] = float('nan')
    velocity[hole] = float('nan')
    problem.boundary_conditions.carrier_surface_velocity_left_cm_s = velocity
    problem.boundary_conditions.schottky_tunneling_feedback = True
    problem.mesh.device_area_cm2 = DEVICE_AREA_CM2
    for stage in problem.stages:
        stage.bias_series_resistance_ohm = SERIES_RESISTANCE_OHM
    save_problem(os.path.join(HERE, 'Ag_TID_sim_v9_problem.json'), problem)
    print(f'Saved {os.path.join(HERE, "Ag_TID_sim_v9_problem.json")}')


if __name__ == '__main__':
    main()
