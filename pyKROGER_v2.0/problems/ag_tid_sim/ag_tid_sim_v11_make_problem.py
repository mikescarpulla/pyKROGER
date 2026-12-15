"""Writes version 11 of the Ag_TID_sim problem (Ag_TID_sim_v11_problem.json).

Made from version 10 (Ag_TID_sim_v10_problem.json, ag_tid_sim_v10_make_problem.py)
with these changes and nothing else:

- the defect of the fictitious element X is a donor-like electron trap
  X_{trap} (+1/0) at Ec - 0.80 eV (Ec of the band model at 300 K), immobile,
  2e15 cm^-3 in both layers (fixed total of X; v10: 0).  The level and
  density are those of the deep electron traps of the ion-strike study
  (Ec - 0.80 to 0.90 eV, 2e15 cm^-3), the only traps there that gave a
  delayed rise of the leakage
- its capture cross sections 1e-15 cm2 for e- on X^+ (attractive) and for h+
  on X^0 (neutral), the rule for a zero or attractive charge (emission by
  detailed balance); it has no reaction with STH1
- stage 1 is the steady state under the ion beam at -100 V (solver 1D.SS,
  steady_state true): both have been on for a long time before t = 0.  The
  beam is a uniform generation of 1.71e13 electron-hole pairs cm^-3 s^-1
  through the 9 um (light with absorption 1 cm^-1 and a photon flux of
  1.71e13 cm^-2 s^-1 from the Schottky side), the rate that gives a beam-on
  leakage of about 1e-6 A/cm2 at -100 V, as measured (the current at the
  Schottky face of the steady state: 0.95e-6 at 1.7e13, 1.13e-6 at 1.75e13;
  the ion-strike study's 1.2e14 gives 2.3e-2 here).  No voltage ramp: the
  steady state solver finds the state at -100 V from the equilibrium at 0 V
  (by Newton, by continuation in the drive, or by time integration when
  both fail)
- stage 2 closes the shutter (no generation) at -100 V and runs to 1e4 s,
  as in the measurement (t = 0 is the beam-on steady state at shutter close)

The databases are written as Ag_TID_sim_v11_defects.json (from the v1 defect
database) and Ag_TID_sim_v11_rxns.json (from the v3 reaction database, used
by v10: its two SRH reactions use the same chargestate slots,
X^+ + e- -> X^0 and X^0 + h+ -> X^+).  Everything else as v10.  Run with
ag_tid_sim_v11_run.py, or with KROGER (problems/Ag_TID_sim/Ag_TID_sim_v11_run.m,
the same file).
MATLAB twin: KROGER/problems/Ag_TID_sim/Ag_TID_sim_v11_make_problem.m
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src'))

from pykroger.d3rp.problem import load_problem, problem_conditions, save_problem  # noqa: E402
from pykroger.io import DATABASE_MATRIX_FIELDS, read_kroger_json, write_kroger_json  # noqa: E402
from pykroger.kinetics.diffusion import kinetic_band_params  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

# the changes from version 10
TRAP_DEPTH_EV = 0.80
TRAP_DENSITY_CM3 = 2e15
ELECTRON_CAPTURE_SIGMA_CM2 = 1e-15
HOLE_CAPTURE_SIGMA_CM2 = 1e-15
BEAM_GENERATION_CM3_S = 1.71e13
BEAM_ABSORPTION_CM = 1.0
BIAS_V = -100.0
RENAMED = {'D_{mid}': 'X_{trap}', 'D_{mid}^{+1}': 'X_{trap}^{+1}', 'D_{mid}^{0}': 'X_{trap}^{0}'}


def main():
    problem, _folder = load_problem(os.path.join(HERE, 'Ag_TID_sim_v10_problem.json'))
    conditions = problem_conditions(problem, HERE)[0]
    bands = kinetic_band_params(conditions.T_anneal, conditions)
    level = bands.Ec - TRAP_DEPTH_EV

    # defect database: the v1 donor D_{mid} (+1/0) renamed and moved to Ec - 0.80 eV
    source = read_kroger_json(os.path.join(HERE, 'Ag_TID_sim_defects.json'))
    defects = source.defects
    neutral = defects.cs_Eform[1]
    defects.defect_names = [RENAMED['D_{mid}']]
    defects.cs_names = [RENAMED['D_{mid}^{+1}'], RENAMED['D_{mid}^{0}']]
    defects.cs_Eform = np.array([neutral - level, neutral])
    source.description = ('Ag_TID_sim_v11 defect database (Ag_TID_sim_v11_make_problem.m): the donor-like electron '
                          'trap X_{trap} (+1/0) at Ec - 0.80 eV at 300 K')
    write_kroger_json(os.path.join(HERE, 'Ag_TID_sim_v11_defects.json'), source, DATABASE_MATRIX_FIELDS)
    print(f'X_{{trap}} (+1/0) level {level:.4f} eV above the VBM, Ec - {bands.Ec - level:.4f} eV')

    # reaction database: v3 (used by v10) with the trap's names and cross sections
    source = read_kroger_json(os.path.join(HERE, 'Ag_TID_sim_v3_rxns.json'))
    rxns = source.rxns
    names = list(rxns.rxn_names)
    for old in ('D_{mid}^{+1}', 'D_{mid}^{0}', 'D_{mid}'):
        names = [n.replace(old, RENAMED[old]) for n in names]
    rxns.rxn_names = names
    for field in ('reactant_names', 'product_names'):
        rxns[field] = [[RENAMED.get(n, n) for n in row] for row in rxns[field]]
    electron_capture = rxns.rxn_category.index('SRH_e')
    hole_capture = rxns.rxn_category.index('SRH_h')
    rxns.sigma[electron_capture] = ELECTRON_CAPTURE_SIGMA_CM2
    rxns.sigma[hole_capture] = HOLE_CAPTURE_SIGMA_CM2
    rxns.notes[electron_capture] = f'Ag_TID_sim_v11: sigma = {ELECTRON_CAPTURE_SIGMA_CM2:g} cm2 (attractive)'
    rxns.notes[hole_capture] = f'Ag_TID_sim_v11: sigma = {HOLE_CAPTURE_SIGMA_CM2:g} cm2 (neutral)'
    rxns.defects_file = 'Ag_TID_sim_v11_defects.json'
    source.description = ('Ag_TID_sim_v11 reaction database (Ag_TID_sim_v11_make_problem.m): Ag_TID_sim_v3_rxns.json '
                          'for the electron trap X_{trap}, sigma 1e-15 cm2 (e-) and 1e-15 cm2 (h+)')
    write_kroger_json(os.path.join(HERE, 'Ag_TID_sim_v11_rxns.json'), source, DATABASE_MATRIX_FIELDS)
    print('\n'.join(rxns.rxn_names))

    # problem: v10 with the new databases, 2e15 cm^-3 of the trap and the two stages
    problem.name = 'Ag_TID_sim_v11'
    problem.description = (
        'Ag_TID_sim_v10 with 2e15 cm^-3 of a donor-like electron trap X_{trap} (+1/0) at Ec - 0.80 eV (sigma 1e-15 '
        'cm2 for e- and h+, no reaction with STH1); stage 1: steady state (1D.SS) at -100 V under a uniform beam '
        'generation of 1.71e13 pairs cm^-3 s^-1 (beam-on leakage about 1e-6 A/cm2) through the 9 um; stage 2: beam off at -100 V to 1e4 s')
    problem.defects_file = 'Ag_TID_sim_v11_defects.json'
    problem.rxns_file = 'Ag_TID_sim_v11_rxns.json'
    problem.solver = '1D.TD'
    problem.initial_conditions.fixed_element_concs = TRAP_DENSITY_CM3
    for layer in problem.layers:
        layer.fixed_element_concs = TRAP_DENSITY_CM3
    resistance = problem.stages[0].bias_series_resistance_ohm
    dV_max = problem.stages[0].bias_dV_max
    beam_on = dict(name='steady state under the beam at -100 V', steady_state=True, output_times_s=[1e-3, 1.0],
                   bias_times_s=0.0, bias_voltages_V=BIAS_V, bias_dV_max=dV_max, bias_series_resistance_ohm=resistance,
                   light_photon_flux_cm2_s=BEAM_GENERATION_CM3_S / BEAM_ABSORPTION_CM,
                   light_absorption_cm=BEAM_ABSORPTION_CM, light_side='left')
    shutter_closed = dict(name='beam off at -100 V', output_times_s=10.0 ** (np.arange(-60, 41) / 10),
                          bias_times_s=0.0, bias_voltages_V=BIAS_V, bias_dV_max=dV_max,
                          bias_series_resistance_ohm=resistance)
    problem.stages = [beam_on, shutter_closed]
    save_problem(os.path.join(HERE, 'Ag_TID_sim_v11_problem.json'), problem)
    print(f'Saved {os.path.join(HERE, "Ag_TID_sim_v11_problem.json")}')


if __name__ == '__main__':
    main()
