"""Writes version 13 of the Ag_TID_sim problem with the Ga of each dipole
escaping into the metal (Ag_TID_sim_v13e<k>_problem.json).

Two-way capture (ag_tid_sim_v13_two_way_make_problem.py) changed nothing: a
Ga_i^3+ given back by a dipole is driven straight back to the contact and
taken again, so the number of dipoles is the Ga that arrived.  Mike, Dec 15:
"yes add the escape into the metal with delayed kinetics".  Here each Ga
dipole passes its Ga into the metal and frees its site, first order with a
time constant ESCAPE_TIME_S (the measured decay time, 320 s):
    Ga_{dip}^{0}@sheet -> Ga@metal + Dip_site@sheet
    (arrhenius, k0 = 1/ESCAPE_TIME_S s^-1, irreversible: the metal takes Ga
    for good; metal_mu_eV Ga = 0, the reference of cs_Eform)
so the dipoles, and the barrier lowering, follow the Ga arriving at the
contact with a delay of about ESCAPE_TIME_S.  The capture stays one-way
(version 13), beam generation 0.2 times v11 (beam-on about 74x the dark
current), dipole strengths 10, 15 and 20 times version 13.

Run each with ag_tid_sim_v12_run.py v13e1 (... v13e3).

Result (Dec 15, ratios to the dark current 1.16e-11 A/cm2): the dipoles
hold only about 2e9 cm^-2 (the Ga arriving, about 5e6 cm^-2 s^-1 after the
shutter closes, times 320 s), a few mV, so the current only decays: 81, 88
and 96x at shutter close to about 1.5x at 1e4 s.  The measured peak (1.5e4x
about 1000 s after close) would need about 0.25 eV, about 8e10 cm^-2 of
dipoles at 20x strength at once, so about 1e11 cm^-2 of Ga reaching the
contact within about 1000 s, some 45 times the Ga flux here.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ag_tid_sim_v12_make_problem as v12  # noqa: E402
import ag_tid_sim_v13_make_problem as v13  # noqa: E402
import ag_tid_sim_v13_ratio_make_problem as ratio  # noqa: E402
from pykroger.d3rp.problem import load_problem, save_problem  # noqa: E402

ESCAPE_TIME_S = 320.0
STRENGTH_FACTORS = [10, 15, 20]


def escape_interface(Ec):
    """The Ga dipoles of version 13 with the escape of their Ga into the metal."""
    entry = v13.dipole_interface(Ec)
    entry['metal_mu_eV'] = {'Ga': 0.0}
    entry['reactions'].append(dict(name='Ga of a dipole escapes into the metal',
                                   reactant_names=['Ga_{dip}^{0}@sheet'],
                                   product_names=['Ga@metal', 'Dip_site@sheet'],
                                   rate_type='arrhenius', k0=1.0 / ESCAPE_TIME_S, kb_mode='irreversible'))
    return entry


def main():
    base_separation_nm = v13.DIPOLE_SEPARATION_NM
    for k, factor in enumerate(STRENGTH_FACTORS, start=1):
        version = f'v13e{k}'
        v13.DIPOLE_SEPARATION_NM = base_separation_nm * factor
        v12.build(version, escape_interface,
                  f'Ag_TID_sim_v13 with the Ga of each dipole escaping into the metal ({ESCAPE_TIME_S:g} s), beam '
                  f'generation times {ratio.GENERATION_FACTOR:g}, dipole strength times {factor} (separation '
                  f'{v13.DIPOLE_SEPARATION_NM:g} nm, an effective value)')
        path = os.path.join(v12.HERE, f'Ag_TID_sim_{version}_problem.json')
        problem, _folder = load_problem(path)
        for stage in problem.stages:
            if stage.get('light_photon_flux_cm2_s', 0):
                stage.light_photon_flux_cm2_s = stage.light_photon_flux_cm2_s * ratio.GENERATION_FACTOR
        save_problem(path, problem)
    v13.DIPOLE_SEPARATION_NM = base_separation_nm


if __name__ == '__main__':
    main()
