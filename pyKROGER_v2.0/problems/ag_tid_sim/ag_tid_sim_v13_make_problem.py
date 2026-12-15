"""Writes version 13 of the Ag_TID_sim problem (Ag_TID_sim_v13_problem.json).

Made from version 12 (ag_tid_sim_v12_make_problem.py) with one change: the
Ga interstitials that reach the Schottky contact become interface dipoles
instead of interface states (Mike, Dec 15: "have the ga_i become interface
dipoles which lower the Shottky barrier").  Each Ga_i^3+ that arrives takes
a site at the contact and is screened by three electrons of the metal: the
ion and its image charge make a dipole of charge 3e and separation
DIPOLE_SEPARATION_NM, with net charge zero,
    Ga_{i}^{+3}@face + 3 e^{-}@metal + Dip_site@sheet -> Ga_{dip}^{0}@sheet
    (velocity 1 cm/s, irreversible, as v12).
The dipole layer steps the contact potential by q (3 n) d/(eps0 eps_r), with
n the dipole density (cm^-2), the positive end toward the semiconductor,
which lowers the Schottky barrier by the same amount (conditions.interfaces,
dipole_separation_nm, dipole_charge_e, dipole_eps_r).  d = 0.3 nm (about one
Ga-metal bond length, the distance between the ion and its image plane) and
eps_r = 1 (no screening in the gap) are upper-end choices for the lowering:
the step is 0.16 V per 1e12 cm^-2 of dipoles.  Everything else as v12.

Run with ag_tid_sim_v12_run.py v13, or with KROGER
(problems/Ag_TID_sim/Ag_TID_sim_v12_run.m with version = 'v13').
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ag_tid_sim_v12_make_problem as v12  # noqa: E402

DIPOLE_SEPARATION_NM = 0.3
DIPOLE_CHARGE_E = 3.0
DIPOLE_EPS_R = 1.0


def dipole_interface(_Ec):
    """The Ga dipoles at the Schottky contact (conditions.interfaces)."""
    return dict(
        name='Ga dipoles', location='left', reservoir='metal',
        sites=[dict(name='Dip_site', density_cm2=v12.DIT_SITES_CM2)],
        sheet_species=[dict(name='Ga_{dip}^{0}', charge=0, site='Dip_site', elements={'Ga': 1},
                            standard_energy_eV=0.0, dipole_separation_nm=DIPOLE_SEPARATION_NM,
                            dipole_charge_e=DIPOLE_CHARGE_E, dipole_eps_r=DIPOLE_EPS_R)],
        reactions=[dict(name='Ga_i taken at the contact as a dipole',
                        reactant_names=['Ga_{i}^{+3}@face', 'e^{-}@metal', 'Dip_site@sheet'],
                        reactant_stoichiometry=[1, 3, 1], product_names=['Ga_{dip}^{0}@sheet'],
                        rate_type='velocity', k0=v12.GA_CAPTURE_VELOCITY_CM_S, kb_mode='irreversible')])


def main():
    v12.build('v13', dipole_interface,
              'Ag_TID_sim_v12 with the Ga_i^3+ that reach the Schottky contact turned into interface dipoles (charge '
              '3e, separation 0.3 nm, eps_r 1: the ion and its image in the metal) instead of interface states; the '
              'dipoles lower the Schottky barrier by q 3 n d/(eps0 eps_r)')


if __name__ == '__main__':
    main()
