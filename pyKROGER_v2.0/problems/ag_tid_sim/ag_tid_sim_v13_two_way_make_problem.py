"""Writes version 13 of the Ag_TID_sim problem with the Ga dipole reaction
two-way (Ag_TID_sim_v13w<k>_problem.json).

In version 13 (ag_tid_sim_v13_make_problem.py) every Ga_i^3+ that reaches
the Schottky contact becomes a dipole for good (kb_mode 'irreversible'), so
the barrier only goes down and the current only climbs after the shutter
closes.  Mike, Dec 15: make it two-way ("yes do that"): here the reaction
keeps detailed balance (kb_mode 'DetailedBalance', the default), so a dipole
can give its Ga back as Ga_i^3+ at the face.

The back rate follows from the standard energy of the dipole species
(conditions.interfaces, d3rp.interface_reactions): per dipole,
    k_release = (k0 / N_site) N_Gai exp(-E_bind/kBT),
    E_bind = g(Ga_i^3+) + 3 E_F(contact) - g(Ga_dip) + 3 step,
with k0 = 1 cm/s, N_site = 1e14 cm^-2, N_Gai = 1.91e22 cm^-3 (the Ga_i
sites), g(Ga_i^3+) = -9.0175 eV at 300 K and E_F(contact) = Ec - 1.2 eV =
3.8612 eV (the Schottky barrier), so g(Ga_i^3+) + 3 E_F = 2.5661 eV, and
'step' the dipole step (V) at that moment: the dipoles raise the potential
at the face, which makes a Ga_i^3+ there dearer and binds the dipoles
harder as they build up.  E_bind (with no step) is set to BINDING_ENERGIES:
0.55 eV gives a release time 1/k_release of about 9 s and 0.64 eV about
300 s (the measured decay time is 320 s), before the step adds to it.

Beam generation 0.2 times the v11 rate (beam-on about 74x the dark current,
as ag_tid_sim_v13_ratio_make_problem.py), dipole strengths 10, 15 and 20
times version 13.  Run each with ag_tid_sim_v12_run.py v13w1 (... v13w6).

Result (Dec 15): the same currents as the one-way runs to 3 digits.  A
released Ga_i^3+ is driven straight back to the contact by the reverse-bias
field and taken again (about 1e9 cm^-3 at the face at most), and the Ga has
no other way out, so the number of dipoles is the number of Ga that arrived
whatever the binding energy; the dipole step also binds them harder.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ag_tid_sim_v12_make_problem as v12  # noqa: E402
import ag_tid_sim_v13_make_problem as v13  # noqa: E402
import ag_tid_sim_v13_ratio_make_problem as ratio  # noqa: E402
from pykroger.d3rp.problem import load_problem, save_problem  # noqa: E402

GA_I_AT_CONTACT_EV = -9.0175 + 3 * (5.0612 - 1.2)
STRENGTH_FACTORS = [10, 15, 20]
BINDING_ENERGIES_EV = [0.55, 0.64]


def main():
    base_separation_nm = v13.DIPOLE_SEPARATION_NM
    k = 0
    for factor in STRENGTH_FACTORS:
        for binding in BINDING_ENERGIES_EV:
            k += 1
            version = f'v13w{k}'
            v13.DIPOLE_SEPARATION_NM = base_separation_nm * factor

            def interface(Ec):
                entry = v13.dipole_interface(Ec)
                entry['sheet_species'][0]['standard_energy_eV'] = GA_I_AT_CONTACT_EV - binding
                entry['reactions'][0]['kb_mode'] = 'DetailedBalance'
                return entry

            v12.build(version, interface,
                      f'Ag_TID_sim_v13 with the Ga dipole reaction two-way (detailed balance, binding {binding:g} eV '
                      f'below a Ga_i^3+ at the contact), beam generation times {ratio.GENERATION_FACTOR:g}, dipole '
                      f'strength times {factor} (separation {v13.DIPOLE_SEPARATION_NM:g} nm, an effective value)')
            path = os.path.join(v12.HERE, f'Ag_TID_sim_{version}_problem.json')
            problem, _folder = load_problem(path)
            for stage in problem.stages:
                if stage.get('light_photon_flux_cm2_s', 0):
                    stage.light_photon_flux_cm2_s = stage.light_photon_flux_cm2_s * ratio.GENERATION_FACTOR
            save_problem(path, problem)
    v13.DIPOLE_SEPARATION_NM = base_separation_nm


if __name__ == '__main__':
    main()
