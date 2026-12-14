"""E23: the E22 wafer under an applied bias (pyKROGER.D3RP1D-TD, pykroger.D3RP1D_TD).

The made-up AB semiconductor of E22 (p-type: 1e16 cm^-3 fixed acceptors,
0.9e16 cm^-3 interstitial donors with mobility 10 cm2/Vs; left contact
pinned at midgap = a Schottky contact for holes, blocking for the donors;
right contact ohmic, holding the donors at 0.9e16 cm^-3).  The wafer is
first equilibrated with D3RP1D (as in E22); every run here starts from that
state.  V is the potential of the left contact relative to the right one,
so V < 0 is forward bias for this p-type Schottky diode; J > 0 flows from
the left contact through the wafer to the right one.

1) cyclic J-V sweeps 0 -> +1 V -> -1.2 V -> 0 at 1, 1e3 and 1e6 V/s, and at
   1 V/s with the donors frozen in place (conditions.frozen_species_names)
   and without site exclusion.
   In forward bias the hole current drifts the donors to the blocking left
   contact; at the slow rate they pile up there until the interstitial
   sites fill (site exclusion caps M_i at 5e22 cm^-3; without it the pile-up
   exceeds the number of sites), and the positive ionic layer limits the
   hole current.  Faster sweeps leave the ions behind (hysteresis).
2) a voltage step 0 -> +1 V (reverse): the displacement spike, the ionic
   current that empties a wider layer, and the decay to the reverse
   saturation current.
Checks: total current continuous across the wafer (every step of every
run), J = 0 at zero bias, the donors reach Boltzmann equilibrium in the
reverse-bias steady state (no ionic current), the donor total changes only
by the current through the right contact, ideality 1 of the frozen-ion
forward current, the site cap.
Run with --plot for the figures.
"""

import contextlib
import io
import sys
import time

import numpy as np

import _setup  # noqa: F401
from pykroger import D3RP1D, D3RP1D_TD
from pykroger.d3rp import bias_table_cyclic_sweep, bias_table_steps, hypothetical_ab
from pykroger.loops import report_check


trapezoid = getattr(np, 'trapezoid', None) or np.trapz


def quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


parameters = hypothetical_ab.default_parameters()
conditions, defects, rxns = hypothetical_ab.setup(parameters)
conditions.t_out = np.logspace(-12, 5, 18)
equilibrium = quiet(D3RP1D, conditions, defects, rxns)
kT = conditions.kB * conditions.T_anneal
q = conditions.q
names = list(equilibrium.names)
i_e = names.index('e^{-}')
i_h = names.index('h^{+}')
i_donor = names.index('M_{i}^{+1}')
family_donor = list(equilibrium.fam_names).index('M_{i}')
sites = parameters.interstitial_site_density_cm3
print(f'equilibrated wafer: V = {equilibrium.vR[-1]:+.1e} V after {equilibrium.t[-1]:.0e} s')

all_runs = []

# 1) cyclic sweeps
V_turns = [1.0, -1.2]
sweeps = {}
for label, rate, frozen, exclusion in (('1 V/s', 1.0, False, True), ('1e3 V/s', 1e3, False, True),
                                       ('1e6 V/s', 1e6, False, True), ('1 V/s, frozen donors', 1.0, True, True),
                                       ('1 V/s, no site exclusion', 1.0, False, False)):
    run_conditions, run_defects, run_rxns = quiet(hypothetical_ab.setup, parameters)
    if frozen:
        run_conditions.frozen_species_names = ['M_{i}^{+1}', 'M_{i}^{0}']
    if not exclusion:
        run_conditions.site_exclusion_site_types = []
    times, voltages = bias_table_cyclic_sweep(0.0, V_turns, rate)
    run_conditions.bias_times_s = times
    run_conditions.bias_voltages_V = voltages
    run_conditions.bias_series_resistance_ohm = 0.0   # no series resistance, a 1 cm2 device
    run_conditions.device_area_cm2 = 1.0
    run_conditions.t_out = np.unique(np.concatenate([np.linspace(0, times[-1], 41)[1:], times[1:]]))
    tic = time.time()
    result = quiet(D3RP1D_TD, run_conditions, run_defects, run_rxns, start=equilibrium)
    sweeps[label] = result
    all_runs.append((f'sweep {label}', result))
    donor_max = max(np.max(P.Cfam[:, family_donor]) for P in result.prof)
    print(f'sweep {label:<26s}: {result.nsteps:4d} steps, {time.time() - tic:4.1f} s, largest M_i {donor_max:.2e} cm^-3')

# 2) voltage step to reverse bias
step_conditions, _, _ = quiet(hypothetical_ab.setup, parameters)
step_conditions.bias_times_s, step_conditions.bias_voltages_V = bias_table_steps([1e-6], [1.0])
step_conditions.bias_series_resistance_ohm = 0.0   # no series resistance, a 1 cm2 device
step_conditions.device_area_cm2 = 1.0
step_conditions.t_out = np.concatenate([[1e-6], 1e-6 + np.logspace(-12, 2, 29)])
step = quiet(D3RP1D_TD, step_conditions, defects, rxns, start=equilibrium)
all_runs.append(('step 0 -> +1 V', step))
print(f'step 0 -> +1 V: {step.nsteps} steps')

print('\n(a) current continuity and zero bias')
for label, result in all_runs:
    report_check(f'continuity error of the total current, {label}', np.max(result.currents.continuity_error), 1e-8)
last_before_step = np.flatnonzero(step.currents.t <= 1e-6)[-1]
report_check('|J| at V = 0 at the end of the 1 us hold (A/cm2)', abs(step.currents.J_total[last_before_step]), 1e-12)

print('\n(b) reverse-bias steady state (step, last output): donors in Boltzmann equilibrium')
P = step.prof[-1]
donor = P.C[:, i_donor]
occupied = P.Cfam[:, family_donor] / sites
eta = np.log(np.maximum(donor, 1e-300)) - np.log(1 - occupied) + P.psi / kT    # electrochemical potential of M_i^+ (kBT)
present = donor > 1e8
report_check('spread of ln c + gamma + q psi/kBT of M_i^+ (c > 1e8 cm^-3)', np.ptp(eta[present]), 1e-5)
print(f'  reverse current at +1 V: {step.currents.J_total[-1]:.3e} A/cm2 (holes '
      f'{step.currents.J_species_left[-1, i_h]:.3e}, electrons {step.currents.J_species_left[-1, i_e]:.3e})')

print('\n(c) donor balance: change of the M_i content = -integral of the M_i flux through the right contact')
for label in ('1e3 V/s', '1e6 V/s'):
    result = sweeps[label]
    currents = result.currents
    t = np.concatenate([[0.0], currents.t])
    donor_right = currents.flux_right[:, i_donor] + currents.flux_right[:, names.index('M_{i}^{0}')]
    flux_right = np.concatenate([[0.0], donor_right])
    leaving = currents.transferred_right[-1, [i_donor, names.index('M_{i}^{0}')]].sum()
    change = result.areal_fam[family_donor, -1] - result.areal_fam[family_donor, 0]
    scale = trapezoid(np.abs(flux_right), t)
    report_check(f'|change + leaving| / integral of |flux| ({label})', abs(change + leaving) / max(scale, 1e-300), 1e-6)

print('\n(d) forward current with frozen donors: ideality n = (1/kT) dV/d ln|J|')
frozen = sweeps['1 V/s, frozen donors'].currents
forward = (frozen.t > frozen.t[np.argmax(frozen.V_applied)]) & (frozen.V_applied < -0.15) & (frozen.V_applied > -0.35)
slope = np.polyfit(-frozen.V_applied[forward], np.log(np.abs(frozen.J_total[forward])), 1)[0]
ideality = 1 / (kT * slope)
report_check('|n - 1| between -0.15 and -0.35 V', abs(ideality - 1), 0.1)
print(f'  n = {ideality:.3f}')

print('\n(e) site exclusion: donors at the blocking contact in forward bias (1 V/s)')
slow = sweeps['1 V/s']
donor_max = max(np.max(P.Cfam[:, family_donor]) for P in slow.prof)
report_check('largest M_i / interstitial site density <= 1', donor_max / sites, 1)
report_check('the cap is active: 1 - largest M_i / site density < 0.5', 1 - donor_max / sites, 0.5)
unlimited = max(np.max(P.Cfam[:, family_donor]) for P in sweeps['1 V/s, no site exclusion'].prof)
print(f'  largest M_i = {donor_max:.2e} cm^-3 = {donor_max / sites:.0%} of the interstitial sites '
      f'(without site exclusion: {unlimited:.2e} cm^-3 = {unlimited / sites:.0%})')
for label in sweeps:
    currents = sweeps[label].currents
    k = int(np.argmin(np.abs(currents.V_applied + 1.2)))
    print(f'  J at -1.2 V, {label:<26s}: {currents.J_total[k]:+.3e} A/cm2')

if __name__ == '__main__' and '--plot' in sys.argv:
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for (label, result), style in zip(sweeps.items(), ('-', '-', '-', '--', ':')):
        currents = result.currents
        axes[0].semilogy(currents.V_applied, np.abs(currents.J_total), style, label=label)
    axes[0].set(xlabel='V (left vs right contact, V)', ylabel='|J| (A/cm2)', title='cyclic J-V sweeps', ylim=(1e-12, 1e2))
    axes[0].legend(fontsize=8)
    sweep_times = slow.t
    turns = bias_table_cyclic_sweep(0.0, V_turns, 1.0)[0]
    shown = [0, int(np.argmin(np.abs(sweep_times - turns[1]))), int(np.argmin(np.abs(sweep_times - 0.5 * (turns[1] + turns[2])))),
             int(np.argmin(np.abs(sweep_times - turns[2]))), len(sweep_times) - 1]
    for k in shown:
        P = slow.prof[k]
        axes[1].loglog(P.x_um + 1e-4, np.maximum(P.Cfam[:, family_donor], 1),
                       label=f't = {sweep_times[k]:.2f} s, V = {slow.V_applied[k]:+.2f} V')
    axes[1].axhline(sites, color='k', linestyle=':', label='interstitial sites')
    axes[1].set(xlim=(1e-4, 10), ylim=(1e8, 1e23), xlabel='x + 1e-4 (um)', ylabel='M_i (cm^-3)',
                title='donors during the 1 V/s sweep')
    axes[1].legend(fontsize=7)
    currents = step.currents
    after = currents.t > 1e-6
    t_after = currents.t[after] - 1e-6
    axes[2].loglog(t_after, np.abs(currents.J_displacement_left[after]), label='displacement (left face)')
    axes[2].loglog(t_after, np.abs(currents.J_species_left[after, i_h]), label='holes (left face)')
    middle = [int(np.argmin(np.abs(P.x_face_um - 0.5))) for P in step.prof]
    t_out = step.t[1:] - 1e-6
    ion_middle = [abs(P.J_species[j, i_donor]) for P, j in zip(step.prof[1:], middle[1:])]
    axes[2].loglog(t_out[t_out > 0], np.array(ion_middle)[t_out > 0], 'o', label='M_i^+ at x = 0.5 um')
    axes[2].loglog(t_after, np.abs(currents.J_total[after]), 'k--', label='total')
    axes[2].set(xlabel='t after the step (s)', ylabel='|J| (A/cm2)', title='step 0 -> +1 V')
    axes[2].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig('E23_D3RP1D_TD.png', dpi=130)
    plt.show()
