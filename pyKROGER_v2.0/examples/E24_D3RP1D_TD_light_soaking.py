"""E24: light soaking of the E22 wafer with pyKROGER.D3RP1D-TD.

The workflow of the ASU device solvers for metastability (stress the device
for a long time while its defects move, then "measure" its characteristics
on the electronic time scale with the defect configuration fixed), with
the device protocols of Driftfusion (light J-V, C-V from small-signal
impedance).  The made-up AB wafer of E22 (p-type, 1e16 cm^-3 fixed
acceptors, 0.9e16 cm^-3 mobile interstitial donors, midgap-pinned left
contact = Schottky contact for holes, ohmic right contact) is illuminated
through the left contact (1e17 photons cm^-2 s^-1, alpha = 1e4 cm^-1).

1) equilibrate in the dark (D3RP1D, as E22);
2) measure with the donors frozen (conditions.frozen_species_names): light
   J-V sweep (Voc, Jsc, fill factor) and dark C-V at 100 kHz (Mott-Schottky);
3) light soak at open circuit (series resistance 1e40 ohm on 1 cm^2) for 1e3 s:
   the photovoltage lowers the band bending and the donors move back
   toward the left contact;
4) measure again.
Checks: total current continuous; the J = 0 crossing of the frozen-donor
light J-V equals the open-circuit voltage of a frozen-donor open-circuit run;
the 100 kHz capacitance equals the quasi-static dQ/dV of the contact charge
(the holes follow 100 kHz); at the end of the soak the net donor flux
vanishes although M_i^+ and M_i^0 circulate (the photoelectrons turn M_i^+
into M_i^0 near the illuminated contact; M_i^0 diffuses away and is
ionized again in the dark bulk).
Run with --plot for the figure.
"""

import contextlib
import copy
import io
import sys

import numpy as np

import _setup  # noqa: F401
from pykroger import D3RP1D, D3RP1D_TD
from pykroger.d3rp import bias_table_cyclic_sweep, capacitance_voltage, hypothetical_ab
from pykroger.loops import report_check

PHOTON_FLUX = 1e17
ABSORPTION = 1e4
FROZEN = ['M_{i}^{+1}', 'M_{i}^{0}']


def quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


parameters = hypothetical_ab.default_parameters()
conditions, defects, rxns = hypothetical_ab.setup(parameters)
# the external circuit of the D3RP1D_TD runs: no series resistance, a 1 cm2 device
conditions.bias_series_resistance_ohm = 0.0
conditions.device_area_cm2 = 1.0
conditions.t_out = np.logspace(-12, 5, 18)
equilibrium = quiet(D3RP1D, conditions, defects, rxns)
q = conditions.q
eps = conditions.eps_r * conditions.eps0
names = list(equilibrium.names)
family_donor = list(equilibrium.fam_names).index('M_{i}')


def lit(base):
    lit_conditions = copy.deepcopy(base)
    lit_conditions.light_photon_flux_cm2_s = PHOTON_FLUX
    lit_conditions.light_absorption_cm = ABSORPTION
    return lit_conditions


def contact_charge(result):
    """Charge on the left contact (C/cm^2): eps*E at the first face."""
    P = result.prof[-1]
    x = P.x_um * 1e-4
    return -eps * (P.psi[1] - P.psi[0]) / (x[1] - x[0])


def measure(state, label):
    """Light J-V (0 -> +0.5 -> -0.8 -> 0 V at 10 V/s) and dark C-V with the donors frozen."""
    sweep = lit(conditions)
    sweep.frozen_species_names = FROZEN
    sweep.bias_times_s, sweep.bias_voltages_V = bias_table_cyclic_sweep(state.vR[-1], [0.5, -0.8], 10.0)
    sweep.t_out = sweep.bias_times_s[1:]
    jv = quiet(D3RP1D_TD, sweep, defects, rxns, start=state)
    currents = jv.currents
    down = (currents.t > sweep.bias_times_s[1]) & (currents.t <= sweep.bias_times_s[2])
    V = currents.V_applied[down]
    J = currents.J_total[down]
    k = int(np.flatnonzero(np.diff(np.sign(J)) != 0)[0])
    Voc = V[k] - J[k] * (V[k + 1] - V[k]) / (J[k + 1] - J[k])
    Jsc = float(np.interp(0.0, V[::-1], J[::-1]))
    power = -J * V
    fill_factor = np.max(power) / (Jsc * abs(Voc))
    dark = copy.deepcopy(conditions)
    dark.frozen_species_names = FROZEN
    cv = capacitance_voltage(dark, defects, rxns, state, [0.0, 0.2, 0.4, 0.6], 1e5, hold_s=1e-4)
    slope = np.polyfit(cv.V, 1 / cv.C ** 2, 1)[0]
    doping = 2 / (q * eps * slope)
    print(f'{label}: Voc = {Voc:+.4f} V, Jsc = {Jsc * 1e3:.3f} mA/cm2, FF = {fill_factor:.3f}, '
          f'C(0 V) = {cv.C[0] * 1e9:.2f} nF/cm2, Mott-Schottky doping = {doping:.3e} cm^-3')
    return dict(jv=jv, V=V, J=J, Voc=Voc, Jsc=Jsc, FF=fill_factor, cv=cv, doping=doping)


print('1-2) dark-equilibrated wafer, measured with the donors frozen')
before = measure(equilibrium, 'before soaking')

# open-circuit voltage of the frozen-donor wafer under light, for check (a)
open_circuit = lit(conditions)
open_circuit.frozen_species_names = FROZEN
open_circuit.bias_times_s = [0.0]
open_circuit.bias_voltages_V = [0.0]
open_circuit.bias_series_resistance_ohm = 1e40
open_circuit.t_out = np.logspace(-12, -3, 10)
frozen_open = quiet(D3RP1D_TD, open_circuit, defects, rxns, start=equilibrium)

# quasi-static capacitance at 0.2 V (donors frozen, dark), for check (b)
charges = []
for V_hold in (0.195, 0.205):
    hold = copy.deepcopy(conditions)
    hold.frozen_species_names = FROZEN
    hold.bias_times_s = [0.0, 0.0, 1e-4]
    hold.bias_voltages_V = [0.0, V_hold, V_hold]
    hold.t_out = [1e-4]
    charges.append(contact_charge(quiet(D3RP1D_TD, hold, defects, rxns, start=equilibrium)))
C_quasi_static = abs(charges[1] - charges[0]) / 0.01

print('3) light soak at open circuit for 1e3 s (donors mobile)')
soak = lit(conditions)
soak.bias_times_s = [0.0]
soak.bias_voltages_V = [0.0]
soak.bias_series_resistance_ohm = 1e40
soak.t_out = np.logspace(-12, 3, 31)
soaked = quiet(D3RP1D_TD, soak, defects, rxns, start=equilibrium)
print(f'   open-circuit voltage: {soaked.vR[1]:+.4f} V at {soaked.t[1]:.0e} s, {soaked.vR[-1]:+.4f} V after {soaked.t[-1]:.0e} s')
after = measure(soaked, 'after soaking ')

print('\nchecks')
for label, result in (('J-V before', before['jv']), ('soak', soaked), ('J-V after', after['jv'])):
    report_check(f'continuity error of the total current, {label}', np.max(result.currents.continuity_error), 1e-8)
report_check('|Voc(J-V) - V(open circuit)| (V), frozen donors', abs(before['Voc'] - frozen_open.vR[-1]), 2e-3)
report_check('C(100 kHz) / C(quasi-static dQ/dV) - 1 at 0.2 V', abs(before['cv'].C[1] / C_quasi_static - 1), 1e-2)
trapezoid = getattr(np, 'trapezoid', None) or np.trapz
P = soaked.prof[-1]
ionized = P.flux[:, names.index('M_{i}^{+1}')]
neutral = P.flux[:, names.index('M_{i}^{0}')]
report_check('net donor flux / circulating M_i^+ flux at the end of the soak (all faces)',
             np.max(np.abs(ionized + neutral)) / np.max(np.abs(ionized)), 1e-4)
print(f'  circulating donor flux: M_i^+ {ionized[-1]:+.3e}, M_i^0 {neutral[-1]:+.3e} cm^-2 s^-1 at the right contact')
left_region = soaked.prof[-1].x_um < 0.5
moved = trapezoid(
    soaked.prof[-1].Cfam[left_region, family_donor] - soaked.prof[0].Cfam[left_region, family_donor],
    soaked.prof[-1].x_um[left_region] * 1e-4)
print(f'  donors moved into the first 0.5 um during the soak: {moved:.3e} cm^-2')
print(f'  Voc {before["Voc"]:+.4f} -> {after["Voc"]:+.4f} V, FF {before["FF"]:.3f} -> {after["FF"]:.3f}, '
      f'Mott-Schottky doping {before["doping"]:.3e} -> {after["doping"]:.3e} cm^-3')

if __name__ == '__main__' and '--plot' in sys.argv:
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for label, data in (('before soaking', before), ('after soaking', after)):
        axes[0].plot(data['V'], data['J'] * 1e3, label=label)
        axes[1].plot(data['cv'].V, 1 / data['cv'].C ** 2, 'o-', label=label)
    axes[0].axhline(0, color='k', linewidth=0.5)
    axes[0].set(xlabel='V (left vs right contact, V)', ylabel='J (mA/cm2)', title='light J-V, donors frozen',
                ylim=(-2 * before['Jsc'] * 1e3, 1.5 * before['Jsc'] * 1e3))
    axes[1].set(xlabel='V (V)', ylabel='1/C^2 (cm^4/F^2)', title='dark C-V at 100 kHz, donors frozen')
    for k in (0, 10, 20, len(soaked.prof) - 1):
        P = soaked.prof[k]
        axes[2].semilogy(P.x_um, np.maximum(P.Cfam[:, family_donor], 1), label=f't = {soaked.t[k]:.0e} s')
    axes[2].set(xlim=(0, 1.5), ylim=(1e10, 2e16), xlabel='x (um)', ylabel='M_i (cm^-3)', title='donors during the soak')
    for axis in axes:
        axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig('E24_D3RP1D_TD_light_soaking.png', dpi=130)
    plt.show()
