"""
Schottky diode: current and capacitance
=======================================

A metal on 5 um of n-type semiconductor (1e16 cm\\ :sup:`-3` donors),
barrier height :math:`\\phi_B` = 0.8 eV, ohmic back contact.

**Current: thermionic emission and diffusion.**  Electrons cross the
depletion region by drift and diffusion and enter the metal by thermionic
emission over the barrier.  Crowell and Sze combined the two (Solid-State
Electron. 9, 1035 (1966), https://doi.org/10.1016/0038-1101(66)90127-4;
Sze and Ng, *Physics of Semiconductor Devices*, 3rd ed., Wiley (2006),
ch. 3, https://doi.org/10.1002/0470068329):

.. math::

    J = \\frac{q N_c v_R}{1 + v_R/v_D}
        \\exp\\left(-\\frac{q\\phi_B}{kT}\\right)
        \\left[\\exp\\left(\\frac{qV}{kT}\\right) - 1\\right],
    \\qquad v_R = \\frac{A^* T^2}{q N_c}, \\quad v_D \\approx \\mu E_m ,

with :math:`A^* = 120.17\\,m^*/m_0` A cm\\ :sup:`-2` K\\ :sup:`-2` (the
Richardson constant) and :math:`E_m` the field at the metal.  Pure
thermionic emission (Bethe) is the limit :math:`v_D \\gg v_R`; here
:math:`v_R/v_D \\approx 0.4`, so the diffusion term matters.

**Capacitance: Mott-Schottky.**  The depletion charge gives

.. math::

    \\frac{1}{C^2} = \\frac{2\\,(V_{bi} - V - kT/q)}{q\\,\\varepsilon\\,N_D},

so the slope of :math:`1/C^2` against :math:`V` gives the doping and its
intercept the built-in potential.

The contact uses ``conditions.schottky_thermionic_emission_contact``.  Its
image-force lowering of the barrier is made negligible here
(``schottky_ifl_eps_r`` very large), because the formula above has none;
see the note at the end.
"""

import contextlib
import copy
import io

import matplotlib.pyplot as plt
import numpy as np

from pykroger import D3RP1D_TD
from pykroger.d3rp import capacitance_voltage, hypothetical_ab


def quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


parameters = hypothetical_ab.default_parameters()
parameters.acceptor_total_cm3 = 1e5               # the material's own dopants: negligible
parameters.donor_total_cm3 = 1e5
parameters.donor_mobility_cm2_Vs = 0.0
parameters.right_donor_concentration_cm3 = 1e5
conditions, defects, rxns = quiet(hypothetical_ab.setup, parameters)
del conditions['thickness_um']
ND = 1e16
phi_B = 0.8
conditions.layers = [dict(name='n', thickness_um=5.0, donor_density_cm3=ND)]
conditions.EFs_ref = ['Ec', 'bulk']               # left: metal, E_c - E_F = phi_B; right: ohmic
conditions.EFs_left_eV = phi_B
conditions.schottky_thermionic_emission_contact = True
conditions.schottky_ifl_eps_r = 1e12              # image-force lowering made negligible
conditions.carrier_surface_velocity_left_cm_s = [np.nan, np.nan]   # band carriers: set by thermionic emission
conditions.carrier_vsat_cm_s = [np.nan, np.nan]   # NaN: velocity saturation off on purpose (no warning)
conditions.carrier_vsat_beta = [np.nan, np.nan]
conditions.bias_series_resistance_ohm = 0.0
conditions.device_area_cm2 = 1.0
conditions.steady_state = True                    # 1D.SS


def steady(V):
    run = copy.deepcopy(conditions)
    run.bias_times_s = [0.0]
    run.bias_voltages_V = [V]
    run.t_out = [1e-9, 1e-6]
    return quiet(D3RP1D_TD, run, defects, rxns, accept_warnings=True)


q = conditions.q
kT = conditions.kB * 300
eps = conditions.eps_r * conditions.eps0
Nc = parameters.Nc_cm3
mu = parameters.electron_mobility_cm2_Vs
A_star = 120.17 * parameters.electron_thermal_mass
v_R = A_star * 300 ** 2 / (q * Nc)
Vbi = phi_B - kT * np.log(Nc / ND)
print(f'v_R = {v_R:.3e} cm/s, V_bi = {Vbi:.4f} V')

# %%
# Current against voltage
# -----------------------
#
# Positive V is forward bias (metal positive).

voltages = np.concatenate([np.arange(-1.0, 0.0, 0.25), np.arange(0.05, 0.45, 0.05)])
J_solved = np.array([steady(V).currents.J_total[-1] for V in voltages])


def crowell_sze(V):
    E_m = np.sqrt(2 * q * ND * (Vbi - V - kT) / eps)
    return q * Nc * v_R / (1 + v_R / (mu * E_m)) * np.exp(-phi_B / kT) * (np.exp(V / kT) - 1)


def thermionic(V):
    return A_star * 300 ** 2 * np.exp(-phi_B / kT) * (np.exp(V / kT) - 1)


J_cs = crowell_sze(voltages)
for V, a, b in zip(voltages, J_solved, J_cs):
    print(f'V = {V:+.2f} V: J = {a:+.4e} A/cm2, Crowell-Sze {b:+.4e}, ratio - 1 = {a / b - 1:+.3f}')

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.semilogy(voltages, np.abs(J_solved), 'o', label='pyKROGER (1D.SS)')
ax.semilogy(voltages, np.abs(J_cs), '-', label='Crowell and Sze (1966)')
ax.semilogy(voltages, np.abs(thermionic(voltages)), ':', label='thermionic emission alone')
ax.set_xlabel('Bias (V)')
ax.set_ylabel('|J| (A cm$^{-2}$)')
ax.legend()
ax.grid(True, which='both', alpha=0.4)
fig.tight_layout()

# %%
# Mott-Schottky plot at 100 kHz
# -----------------------------
#
# ``capacitance_voltage`` holds each DC bias, then adds a 5 mV sine and
# takes the capacitance from the small-signal admittance.

zero = steady(0.0)
reverse = [0.0, -0.5, -1.0, -1.5, -2.0]
cv = quiet(capacitance_voltage, conditions, defects, rxns, zero, reverse, 1e5, hold_s=1e-4, accept_warnings=True)
slope, intercept = np.polyfit(cv.V, 1 / cv.C ** 2, 1)
N_fit = -2 / (q * eps * slope)
V_intercept = -intercept / slope
print(f'Mott-Schottky doping {N_fit:.4e} cm^-3 (ratio - 1 = {N_fit / ND - 1:+.4f})')
print(f'1/C^2 intercept {V_intercept:.4f} V; V_bi - kT/q = {Vbi - kT:.4f} V')

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(cv.V, 1 / cv.C ** 2, 'o', label='pyKROGER, 100 kHz')
V_line = np.linspace(-2.0, V_intercept, 50)
ax.plot(V_line, slope * V_line + intercept, '-', label=f'fit: $N_D$ = {N_fit:.3e} cm$^{{-3}}$')
ax.set_xlabel('Bias (V)')
ax.set_ylabel('$1/C^2$ (cm$^4$ F$^{-2}$)')
ax.legend()
ax.grid(True, alpha=0.4)
fig.tight_layout()

# %%
# Results, and the note on image-force lowering
# ---------------------------------------------
#
# * The current follows Crowell and Sze to within 0.4 % in reverse bias
#   and 3.5 % at 0.4 V forward; pure thermionic emission would overestimate it by the
#   factor :math:`1 + v_R/v_D \\approx 1.4`.  The small remaining
#   difference grows with forward bias, where the formula's
#   :math:`v_D \\approx \\mu E_m` (a depletion-approximation estimate)
#   becomes less accurate as the field falls.
# * The Mott-Schottky slope gives the doping to 1 % (the depletion edge is
#   not abrupt) and the intercept gives :math:`V_{bi} - kT/q` to 0.1 mV.
#
# **Image-force lowering.**  With a real ``schottky_ifl_eps_r``, pyKROGER
# lowers the barrier by :math:`\\Delta\\phi = \\sqrt{qE/(4\\pi\\varepsilon)}`
# in the emission term only.  Crowell and Sze lower it in the whole
# current, i.e. the factor :math:`\\exp(q\\Delta\\phi/kT)` multiplies both
# the emission and the diffusion terms.  The two agree when
# :math:`v_R \\ll v_D` (high fields, as in most wide-gap Schottky diodes
# under reverse bias) and differ here, where :math:`v_R/v_D \\approx 0.4`,
# by about 35 %.  This difference is under review.
