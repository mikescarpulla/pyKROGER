"""
Abrupt pn junction
==================

A pn junction made of two layers: 5 um of p-type (1e16 cm\\ :sup:`-3`
acceptors) on 5 um of n-type (1e16 cm\\ :sup:`-3` donors), ohmic contacts
on both faces.  The two results checked here are the oldest in
semiconductor device physics:

**Electrostatics** (the depletion approximation; Sze and Ng, *Physics of
Semiconductor Devices*, 3rd ed., Wiley (2006), ch. 2,
https://doi.org/10.1002/0470068329):

.. math::

    V_{bi} = \\frac{kT}{q}\\ln\\frac{N_A N_D}{n_i^2}, \\qquad
    W = \\sqrt{\\frac{2\\varepsilon}{q}\\,\\frac{N_A + N_D}{N_A N_D}
          \\left(V_{bi} - V - \\frac{2kT}{q}\\right)} .

**The ideal diode current** (Shockley, Bell Syst. Tech. J. 28, 435 (1949),
https://doi.org/10.1002/j.1538-7305.1949.tb03645.x), with minority carriers
recombining in the neutral regions and at the ohmic contacts:

.. math::

    J = J_0\\left[\\exp\\left(\\frac{qV}{kT}\\right) - 1\\right], \\quad
    J_0 = q n_i^2\\left[\\frac{D_n}{N_A L_n}\\coth\\frac{W_p}{L_n}
          + \\frac{D_p}{N_D L_p}\\coth\\frac{W_n}{L_p}\\right],

where :math:`W_p, W_n` are the widths of the neutral regions, :math:`D =
\\mu kT/q` and :math:`L = \\sqrt{D\\tau}`.  The only recombination in this
material is radiative, :math:`R = B(np - n_i^2)` with :math:`B` =
1e-10 cm\\ :sup:`3` s\\ :sup:`-1`, so the minority lifetimes are
:math:`\\tau_n = 1/(BN_A)` and :math:`\\tau_p = 1/(BN_D)`.

The layers are given in ``conditions.layers``.  Each layer has fixed,
fully ionized doping; the material is the same in every layer.  The steady
state at each bias is the ``1D.SS`` solver: ``D3RP1D_TD`` with
``conditions.steady_state = True``.
"""

import contextlib
import copy
import io

import matplotlib.pyplot as plt
import numpy as np

from pykroger import D3RP1D_TD
from pykroger.d3rp import hypothetical_ab


def quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


# %%
# The device
# ----------
#
# The made-up material's own acceptor and mobile donor are set to a
# negligible 1e5 cm\ :sup:`-3`, so the layers' doping is the only doping.

parameters = hypothetical_ab.default_parameters()
parameters.acceptor_total_cm3 = 1e5
parameters.donor_total_cm3 = 1e5
parameters.donor_mobility_cm2_Vs = 0.0
parameters.right_donor_concentration_cm3 = 1e5
conditions, defects, rxns = quiet(hypothetical_ab.setup, parameters)
del conditions['thickness_um']                    # the layers set the thickness
NA = ND = 1e16
conditions.layers = [dict(name='p', thickness_um=5.0, acceptor_density_cm3=NA),
                     dict(name='n', thickness_um=5.0, donor_density_cm3=ND)]
conditions.EFs_ref = ['bulk', 'bulk']             # ohmic contacts at both faces
conditions.bias_series_resistance_ohm = 0.0
conditions.device_area_cm2 = 1.0                  # so currents are per cm2
conditions.steady_state = True                    # 1D.SS


def steady(V):
    """Steady state at bias V (positive V is forward bias in this device)."""
    run = copy.deepcopy(conditions)
    run.bias_times_s = [0.0]
    run.bias_voltages_V = [V]
    run.t_out = [1e-9, 1e-6]
    return quiet(D3RP1D_TD, run, defects, rxns)


# %%
# Constants of the closed forms
# -----------------------------

q = conditions.q
kT = conditions.kB * 300                          # eV, = kT/q in V
eps = conditions.eps_r * conditions.eps0
ni = np.sqrt(parameters.Nc_cm3 * parameters.Nv_cm3) * np.exp(-parameters.band_gap_eV / (2 * kT))
Vbi = kT * np.log(NA * ND / ni ** 2)
Dn = parameters.electron_mobility_cm2_Vs * kT
Dp = parameters.hole_mobility_cm2_Vs * kT
B = 1e-10
Ln = np.sqrt(Dn / (B * NA))
Lp = np.sqrt(Dp / (B * ND))
print(f'n_i = {ni:.3g} cm^-3, V_bi = {Vbi:.4f} V, L_n = {1e4 * Ln:.1f} um, L_p = {1e4 * Lp:.1f} um')

# %%
# Zero bias: band diagram, built-in potential and depletion width
# ---------------------------------------------------------------
#
# The depletion edges are taken where the majority carrier density has
# fallen to half the doping.

zero = steady(0.0)
P = zero.prof[-1]
n, p = P.C[:, 0], P.C[:, 1]
x = P.x_um * 1e-4
Vbi_solved = P.EC[0] - P.EC[-1]
p_edge = x[np.flatnonzero(p > 0.5 * NA)[-1]]
n_edge = x[np.flatnonzero(n > 0.5 * ND)[0]]
W_solved = n_edge - p_edge
W_formula = np.sqrt(2 * eps / q * (NA + ND) / (NA * ND) * (Vbi - 2 * kT))
print(f'V_bi: solver {Vbi_solved:.4f} V, formula {Vbi:.4f} V')
print(f'W:    solver {1e4 * W_solved:.4f} um, formula {1e4 * W_formula:.4f} um '
      f'(ratio - 1 = {W_solved / W_formula - 1:+.3f})')

fig, (bands, carriers) = plt.subplots(2, 1, figsize=(7, 6.5), sharex=True)
bands.plot(P.x_um, P.EC, label='$E_c$')
bands.plot(P.x_um, P.EV, label='$E_v$')
bands.plot(P.x_um, P.EFn, 'k--', label='$E_F$')
bands.set_ylabel('Energy (eV)')
bands.legend()
bands.grid(True, alpha=0.4)
carriers.semilogy(P.x_um, n, label='n')
carriers.semilogy(P.x_um, p, label='p')
carriers.axvspan(1e4 * p_edge, 1e4 * n_edge, color='gray', alpha=0.2, label='depletion region')
carriers.set_ylim(1e-4, 1e17)
carriers.set_xlabel('Depth (um)')
carriers.set_ylabel('Concentration (cm$^{-3}$)')
carriers.legend()
carriers.grid(True, which='major', alpha=0.4)
fig.tight_layout()

# %%
# Forward bias: the Shockley diode
# --------------------------------
#
# The neutral widths :math:`W_p, W_n` are taken from the zero-bias
# depletion edges and shrink a little under forward bias; the formula uses
# the widths at each bias from the depletion approximation.  Above about
# 1.4 V the injected minority density approaches the doping (high
# injection) and the ideal-diode law no longer applies, so the sweep stops
# there.  At the low end, the current read from a run carries an absolute
# noise of about 1e-12 A cm\ :sup:`-2` (it is the small difference of
# large drift and diffusion fluxes), so the sweep starts at 1.0 V, where
# the current is 100 times larger.

voltages = np.arange(1.0, 1.45, 0.05)
J_solved = np.array([steady(V).currents.J_total[-1] for V in voltages])


def shockley(V):
    W = np.sqrt(2 * eps / q * (NA + ND) / (NA * ND) * (Vbi - V - 2 * kT))
    xp = W * ND / (NA + ND)
    xn = W * NA / (NA + ND)
    Wp = 5e-4 - xp
    Wn = 5e-4 - xn
    J0 = q * ni ** 2 * (Dn / (NA * Ln) / np.tanh(Wp / Ln) + Dp / (ND * Lp) / np.tanh(Wn / Lp))
    return J0 * (np.exp(V / kT) - 1)


J_formula = np.array([shockley(V) for V in voltages])
ideality = np.polyfit(voltages, np.log(J_solved), 1)[0] ** -1 / kT
print(f'ideality factor from the solved J-V: {ideality:.4f}')
print(f'largest |J_solver / J_Shockley - 1| = {np.max(np.abs(J_solved / J_formula - 1)):.3f}')

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.semilogy(voltages, J_solved, 'o', label='pyKROGER (1D.SS)')
ax.semilogy(voltages, J_formula, '-', label='Shockley (1949)')
ax.set_xlabel('Forward bias (V)')
ax.set_ylabel('Current density (A cm$^{-2}$)')
ax.legend()
ax.grid(True, which='both', alpha=0.4)
fig.tight_layout()

# %%
# What agrees, and how well
# -------------------------
#
# The numbers printed above are the comparison.
#
# * **Built-in potential**: exact, because it is the Fermi-level
#   difference of the two neutral layers.
# * **Depletion width**: within 0.5 % of the depletion approximation with
#   its :math:`2kT/q` correction, measured between the half-density points.
# * **Forward current**: within 0.2 % of Shockley's law over four decades,
#   with an ideality factor of 1.00.  The remaining difference is the
#   recombination inside the depletion region and the gradual edges of that
#   region, both left out of the formula.
