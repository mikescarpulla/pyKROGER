"""
Light and an implanted dose
===========================

Two sources in the 1D solvers, each checked against a number that follows
from the inputs alone.

**1. A pn junction in the light.**  The pn junction of the device benchmarks (5 um of
p-type on 5 um of n-type, 1e16 cm\\ :sup:`-3` each, ohmic contacts) is lit
through the p side: a photon flux :math:`\\Phi` with absorption coefficient
:math:`\\alpha` = 1e4 cm\\ :sup:`-1`, so the pairs are made at
:math:`G(x) = \\Phi\\alpha e^{-\\alpha x}`.  Every pair made in the
depletion region is collected.  A minority carrier made in a neutral region
reaches the junction with the probability :math:`\\eta(x)` that solves the
minority-carrier diffusion equation with :math:`\\eta = 1` at the junction
and :math:`\\eta = 0` at the ohmic contact (an infinite recombination
velocity):

.. math::

    \\eta(x) = \\frac{\\sinh(x/L_n)}{\\sinh(W_p/L_n)} \\ (\\text{p side}), \\qquad
    J_{sc} = q\\int_0^L G(x)\\,\\eta(x)\\,dx .

Most pairs are made within 1 um of the front contact, which takes most of
them, so only about a fifth of the absorbed photons give current.  The
open-circuit voltage follows from the same diode equation as the dark
current (Sze and Ng, *Physics of Semiconductor Devices*, 3rd ed., Wiley
(2006), ch. 13, https://doi.org/10.1002/0470068329):

.. math::

    J_0(V)\\left[e^{qV_{oc}/kT} - 1\\right] = J_{sc}(V_{oc}),

with :math:`J_0` of the Shockley example; it rises by
:math:`(kT/q)\\ln 10` = 59.5 mV for each tenfold step in the light.

**2. Atoms implanted during a stage.**  ``conditions.defect_generation``
adds a source of chosen species with a depth profile and a time table.
Here a 10 s implant makes M interstitials, each with its electron
(``['M_{i}^{+1}', 'e^{-}']``), at a peak rate of 1e17 cm\\ :sup:`-3`
s\\ :sup:`-1` with a triangular profile from 4 to 6 um.  The dose is the
rate times the area of the profile times the time, 1e13 cm\\ :sup:`-2`
each second, and the solver makes exactly that on any mesh.
"""

import contextlib
import copy
import io

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from pykroger import D3RP1D_TD
from pykroger.d3rp import hypothetical_ab
from pykroger.solvers import solve


def quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


# %%
# The pn junction in the light
# ----------------------------
# The same problem as the Shockley example, plus the light.  ``light_side``
# is the face the light enters; ``light_reflectance`` (default 0) is the
# part reflected.

parameters = hypothetical_ab.default_parameters()
parameters.acceptor_total_cm3 = 1e5
parameters.donor_total_cm3 = 1e5
parameters.donor_mobility_cm2_Vs = 0.0
parameters.right_donor_concentration_cm3 = 1e5
conditions, defects, rxns = quiet(hypothetical_ab.setup, parameters)
del conditions['thickness_um']
NA = ND = 1e16
conditions.layers = [dict(name='p', thickness_um=5.0, acceptor_density_cm3=NA),
                     dict(name='n', thickness_um=5.0, donor_density_cm3=ND)]
conditions.EFs_ref = ['bulk', 'bulk']
conditions.bias_series_resistance_ohm = 0.0
conditions.device_area_cm2 = 1.0
conditions.steady_state = True                    # 1D.SS
alpha = 1e4                                       # cm^-1
conditions.light_absorption_cm = alpha
conditions.light_side = 'left'


def lit(V, flux):
    """Steady state at bias V under a photon flux (cm^-2 s^-1)."""
    run = copy.deepcopy(conditions)
    run.bias_times_s = [0.0]
    run.bias_voltages_V = [V]
    run.light_photon_flux_cm2_s = flux
    run.t_out = [1e-9, 1e-6]
    return quiet(D3RP1D_TD, run, defects, rxns)


# %%
# The formulas: the collection probability of each depth, and the diode
# saturation current of the Shockley example.

q = conditions.q
kT = conditions.kB * 300
eps = conditions.eps_r * conditions.eps0
ni = np.sqrt(parameters.Nc_cm3 * parameters.Nv_cm3) * np.exp(-parameters.band_gap_eV / (2 * kT))
Vbi = kT * np.log(NA * ND / ni ** 2)
Dn = parameters.electron_mobility_cm2_Vs * kT
Dp = parameters.hole_mobility_cm2_Vs * kT
B = 1e-10                                         # radiative coefficient, cm^3/s
Ln = np.sqrt(Dn / (B * NA))
Lp = np.sqrt(Dp / (B * ND))
L = 10e-4


def depletion_edges(V):
    W = np.sqrt(2 * eps / q * (NA + ND) / (NA * ND) * (Vbi - V - 2 * kT))
    return 5e-4 - W * ND / (NA + ND), 5e-4 + W * NA / (NA + ND)


def J_sc_formula(V, flux):
    xp, xn = depletion_edges(V)
    x = np.linspace(0, L, 200001)
    eta = np.where(x < xp, np.sinh(x / Ln) / np.sinh(xp / Ln),
                   np.where(x < xn, 1.0, np.sinh((L - x) / Lp) / np.sinh((L - xn) / Lp)))
    return q * np.trapezoid(flux * alpha * np.exp(-alpha * x) * eta, x)


def J0_formula(V):
    xp, xn = depletion_edges(V)
    return q * ni ** 2 * (Dn / (NA * Ln) / np.tanh(xp / Ln) + Dp / (ND * Lp) / np.tanh((L - xn) / Lp))


# %%
# Short-circuit current (V = 0) and open-circuit voltage (the bias where the
# current is zero, found by root search on the solver) at five light levels.

fluxes = np.array([1e14, 1e15, 1e16, 1e17, 1e18])
J_sc = np.array([-lit(0.0, flux).currents.J_total[-1] for flux in fluxes])
V_oc = np.array([brentq(lambda V: lit(V, flux).currents.J_total[-1], 1.0, 1.6, xtol=1e-5)
                 for flux in fluxes])
J_sc_ref = np.array([J_sc_formula(0.0, flux) for flux in fluxes])
V_oc_ref = np.array([brentq(lambda V: J0_formula(V) * (np.exp(V / kT) - 1) - J_sc_formula(V, flux),
                            1.0, 1.6, xtol=1e-7) for flux in fluxes])
print('photon flux   J_sc solver   J_sc formula   V_oc solver  V_oc formula')
for row in zip(fluxes, J_sc, J_sc_ref, V_oc, V_oc_ref):
    print('{:9.0e} {:13.5e} {:13.5e} {:12.4f} {:12.4f}'.format(*row))
print(f'collected / absorbed photons: {J_sc[0] / (q * fluxes[0] * (1 - np.exp(-alpha * L))):.3f}')
print(f'V_oc per decade of light: {1e3 * np.polyfit(np.log10(fluxes), V_oc, 1)[0]:.1f} mV '
      f'((kT/q) ln 10 = {1e3 * kT * np.log(10):.1f} mV)')

# %%
# The short-circuit current agrees with the collection integral to 0.12 % or
# better; it grows a little faster than the light at the highest flux, where
# the photogenerated carriers start to raise the minority densities.  The
# open-circuit voltage agrees to 0.1 mV.

fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
left.loglog(fluxes, J_sc, 'o', label='pyKROGER (1D.SS)')
left.loglog(fluxes, J_sc_ref, '-', label='collection integral')
left.set_xlabel('Photon flux (cm$^{-2}$ s$^{-1}$)')
left.set_ylabel('$J_{sc}$ (A/cm$^2$)')
left.legend()
left.grid(True, which='major', alpha=0.4)
right.semilogx(fluxes, V_oc, 'o', label='pyKROGER (1D.SS)')
right.semilogx(fluxes, V_oc_ref, '-', label='diode equation')
right.set_xlabel('Photon flux (cm$^{-2}$ s$^{-1}$)')
right.set_ylabel('$V_{oc}$ (V)')
right.legend()
right.grid(True, which='major', alpha=0.4)
fig.tight_layout()

# %%
# An implant during a stage
# -------------------------
# The default AB wafer (the problem of the 1D examples) with a slow donor (mobility
# 1e-9 cm\ :sup:`2`/Vs) and the implant.  ``times_s`` / ``factors`` switch
# the source off at 10 s (a time listed twice is a step).  A source that
# changes in time makes this the ``1D.TD`` solver.

parameters = hypothetical_ab.default_parameters()
parameters.donor_mobility_cm2_Vs = 1e-9
conditions, defects, rxns = quiet(hypothetical_ab.setup, parameters)
rate = 1e17
conditions.defect_generation = dict(name='M implant', species=['M_{i}^{+1}', 'e^{-}'], rate_cm3_s=rate,
                                    profile_x_um=[4.0, 4.5, 5.0, 5.5, 6.0],
                                    profile_values=[0.0, 0.5, 1.0, 0.5, 0.0],
                                    times_s=[0.0, 10.0, 10.0], factors=[1.0, 1.0, 0.0])
conditions.t_out = [1.0, 3.0, 10.0, 30.0]
implant = quiet(solve, '1D.TD', conditions, defects, rxns)

profile_area_cm = 1.0e-4                          # area of the triangle, 1 um
names = list(implant.names)
M = [names.index('M_{i}^{+1}'), names.index('M_{i}^{0}')]
background = implant.prof[0].C[:, M].sum(axis=1)
print('time (s)   dose in the wafer (cm^-2)   rate x area x time')
for k, t in enumerate(conditions.t_out):
    P = implant.prof[k + 1]                       # prof[0] is the start
    excess = P.C[:, M].sum(axis=1) - background
    dose = np.trapezoid(excess, 1e-4 * P.x_um)
    print(f'{t:7.0f} {dose:22.6e} {rate * profile_area_cm * min(t, 10.0):20.6e}')
print('made by the source (solver bookkeeping):', f'{implant.currents.generated[-1][M[0]]:.6e}')
print('checks that did not pass:', [(c.name, c.status) for c in implant.checks
                                     if c.status not in ('pass', 'info', 'not checked')])

# %%
# The dose grows by 1e13 cm\ :sup:`-2` each second and stops at 1e14 when
# the source does.  The small loss after that (0.4 % by 30 s) is M leaving
# through the right face, where its concentration is held
# (``implant.currents.transferred_right``).  The element and charge conservation checks count the
# atoms the source made.  The plot shows the implanted M and the electrons
# that came with it; the implant turns a slice of the p-type wafer n-type.

fig, ax = plt.subplots(figsize=(7, 4.5))
for k, t in enumerate(conditions.t_out):
    P = implant.prof[k + 1]
    ax.semilogy(P.x_um, P.C[:, M].sum(axis=1), label=f'M, {t:g} s')
ax.semilogy(implant.prof[3].x_um, implant.prof[3].C[:, 0], 'k:', label='electrons, 10 s')
ax.set_xlim(2, 8)
ax.set_ylim(1e14, 3e18)
ax.set_xlabel('Depth (um)')
ax.set_ylabel('Concentration (cm$^{-3}$)')
ax.legend()
ax.grid(True, which='major', alpha=0.4)
fig.tight_layout()
