r"""
Graded band gap: holes drift in a built-in quasi-field
======================================================

The Haynes-Shockley pulse of the previous page with no voltage across the
bar: the drift comes from a graded band gap instead.  The 200 um n layer
(1e16 cm\ :sup:`-3`) has a band gap of 2.5 eV at its front face that falls
linearly to 2.0 eV at its back face (``band_gap_eV = [2.5, 2.0]`` in
``conditions.layers``), with the electron affinity and the densities of
states unchanged.  The electrons keep :math:`E_c` flat, so the valence
band rises by 0.5 eV across the bar and pushes the holes toward the back
with the quasi-field :math:`F = (1/q)\,dE_v/dx` = 25 V/cm (Sze and Ng,
*Physics of Semiconductor Devices*, 3rd ed., Wiley (2006), ch. 1,
https://doi.org/10.1002/0470068329).  The
pulse then moves as in an applied field,

.. math::

    \Delta p(x, t) = \frac{N\,e^{-t/\tau_p}}{\sqrt{2\pi s^2}}
        \exp\left[-\frac{(x - x_0 - \mu_p F t)^2}{2 s^2}\right], \qquad
    s^2 = s_0^2 + 2 D_p t,

while the majority electrons, which see no force, stay put.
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


ND = 1e16
L_um = 200.0
gap_front, gap_back = 2.5, 2.0
x0_um = 50.0
width_um = 1.0
t0 = 20e-9                    # centre of the pulse
pulse_width_s = 2e-9
pairs_cm2 = 1e9
parameters = hypothetical_ab.default_parameters()
parameters.acceptor_total_cm3 = 1e5
parameters.donor_total_cm3 = 1e5
parameters.donor_mobility_cm2_Vs = 0.0
parameters.right_donor_concentration_cm3 = 1e5
conditions, defects, rxns = quiet(hypothetical_ab.setup, parameters)
del conditions['thickness_um']
conditions.layers = [dict(name='n', thickness_um=L_um, donor_density_cm3=ND, band_gap_eV=[gap_front, gap_back])]
conditions.EFs_ref = ['bulk', 'bulk']
conditions.EFs_left_eV = 0.0
conditions.EFs_right_eV = 0.0
conditions.carrier_vsat_cm_s = [np.nan, np.nan]
conditions.carrier_vsat_beta = [np.nan, np.nan]
conditions.bias_series_resistance_ohm = 0.0
conditions.device_area_cm2 = 1.0
conditions.steady_state = True                     # dark steady state at 0 V first
conditions.mesh_hmax_um = 0.5
conditions.bias_times_s = [0.0]
conditions.bias_voltages_V = [0.0]


def pulse(x_cm, t, conditions):
    depth = np.exp(-0.5 * ((x_cm * 1e4 - x0_um) / width_um) ** 2) / (np.sqrt(2 * np.pi) * width_um * 1e-4)
    return pairs_cm2 * depth * np.exp(-0.5 * ((t - t0) / pulse_width_s) ** 2) / (np.sqrt(2 * np.pi) * pulse_width_s)


conditions.generation_function = pulse
conditions.t_out = [1e-9, 0.2e-6, 0.4e-6, 0.6e-6, 0.8e-6, 1.0e-6]
kT = conditions.kB * 300
mu = parameters.hole_mobility_cm2_Vs
D = mu * kT
tau = 1 / (1e-10 * ND)
E = (gap_front - gap_back) / (L_um * 1e-4)      # quasi-field dEv/dx (V/cm)


def haynes_shockley(x_um, t):
    s2 = (width_um * 1e-4) ** 2 + 2 * D * t
    return pairs_cm2 * np.exp(-t / tau) * np.exp(-((x_um - x0_um) * 1e-4 - mu * E * t) ** 2 / (2 * s2)) / np.sqrt(2 * np.pi * s2)


# %%
# The pulse and the formula
# -------------------------

fig, (profiles, moments) = plt.subplots(1, 2, figsize=(10, 4.2))
for dt_max in (2e-10,):
    run = copy.deepcopy(conditions)
    run.solver.dt_max = dt_max
    result = quiet(D3RP1D_TD, run, defects, rxns, accept_warnings=True)
    dark = result.prof[1]
    for k in range(2, len(result.t)):
        P = result.prof[k]
        x = P.x_um
        dp = P.C[:, 1] - np.interp(x, dark.x_um, dark.C[:, 1])
        t = result.t[k] - t0
        reference = haynes_shockley(x, t)
        area = np.trapezoid(dp, x * 1e-4) / pairs_cm2
        centre = np.trapezoid(dp * x, x) / np.trapezoid(dp, x)
        variance = np.trapezoid(dp * (x - centre) ** 2, x) / np.trapezoid(dp, x)
        if k in (2, len(result.t) - 1):
            print(f'dt_max {dt_max:g} s, t = {1e6 * t:.2f} us: holes left {area:.5f} (formula {np.exp(-t / tau):.5f}), '
                  f'centre {centre:.3f} um ({x0_um + 1e4 * mu * E * t:.3f}), variance {variance:.2f} um2 '
                  f'({width_um ** 2 + 2e8 * D * t:.2f}), max |dp - formula| / peak = {np.max(np.abs(dp - reference)) / reference.max():.1e}')
        if dt_max == 2e-10:
            line, = profiles.plot(x, dp, label=f'{1e6 * t:.2f} us')
            profiles.plot(x, reference, 'k:', lw=1)
            moments.plot(1e6 * t, centre, 'o', color='C0')
            moments.plot(1e6 * t, x0_um + 1e4 * mu * E * t, 'kx')
profiles.set_xlim(30, 110)
profiles.set_xlabel('Depth (um)')
profiles.set_ylabel(r'$\Delta p$ (cm$^{-3}$): lines solver, dotted formula')
profiles.legend(fontsize=8)
profiles.grid(True, alpha=0.4)
moments.set_xlabel('Time after the pulse (us)')
moments.set_ylabel('Centre of the pulse (um): dots solver, x formula')
moments.grid(True, alpha=0.4)
fig.tight_layout()

# %%
# The pulse moves with the quasi-field of the graded gap as it does with an
# applied field of the same size: after 1 us its centre is within 0.1 um
# of the 24.5 um the formula gives (4e-3), its spread within 1.3 % and
# the number of holes within 1.5e-3, and the profile within 4e-3 of its
# peak.  The band profile enters the transport of the minority carriers
# as a force of its own.
