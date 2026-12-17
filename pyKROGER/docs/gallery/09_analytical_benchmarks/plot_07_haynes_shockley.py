r"""
Haynes-Shockley: a drifting, spreading, decaying pulse of holes
===============================================================

A 200 um bar of n-type material (1e16 cm\ :sup:`-3`) with ohmic contacts
and 1 V across it, so a uniform field :math:`E` = 50 V/cm.  A short pulse
of light makes 1e9 electron-hole pairs per cm\ :sup:`2` in a Gaussian
1 um wide at 50 um depth.  The excess is far below the doping (low
injection), so the electrons relax it to charge neutrality and the pulse
moves as the minority holes do (Haynes and Shockley, Phys. Rev. 81, 835
(1951), https://doi.org/10.1103/PhysRev.81.835):

.. math::

    \Delta p(x, t) = \frac{N\,e^{-t/\tau_p}}{\sqrt{2\pi s^2}}
        \exp\left[-\frac{(x - x_0 - \mu_p E t)^2}{2 s^2}\right], \qquad
    s^2 = s_0^2 + 2 D_p t,

with :math:`\tau_p = 1/(BN_D)` = 1 us, :math:`\mu_p` = 100
cm\ :sup:`2`/V s and :math:`D_p = \mu_p kT/q`.  The pulse is given with
``conditions.generation_function``, a function of depth and time.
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
V = 1.0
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
conditions.layers = [dict(name='n', thickness_um=L_um, donor_density_cm3=ND)]
conditions.EFs_ref = ['bulk', 'bulk']
conditions.EFs_left_eV = 0.0
conditions.EFs_right_eV = 0.0
conditions.carrier_vsat_cm_s = [np.nan, np.nan]
conditions.carrier_vsat_beta = [np.nan, np.nan]
conditions.bias_series_resistance_ohm = 0.0
conditions.device_area_cm2 = 1.0
conditions.steady_state = True                     # dark steady state at 1 V first
conditions.mesh_hmax_um = 0.5
conditions.bias_times_s = [0.0]
conditions.bias_voltages_V = [V]


def pulse(x_cm, t, conditions):
    depth = np.exp(-0.5 * ((x_cm * 1e4 - x0_um) / width_um) ** 2) / (np.sqrt(2 * np.pi) * width_um * 1e-4)
    return pairs_cm2 * depth * np.exp(-0.5 * ((t - t0) / pulse_width_s) ** 2) / (np.sqrt(2 * np.pi) * pulse_width_s)


conditions.generation_function = pulse
conditions.t_out = [1e-9, 0.2e-6, 0.4e-6, 0.6e-6, 0.8e-6, 1.0e-6]
kT = conditions.kB * 300
mu = parameters.hole_mobility_cm2_Vs
D = mu * kT
tau = 1 / (1e-10 * ND)
E = V / (L_um * 1e-4)


def haynes_shockley(x_um, t):
    s2 = (width_um * 1e-4) ** 2 + 2 * D * t
    return pairs_cm2 * np.exp(-t / tau) * np.exp(-((x_um - x0_um) * 1e-4 - mu * E * t) ** 2 / (2 * s2)) / np.sqrt(2 * np.pi * s2)


# %%
# Two time step limits
# --------------------
#
# The pulse lasts a few ns.  With the largest time step at 2 ns
# (``solver.dt_max``) the pulse is not resolved in time; at 0.2 ns it is.

fig, (profiles, moments) = plt.subplots(1, 2, figsize=(10, 4.2))
for dt_max in (2e-9, 2e-10):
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
profiles.set_xlim(30, 150)
profiles.set_xlabel('Depth (um)')
profiles.set_ylabel(r'$\Delta p$ (cm$^{-3}$): lines solver, dotted formula')
profiles.legend(fontsize=8)
profiles.grid(True, alpha=0.4)
moments.set_xlabel('Time after the pulse (us)')
moments.set_ylabel('Centre of the pulse (um): dots solver, x formula')
moments.grid(True, alpha=0.4)
fig.tight_layout()

# %%
# The centre of the pulse matches the drift :math:`\mu_p E t` to 1e-4 and
# its spread the diffusion :math:`2D_p t` to 1e-3, with either time step.
# The number of holes, and so the height, is 0.8 % high when the pulse is
# not resolved in time, and right to 1e-5 when it is: a short generation
# pulse given by ``generation_function`` needs ``solver.dt_max`` well
# below its width, because the time steps do not know where the pulse
# is.
