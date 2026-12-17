r"""
Auger recombination: excess carriers in heavily doped material
==============================================================

A 40 um slab of n-type material (:math:`N_D` = 1e18 cm\ :sup:`-3`, no
traps) with ohmic contacts and no bias.  A 1 ns pulse of light makes
electron-hole pairs evenly through the slab, and the excess
:math:`\Delta n = \Delta p = \Delta` then recombines by the band-to-band
and Auger reactions:

.. math::

    \frac{d\Delta}{dt} = G(t) - \left(B + C_n n + C_p p\right)\left(np - n_i^2\right),
    \qquad n = N_D + \Delta,\ p = \Delta + p_0 .

Auger recombination is turned on by the generation fields
``auger_Cn_cm6_s`` and ``auger_Cp_cm6_s`` (here through the problem's
parameters).  Each adds one reaction per pair of bands, e + e + h -> e at
:math:`C_n` and e + h + h -> h at :math:`C_p`; the back reactions (impact
ionization) follow from detailed balance, so the net rate is the one above.

At low injection the excess decays as :math:`e^{-t/\tau}` with
:math:`1/\tau = BN_D + C_nN_D^2`.  At high injection the Auger term goes
as :math:`(C_n + C_p)\Delta^3` and takes over.  After the pulse, the
equation above (with :math:`p_0` and :math:`n_i^2` negligible) integrates
in closed form,

.. math::

    t - t_1 = \left[\frac{\ln\Delta}{N_D a} - \frac{\ln(N_D + \Delta)}{N_D (a - bN_D)}
              + \frac{b\,\ln(a + b\Delta)}{a(a - bN_D)}\right]_{\Delta(t)}^{\Delta(t_1)},
    \qquad a = B + C_nN_D,\ b = C_n + C_p .

The Auger coefficients are round numbers of the made-up material
(:math:`C_n` = 1e-28 and :math:`C_p` = 3e-29 cm\ :sup:`6`/s, large so that
Auger matters at 1e18), not values of a real semiconductor; :math:`B` =
1e-10 cm\ :sup:`3`/s, so at low injection the two processes are equal and
:math:`\tau` = 5 ns.
"""

import contextlib
import io

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from pykroger import D3RP1D_TD
from pykroger.d3rp import hypothetical_ab


def quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


ND = 1e18
L_um = 40.0
B = 1e-10
Cn = 1e-28
Cp = 3e-29
t0 = 3e-9                     # centre of the pulse (s)
pulse_width_s = 0.5e-9


def setup(auger):
    parameters = hypothetical_ab.default_parameters()
    parameters.acceptor_total_cm3 = 1e5
    parameters.donor_total_cm3 = 1e5
    parameters.donor_mobility_cm2_Vs = 0.0
    parameters.right_donor_concentration_cm3 = 1e5
    if auger:
        parameters.auger_Cn_cm6_s = Cn
        parameters.auger_Cp_cm6_s = Cp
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
    conditions.bias_times_s = [0.0]
    conditions.bias_voltages_V = [0.0]
    conditions.mesh_hmax_um = 1.0
    conditions.solver.dt_max = 0.05e-9
    conditions.t_out = np.concatenate([np.linspace(1e-9, 6e-9, 11), np.linspace(7e-9, 40e-9, 34)])
    return conditions, defects, rxns


def pulse_of(pairs_cm3):
    def pulse(x_cm, t, conditions):
        return pairs_cm3 * np.ones_like(x_cm) * np.exp(-0.5 * ((t - t0) / pulse_width_s) ** 2) / (np.sqrt(2 * np.pi) * pulse_width_s)
    return pulse


def closed_form_time(D):
    """Time from 0 to D in the closed form above (an additive constant drops out)."""
    a = B + Cn * ND
    b = Cn + Cp
    return -(np.log(D) / (ND * a) - np.log(ND + D) / (ND * (a - b * ND)) + b * np.log(a + b * D) / (a * (a - b * ND)))


def closed_form(t, t1, D1):
    """Excess at time t >= t1 after the pulse, from the excess D1 at t1."""
    target = closed_form_time(D1) + (t - t1)
    return np.exp([brentq(lambda logD: closed_form_time(np.exp(logD)) - s, np.log(1e-12 * D1), np.log(2 * D1)) for s in target])


# %%
# Low and high injection, with and without Auger
# ----------------------------------------------
#
# The excess is read in the middle of the slab, 20 um from either contact
# (many diffusion lengths), and the closed form starts from the solver's
# excess at the first output 2 ns after the centre of the pulse (four
# widths), when the light is off.

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
for ax, pairs in zip(axes, (1e16, 3e18)):
    for auger, style in ((True, 'o'), (False, 's')):
        conditions, defects, rxns = setup(auger)
        conditions.generation_function = pulse_of(pairs)
        result = quiet(D3RP1D_TD, conditions, defects, rxns, accept_warnings=True)
        dark = result.prof[0]
        t = np.array(result.t)
        excess = []
        for P in result.prof:
            middle = np.argmin(np.abs(P.x_um - L_um / 2))
            excess.append(P.C[middle, 1] - dark.C[np.argmin(np.abs(dark.x_um - L_um / 2)), 1])
        excess = np.array(excess)
        label = 'Auger on' if auger else 'Auger off'
        ax.semilogy(1e9 * t[1:], excess[1:], style, ms=3, label=f'solver, {label}')
        if auger:
            after = t >= t0 + 2e-9
            t1 = t[after][0]
            reference = closed_form(t[after], t1, excess[after][0])
            ax.semilogy(1e9 * t[after], reference, 'k-', lw=1, label='closed form')
            error = np.max(np.abs(excess[after] / reference - 1))
            print(f'{pairs:g} pairs/cm3: excess at {1e9 * t1:.1f} ns {excess[after][0]:.4e}, '
                  f'max |solver / closed form - 1| over {1e9 * (t[after][-1] - t1):.0f} ns = {error:.1e}')
            if pairs < ND:
                late = t >= 20e-9
                slope = -np.polyfit(t[late], np.log(excess[late]), 1)[0]
                print(f'{pairs:g} pairs/cm3, Auger on: late decay time {1e9 / slope:.3f} ns '
                      f'(1/(B N_D + C_n N_D^2) = {1e9 / (B * ND + Cn * ND ** 2):.3f} ns)')
        elif pairs < ND:
            late = t >= 20e-9
            slope = -np.polyfit(t[late], np.log(excess[late]), 1)[0]
            print(f'{pairs:g} pairs/cm3, Auger off: late decay time {1e9 / slope:.3f} ns (1/(B N_D) = {1e9 / (B * ND):.3f} ns)')
    ax.set_title(f'{pairs:g} pairs per cm$^3$')
    ax.set_xlabel('Time (ns)')
    ax.set_ylabel(r'$\Delta p$ in the middle (cm$^{-3}$)')
    ax.grid(True, which='both', alpha=0.3)
    ax.legend(fontsize=8)
fig.tight_layout()

# %%
# At low injection the excess decays twice as fast with Auger on: 4.999 ns
# against :math:`1/(BN_D + C_nN_D^2)` = 5 ns (9.992 against 10 ns with
# Auger off).  At high injection the first few ns fall much faster than
# any exponential, as the :math:`\Delta^3` term empties the bands, and the
# decay then joins the low-injection one.  The solver follows the closed
# form to 2e-4 at low and 5e-4 at high injection over 35 ns, the accuracy
# of its time steps (``solver.dt_max`` 0.05 ns).
