r"""
Band-to-band tunneling in a reverse-biased p+/n+ junction
=========================================================

A p+/n+ junction (:math:`N_A = N_D` = 1e18 cm\ :sup:`-3`, 0.5 um each)
of the made-up material with its band gap set to 1 eV, under reverse bias.
In the strong field of the junction, electrons of the valence band tunnel
into the conduction band.  The local model of Hurkx, Klaassen and Knuvers
(IEEE Trans. Electron Devices 39, 331 (1992),
https://doi.org/10.1109/16.121690) gives the net recombination rate

.. math::

    U = A\,|F|^\sigma e^{-F_0/|F|}\;\frac{np - n_i^2}{(n + n_i)(p + n_i)},

which is turned on by ``conditions.band_to_band_tunneling_prefactor``
(:math:`A`), ``band_to_band_tunneling_field_V_cm`` (:math:`F_0`) and
``band_to_band_tunneling_power`` (:math:`\sigma`, default 2).  Here
:math:`A` = 1e12 cm\ :sup:`-3` s\ :sup:`-1` (V/cm)\ :sup:`-2` and
:math:`F_0` = 1e7 V/cm, round numbers, not values of a real material.  The
fraction is 0 in equilibrium and -1 where both carriers are below
:math:`n_i`, as in a depleted junction, so there :math:`U` is a generation
of :math:`A|F|^\sigma e^{-F_0/|F|}` pairs per cm\ :sup:`3` and s.  All of
them leave through the contacts, so the reverse current is

.. math::

    J = q\int A F^\sigma e^{-F_0/F}\,dx
      = \epsilon\left(\frac{1}{N_A} + \frac{1}{N_D}\right)
        \int_0^{F_m} A F^\sigma e^{-F_0/F}\,dF,
    \qquad F_m = \sqrt{\frac{2q}{\epsilon}\frac{N_AN_D}{N_A + N_D}(V_{bi} - V - 2kT)},

using the depletion approximation, in which :math:`dF/dx = \pm qN/\epsilon`
on each side.  The 2kT is the majority carriers' tail.
"""

import contextlib
import copy
import io

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad

from pykroger import D3RP1D_TD
from pykroger.d3rp import hypothetical_ab


def quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


N = 1e18
A = 1e12
F0 = 1e7
sigma = 2.0
q = 1.602176634e-19
parameters = hypothetical_ab.default_parameters()
parameters.band_gap_eV = 1.0
parameters.acceptor_total_cm3 = 1e5
parameters.donor_total_cm3 = 1e5
parameters.donor_mobility_cm2_Vs = 0.0
parameters.right_donor_concentration_cm3 = 1e5
base, defects, rxns = quiet(hypothetical_ab.setup, parameters)
del base['thickness_um']
base.layers = [dict(name='p', thickness_um=0.5, acceptor_density_cm3=N),
               dict(name='n', thickness_um=0.5, donor_density_cm3=N)]
base.EFs_ref = ['bulk', 'bulk']
base.carrier_vsat_cm_s = [np.nan, np.nan]
base.carrier_vsat_beta = [np.nan, np.nan]
base.bias_series_resistance_ohm = 0.0
base.device_area_cm2 = 1.0
base.steady_state = True
base.mesh_hmax_um = 0.005
base.bias_times_s = [0.0]
base.t_out = [1e-9, 1e-6]
kT = base.kB * 300
eps = base.eps_r * base.eps0
built_in = parameters.band_gap_eV - kT * np.log(parameters.Nc_cm3 / N) - kT * np.log(parameters.Nv_cm3 / N)


def run(voltage, tunneling):
    conditions = copy.deepcopy(base)
    conditions.bias_voltages_V = [voltage]
    if tunneling:
        conditions.band_to_band_tunneling_prefactor = A
        conditions.band_to_band_tunneling_field_V_cm = F0
        conditions.band_to_band_tunneling_power = sigma
    return quiet(D3RP1D_TD, conditions, defects, rxns, accept_warnings=True)


def closed_form(voltage):
    peak = np.sqrt(2 * q * (N / 2) * (built_in - voltage - 2 * kT) / eps)
    return eps * (2 / N) * quad(lambda F: A * F ** sigma * np.exp(-F0 / F), 1.0, peak, limit=200)[0], peak


# %%
# Reverse current against the closed form
# ---------------------------------------

voltages = [-1.0, -2.0, -3.0, -4.0, -5.0, -6.0]
solver_on, solver_off, formula = [], [], []
for V in voltages:
    on = run(V, True)
    off = run(V, False)
    J_formula, peak = closed_form(V)
    solver_on.append(abs(on.currents.J_total[-1]))
    solver_off.append(abs(off.currents.J_total[-1]))
    formula.append(J_formula)
    field = -np.gradient(on.prof[-1].psi, on.prof[-1].x_um * 1e-4)
    print(f'{V:+.0f} V: J {solver_on[-1]:.4e} A/cm2, closed form {J_formula:.4e} '
          f'({solver_on[-1] / J_formula - 1:+.1%}); peak field {np.abs(field).max():.4e} V/cm '
          f'(depletion {peak:.4e}); without tunneling {solver_off[-1]:.1e}')

fig, ax = plt.subplots(figsize=(6.5, 4.2))
ax.semilogy(-np.array(voltages), solver_on, 'o', label='solver, tunneling on')
ax.semilogy(-np.array(voltages), formula, 'k-', lw=1, label='depletion closed form')
ax.semilogy(-np.array(voltages), solver_off, 's', label='solver, tunneling off')
ax.set_xlabel('Reverse bias (V)')
ax.set_ylabel(r'$|J|$ (A cm$^{-2}$)')
ax.grid(True, which='both', alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()

# %%
# The current follows the closed form to 1 to 2.5 %.  The difference is the
# depletion approximation's: its peak field is about 1 % above the
# solver's, and :math:`e^{-F_0/F}` turns that into a few times as much in
# the current.  Without tunneling the reverse current is only the round-off
# of the current (about 1e-10 A cm\ :sup:`-2`; the thermal generation of a
# 1 eV gap through the radiative reaction is far below it).
#
# The fraction :math:`(np - n_i^2)/((n + n_i)(p + n_i))` is -1 only where
# both carriers stay below :math:`n_i`.  In a wide-gap material
# :math:`n_i` is tiny (about 70 cm\ :sup:`-3` for the 2 eV gap of the
# default material, far less in Ga\ :sub:`2`\ O\ :sub:`3`), and the
# carriers that the tunneling makes themselves exceed it on their way out,
# so the local model then cuts its own generation by orders of magnitude.
# It is meant for gaps where :math:`n_i` is well above those carriers, as
# here.
