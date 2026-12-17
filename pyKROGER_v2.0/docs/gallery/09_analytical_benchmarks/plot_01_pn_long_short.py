r"""
pn diode: long, short, and finite contact recombination
=======================================================

Two equal layers of p and n type, with the minority carriers recombining
in the neutral regions (radiative, :math:`\tau = 1/(BN)`) and at the
contacts with a surface recombination velocity :math:`S`.  The ideal-diode
law with a finite :math:`S` at each contact is (Sze and Ng, *Physics of
Semiconductor Devices*, 3rd ed., Wiley (2006), ch. 2,
https://doi.org/10.1002/0470068329; Shockley, Bell Syst. Tech. J. 28, 435
(1949), https://doi.org/10.1002/j.1538-7305.1949.tb03645.x)

.. math::

    J = \left[\frac{q n_i^2}{N}\,(F_n + F_p) + q B n_i^2 W\right]
        \left(e^{qV/kT} - 1\right), \qquad
    F = \frac{D}{L}\,
        \frac{(D/L)\sinh(W_0/L) + S\cosh(W_0/L)}{(D/L)\cosh(W_0/L) + S\sinh(W_0/L)},

where :math:`W_0` is the width of the neutral region, :math:`L =
\sqrt{D\tau}`, and :math:`W` the depletion width.  The limits are an ohmic
contact (:math:`S \to \infty`, :math:`F = (D/L)\coth(W_0/L)`), a blocking
contact (:math:`S = 0`), the long diode (:math:`W_0 \gg L`, :math:`F =
D/L`) and the short diode (:math:`W_0 \ll L`, :math:`F \to D/W_0` for an
ohmic contact).  The last term is the radiative recombination inside the
depletion region, where :math:`np = n_i^2 e^{qV/kT}`; it is small for an
ohmic short diode but it carries the current when :math:`S = 0`.

In the solver, the contact velocity is set for each carrier with
``conditions.carrier_surface_velocity_left_cm_s`` and ``..._right_cm_s``
(``[electrons, holes]``): ``inf`` is an ohmic (Dirichlet) contact, a finite
value the Robin condition :math:`J = qS(c - c_0)`, and 0 a blocking one.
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


parameters = hypothetical_ab.default_parameters()
parameters.acceptor_total_cm3 = 1e5                # the layers' doping is the only doping
parameters.donor_total_cm3 = 1e5
parameters.donor_mobility_cm2_Vs = 0.0
parameters.right_donor_concentration_cm3 = 1e5
base, defects, rxns = quiet(hypothetical_ab.setup, parameters)
del base['thickness_um']
q = base.q
kT = base.kB * 300
eps = base.eps_r * base.eps0
ni = np.sqrt(parameters.Nc_cm3 * parameters.Nv_cm3) * np.exp(-parameters.band_gap_eV / (2 * kT))
Dn = parameters.electron_mobility_cm2_Vs * kT
Dp = parameters.hole_mobility_cm2_Vs * kT
B = 1e-10


def device(N, width_um, S_minority, hmax_um=0.1):
    """p layer then n layer, each width_um thick and doped N; S for the minority carrier at each contact."""
    conditions = copy.deepcopy(base)
    conditions.layers = [dict(name='p', thickness_um=width_um, acceptor_density_cm3=N),
                         dict(name='n', thickness_um=width_um, donor_density_cm3=N)]
    conditions.EFs_ref = ['bulk', 'bulk']
    conditions.carrier_surface_velocity_left_cm_s = [S_minority, np.inf]    # electrons are the minority at the p face
    conditions.carrier_surface_velocity_right_cm_s = [np.inf, S_minority]
    conditions.carrier_vsat_cm_s = [np.nan, np.nan]                         # no velocity saturation in the theory
    conditions.carrier_vsat_beta = [np.nan, np.nan]
    conditions.bias_series_resistance_ohm = 0.0
    conditions.device_area_cm2 = 1.0
    conditions.steady_state = True
    conditions.mesh_hmax_um = hmax_um
    return conditions


def steady(conditions, V):
    run = copy.deepcopy(conditions)
    run.bias_times_s = [0.0]
    run.bias_voltages_V = [V]
    run.t_out = [1e-9, 1e-6]
    return quiet(D3RP1D_TD, run, defects, rxns)


def contact_factor(D, L, W0, S):
    a = D / L
    if np.isinf(S):
        return a / np.tanh(W0 / L)
    return a * (a * np.sinh(W0 / L) + S * np.cosh(W0 / L)) / (a * np.cosh(W0 / L) + S * np.sinh(W0 / L))


def ideal_diode(N, width_um, S, V):
    Vbi = kT * np.log(N * N / ni ** 2)
    W = np.sqrt(2 * eps / q * 2 / N * (Vbi - V - 2 * kT))
    W0 = width_um * 1e-4 - W / 2
    Ln = np.sqrt(Dn / (B * N))
    Lp = np.sqrt(Dp / (B * N))
    J0 = q * ni ** 2 / N * (contact_factor(Dn, Ln, W0, S) + contact_factor(Dp, Lp, W0, S)) + q * B * ni ** 2 * W
    return J0 * (np.exp(V / kT) - 1)


# %%
# Four diodes
# -----------
#
# A long diode (1e17 cm\ :sup:`-3`, 60 um layers, :math:`L_n` = 11 um,
# :math:`L_p` = 5 um) and three short diodes (1e16 cm\ :sup:`-3`, 2 um
# layers, :math:`L_n` = 36 um, :math:`L_p` = 16 um) with ohmic,
# :math:`S` = 1e4 cm/s and blocking contacts.

cases = [('long, ohmic', 1e17, 60.0, np.inf),
         ('short, ohmic', 1e16, 2.0, np.inf),
         ('short, S = 1e4 cm/s', 1e16, 2.0, 1e4),
         ('short, S = 0', 1e16, 2.0, 0.0)]
voltages = np.array([1.0, 1.1, 1.2, 1.3, 1.4])
results = {}
for name, N, width, S in cases:
    conditions = device(N, width, S)
    J_solver = np.array([steady(conditions, V).currents.J_total[-1] for V in voltages])
    J_formula = np.array([ideal_diode(N, width, S, V) for V in voltages])
    results[name] = (J_solver, J_formula)
    print(f'{name:20s}: J_solver / J_formula - 1 = ' + ', '.join(f'{e:+.1e}' for e in J_solver / J_formula - 1))

fig, (iv, error) = plt.subplots(1, 2, figsize=(10, 4.2))
for name, (J_solver, J_formula) in results.items():
    line, = iv.semilogy(voltages, J_formula, '-', label=name)
    iv.semilogy(voltages, J_solver, 'o', color=line.get_color())
    error.semilogy(voltages, np.abs(J_solver / J_formula - 1), 'o-', color=line.get_color())
iv.set_xlabel('Forward bias (V)')
iv.set_ylabel('J (A cm$^{-2}$): lines formula, dots solver')
iv.legend(fontsize=8)
iv.grid(True, which='both', alpha=0.4)
error.set_xlabel('Forward bias (V)')
error.set_ylabel('|J_solver / J_formula - 1|')
error.grid(True, which='both', alpha=0.4)
fig.tight_layout()

# %%
# At 1.0 V the currents are near 1e-10 A cm\ :sup:`-2` and the absolute
# noise floor of a steady-state current (about 1e-12 A cm\ :sup:`-2`)
# dominates the relative error.  From 1.2 V up the agreement is 2e-4 or
# better.  Without the depletion-region term, the blocking-contact
# diode would be 7 to 9 % off: that term is physics the simple law leaves
# out, not solver error.
#
# Minority carriers in the short diode with S = 1e4 cm/s
# ------------------------------------------------------
#
# In the neutral p region the excess electrons follow
# :math:`\Delta n = A[\cosh(x/L_n) + (S L_n/D_n)\sinh(x/L_n)]`, with
# :math:`x` measured from the contact and :math:`A` set by
# :math:`\Delta n = (n_i^2/N)(e^{qV/kT} - 1)` at the depletion edge.

N, width, S, V = 1e16, 2.0, 1e4, 1.2
P = steady(device(N, width, S), V).prof[-1]
x = P.x_um * 1e-4
Vbi = kT * np.log(N * N / ni ** 2)
W0 = width * 1e-4 - np.sqrt(2 * eps / q * 2 / N * (Vbi - V - 2 * kT)) / 2
Ln = np.sqrt(Dn / (B * N))
shape = np.cosh(x / Ln) + S * Ln / Dn * np.sinh(x / Ln)
A = ni ** 2 / N * (np.exp(V / kT) - 1) / (np.cosh(W0 / Ln) + S * Ln / Dn * np.sinh(W0 / Ln))
neutral = x < 0.8 * W0
dn = P.C[:, 0] - ni ** 2 / N
print(f'neutral p region: max |dn_solver / dn_formula - 1| = {np.max(np.abs(dn[neutral] / (A * shape[neutral]) - 1)):.1e}')

fig, (bands, carriers) = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
bands.plot(P.x_um, P.EC, label='$E_c$')
bands.plot(P.x_um, P.EV, label='$E_v$')
bands.plot(P.x_um, P.EFn, 'k--', label='$E_{Fn}$')
bands.plot(P.x_um, P.EFp, 'k:', label='$E_{Fp}$')
bands.set_ylabel('Energy (eV)')
bands.legend(fontsize=8)
bands.grid(True, alpha=0.4)
carriers.semilogy(P.x_um, P.C[:, 0], label='n, solver')
carriers.semilogy(P.x_um, P.C[:, 1], label='p, solver')
carriers.semilogy(P.x_um[neutral], A * shape[neutral], 'k--', label=r'$\Delta n$, formula')
carriers.set_xlabel('Depth (um)')
carriers.set_ylabel('Concentration (cm$^{-3}$)')
carriers.set_ylim(1e8, 1e17)
carriers.legend(fontsize=8)
carriers.grid(True, alpha=0.4)
fig.tight_layout()

# %%
# Mesh
# ----
#
# The long diode at 1.2 V on meshes from 0.8 um to 0.05 um largest
# spacing.  The error falls with the mesh and is small on the default
# 0.1 um mesh; what remains on fine meshes is the depletion approximation
# in the formula.

for hmax in (0.8, 0.4, 0.2, 0.1, 0.05):
    run = steady(device(1e17, 60.0, np.inf, hmax), 1.2)
    ratio = run.currents.J_total[-1] / ideal_diode(1e17, 60.0, np.inf, 1.2)
    print(f'hmax {hmax:5.2f} um, {len(run.prof[-1].x_um):5d} nodes: J_solver / J_formula - 1 = {ratio - 1:+.1e}')
