r"""
MOS capacitor: surface potential and quasi-static C-V
=====================================================

A metal-oxide-semiconductor capacitor: a 10 nm insulator on 0.6 um of
p-type semiconductor (:math:`N_A` = 1e17 cm\ :sup:`-3`) with an ohmic back
contact.  The oxide is a layer of ``conditions.layers`` with its own bands
and permittivity (affinity 3.15 eV below the semiconductor's, gap 9 eV,
:math:`\epsilon_r` = 3.9) and ``insulator_flag = 'On'``: it holds no
carriers or defects and no species crosses it, so only Poisson's equation
is solved there.  The gate is the left contact, a Schottky-type contact
(``EFs_ref = 'Ec'``) whose Fermi level sits ``EFs_left_eV`` = 3.15 eV below
the oxide's conduction band, that is, level with the semiconductor's
conduction band, so the flat-band voltage is
:math:`V_{fb} = -(E_c - E_F)_{bulk}`.

In equilibrium the gate voltage and the surface potential
:math:`\psi_s` (band bending, positive toward depletion and inversion) obey
the exact relation of the Poisson-Boltzmann equation (Sze and Ng, Physics
of Semiconductor Devices, 3rd ed., Wiley 2007, ch. 4)

.. math::

    V_G = V_{fb} + \psi_s - \frac{Q_s}{C_{ox}}, \qquad
    Q_s = -\operatorname{sgn}(\psi_s)\sqrt{2\epsilon_s kT p_0}\,
          F(\psi_s),

.. math::

    F = \sqrt{\left(e^{-\beta\psi_s} + \beta\psi_s - 1\right)
        + \frac{n_0}{p_0}\left(e^{\beta\psi_s} - \beta\psi_s - 1\right)},

with :math:`C_{ox} = \epsilon_{ox}/t_{ox}` and :math:`\beta = q/kT`, and
the low-frequency (quasi-static) capacitance is
:math:`1/C = 1/C_{ox} + 1/C_s` with :math:`C_s = dQ_s/d\psi_s`.

The band gap of the made-up material is set to 0.66 eV here.  In the
steady state the electrons of an inversion layer reach equilibrium only
through the bulk, where there are :math:`n_0 = n_i^2/N_A` of them; when
:math:`n_0` is below about 1e-9 of the inversion layer's density the
equations of that exchange are lost in the round-off of double precision
and the steady-state solver stalls at the onset of inversion.  With a 0.66
eV gap :math:`n_0` is 1.6e9 cm\ :sup:`-3`.  In a wide-gap material such
as Ga\ :sub:`2`\ O\ :sub:`3` an inversion layer would take far longer than
any measurement to form (deep depletion), which the transient solver
follows; accumulation and depletion work at any gap.
"""

import contextlib
import copy
import io

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from pykroger import D3RP1D_TD
from pykroger.d3rp import hypothetical_ab


def quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


NA = 1e17
tox_nm = 10.0
eps_ox = 3.9
offset_eV = 3.15
parameters = hypothetical_ab.default_parameters()
parameters.band_gap_eV = 0.66
parameters.acceptor_total_cm3 = 1e5
parameters.donor_total_cm3 = 1e5
parameters.donor_mobility_cm2_Vs = 0.0
parameters.right_donor_concentration_cm3 = 1e5
base, defects, rxns = quiet(hypothetical_ab.setup, parameters)
del base['thickness_um']
base.electron_affinity_eV = 4.05
base.layers = [dict(name='oxide', thickness_um=tox_nm * 1e-3, electron_affinity_eV=4.05 - offset_eV,
                    band_gap_eV=9.0, eps_r=eps_ox, insulator_flag='On'),
               dict(name='p', thickness_um=0.6, acceptor_density_cm3=NA)]
base.EFs_ref = ['Ec', 'bulk']
base.EFs_left_eV = offset_eV
base.carrier_vsat_cm_s = [np.nan, np.nan]
base.carrier_vsat_beta = [np.nan, np.nan]
base.bias_series_resistance_ohm = 0.0
base.device_area_cm2 = 1.0
base.steady_state = True
base.mesh_h0_nm = 0.05        # the semiconductor's surface is one such step behind the oxide
base.mesh_hmax_um = 0.01
base.bias_times_s = [0.0]
base.t_out = [1e-9, 1e-6]
kT = base.kB * 300
q = base.q
eps_s = base.eps_r * base.eps0
C_ox = eps_ox * base.eps0 / (tox_nm * 1e-7)


def run(voltage):
    conditions = copy.deepcopy(base)
    conditions.bias_voltages_V = [voltage]
    return quiet(D3RP1D_TD, conditions, defects, rxns, accept_warnings=True)


# %%
# Gate sweep
# ----------
#
# One steady state per gate voltage; the surface potential is the potential
# of the node on the oxide/semiconductor interface against the back contact.

voltages = np.round(np.arange(-3.0, 3.001, 0.1), 2)
psi_s = np.zeros(voltages.size)
for k, V in enumerate(voltages):
    profile = run(V).prof[-1]
    x_cm = profile.x_um * 1e-4
    surface = np.argmin(np.abs(x_cm - tox_nm * 1e-7))
    psi_s[k] = profile.psi[surface] - profile.psi[-1]
C = profile.C if profile.C.shape[0] == x_cm.size else profile.C.T
n0, p0 = C[-1, 0], C[-1, 1]
V_fb = -kT * np.log(parameters.Nc_cm3 / n0)
beta = 1 / kT


def F(psi):
    return np.sqrt((np.exp(-beta * psi) + beta * psi - 1) + (n0 / p0) * (np.exp(beta * psi) - beta * psi - 1))


def gate_voltage(psi):
    Q_s = -np.sign(psi) * np.sqrt(2 * eps_s * kT * q * p0) * F(psi)
    return V_fb + psi - Q_s / C_ox


def capacitance(psi):
    debye = np.sqrt(eps_s * kT / (q * p0))
    if abs(psi) < 1e-6:
        C_s = eps_s / debye * np.sqrt((1 + n0 / p0) / 2) * np.sqrt(2)
    else:
        C_s = eps_s / debye * abs(1 - np.exp(-beta * psi) + (n0 / p0) * (np.exp(beta * psi) - 1)) / (np.sqrt(2) * F(psi))
    return 1 / (1 / C_ox + 1 / C_s)


exact = np.array([brentq(lambda s: gate_voltage(s) - V, -3, 3) for V in voltages])
error = psi_s - exact
print(f'flat-band voltage {V_fb:+.4f} V, n0 {n0:.3e} cm-3, p0 {p0:.4e} cm-3')
for V, s, e in zip(voltages[::10], psi_s[::10], exact[::10]):
    print(f'V_G {V:+.1f} V: psi_s {s:+.5f} V, exact {e:+.5f} V ({1e3 * (s - e):+.2f} mV)')
print(f'largest difference {1e3 * np.max(np.abs(error)):.2f} mV')

# quasi-static capacitance: C = dQ_G/dV_G = C_ox (1 - dpsi_s/dV_G)
C_solver = C_ox * (1 - np.gradient(psi_s, voltages))
fine = np.linspace(-3, 3, 601)
C_exact = np.array([capacitance(brentq(lambda s: gate_voltage(s) - V, -3, 3)) for V in fine])

fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
axes[0].plot(voltages, psi_s, 'o', ms=3, label='solver')
axes[0].plot(fine, [brentq(lambda s: gate_voltage(s) - V, -3, 3) for V in fine], 'k-', lw=1, label='exact')
axes[0].set_xlabel('Gate voltage (V)')
axes[0].set_ylabel(r'$\psi_s$ (V)')
axes[0].legend(fontsize=8)
axes[1].plot(voltages, C_solver / C_ox, 'o', ms=3, label='solver')
axes[1].plot(fine, C_exact / C_ox, 'k-', lw=1, label='exact, low frequency')
axes[1].set_xlabel('Gate voltage (V)')
axes[1].set_ylabel(r'$C/C_{ox}$')
axes[1].legend(fontsize=8)
for ax in axes:
    ax.grid(True, alpha=0.3)
fig.tight_layout()

# %%
# The surface potential follows the exact relation to about 3 mV in strong
# accumulation and inversion and 0.1 mV in depletion, and the quasi-static
# C-V curve follows the exact one from accumulation through the minimum to
# the return to :math:`C_{ox}` in inversion.  The difference is first order
# in ``mesh_h0_nm``: the node on the interface belongs to the oxide, so the
# semiconductor's first node is one mesh step behind the interface, and an
# accumulation or inversion layer is only a few tenths of a nanometre thick
# here (classical charge, no quantization).  A mesh step of 0.2 nm gives
# 12 mV, 0.05 nm 3 mV and 0.02 nm 1 mV.  The DC gate current is zero to the
# round-off of the back contact's current.
