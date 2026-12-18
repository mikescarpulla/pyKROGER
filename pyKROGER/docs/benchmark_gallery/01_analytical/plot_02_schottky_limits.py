r"""
Schottky diode: from diffusion-limited to thermionic-emission-limited
=====================================================================

A Schottky contact (barrier :math:`\phi_B` = 0.8 eV) on 5 um of n-type
material (1e16 cm\ :sup:`-3`), with the thermionic-emission contact of
``conditions.schottky_thermionic_emission_contact`` and image-force
lowering turned off (``schottky_ifl_eps_r = 1e12``).  The electron current
over the barrier is limited by two steps in series: crossing the
depletion region (drift and diffusion, velocity :math:`v_D = \mu E_m`) and
emission over the top into the metal (the thermionic recombination
velocity :math:`v_R = A^* T^2/(q N_c)`).  Crowell and Sze combined the two
(Solid-State Electron. 9, 1035 (1966),
https://doi.org/10.1016/0038-1101(66)90127-4):

.. math::

    J = \frac{q N_c v_R}{1 + v_R/v_D}\, e^{-q\phi_B/kT}
        \left(e^{qV/kT} - 1\right),

with :math:`E_m = \sqrt{2qN_D(V_{bi} - V - kT/q)/\varepsilon}` the field
at the contact.  Changing the electron mobility moves the diode from the
diffusion limit (:math:`v_D \ll v_R`) to the thermionic limit
(:math:`v_D \gg v_R`).  The capacitance-voltage check of the same diode is
on the device benchmark page for the Schottky diode.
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
phi_B = 0.8


def diode(mobility, hmax_um=0.1):
    parameters = hypothetical_ab.default_parameters()
    parameters.acceptor_total_cm3 = 1e5
    parameters.donor_total_cm3 = 1e5
    parameters.donor_mobility_cm2_Vs = 0.0
    parameters.right_donor_concentration_cm3 = 1e5
    parameters.electron_mobility_cm2_Vs = mobility
    conditions, defects, rxns = quiet(hypothetical_ab.setup, parameters)
    del conditions['thickness_um']
    conditions.layers = [dict(name='n', thickness_um=5.0, donor_density_cm3=ND)]
    conditions.EFs_ref = ['Ec', 'bulk']           # left face: E_c - E_F = phi_B; right face ohmic
    conditions.EFs_left_eV = phi_B
    conditions.schottky_thermionic_emission_contact = True
    conditions.schottky_ifl_eps_r = 1e12          # no image-force lowering in the formula
    conditions.carrier_surface_velocity_left_cm_s = [np.nan, np.nan]
    conditions.carrier_vsat_cm_s = [np.nan, np.nan]
    conditions.carrier_vsat_beta = [np.nan, np.nan]
    conditions.bias_series_resistance_ohm = 0.0
    conditions.device_area_cm2 = 1.0
    conditions.steady_state = True
    conditions.mesh_hmax_um = hmax_um
    return conditions, defects, rxns, parameters


def steady(problem, V):
    conditions, defects, rxns, _ = problem
    run = copy.deepcopy(conditions)
    run.bias_times_s = [0.0]
    run.bias_voltages_V = [V]
    run.t_out = [1e-9, 1e-6]
    return quiet(D3RP1D_TD, run, defects, rxns, accept_warnings=True)


problem = diode(500.0)
conditions, _, _, parameters = problem
q = conditions.q
kT = conditions.kB * 300
eps = conditions.eps_r * conditions.eps0
Nc = parameters.Nc_cm3
v_R = 120.17 * parameters.electron_thermal_mass * 300 ** 2 / (q * Nc)   # A* = 120.17 m*/m0 A cm^-2 K^-2
Vbi = phi_B - kT * np.log(Nc / ND)


def crowell_sze(mobility, V):
    E_m = np.sqrt(2 * q * ND * (Vbi - V - kT) / eps)
    return q * Nc * v_R / (1 + v_R / (mobility * E_m)) * np.exp(-phi_B / kT) * (np.exp(V / kT) - 1)


# %%
# Current against bias for three mobilities
# -----------------------------------------

voltages = np.array([-1.0, -0.5, 0.1, 0.2, 0.3])
fig, (iv, error) = plt.subplots(1, 2, figsize=(10, 4.2))
for mobility in (5.0, 500.0, 5e4):
    problem = diode(mobility)
    J_solver = np.array([steady(problem, V).currents.J_total[-1] for V in voltages])
    J_formula = np.array([crowell_sze(mobility, V) for V in voltages])
    ratio = v_R / (mobility * np.sqrt(2 * q * ND * (Vbi - kT) / eps))
    print(f'mobility {mobility:7g}: v_R/v_D at 0 V = {ratio:7.3g}, J_solver / J_formula - 1 = '
          + ', '.join(f'{e:+.4f}' for e in J_solver / J_formula - 1))
    line, = iv.semilogy(voltages, np.abs(J_formula), '-', label=f'mobility {mobility:g}')
    iv.semilogy(voltages, np.abs(J_solver), 'o', color=line.get_color())
    error.plot(voltages, J_solver / J_formula - 1, 'o-', color=line.get_color(), label=f'mobility {mobility:g}')
iv.set_xlabel('Bias (V)')
iv.set_ylabel('|J| (A cm$^{-2}$): lines Crowell-Sze, dots solver')
iv.legend(fontsize=8)
iv.grid(True, which='both', alpha=0.4)
error.set_xlabel('Bias (V)')
error.set_ylabel('J_solver / J_Crowell-Sze - 1')
error.legend(fontsize=8)
error.grid(True, alpha=0.4)
fig.tight_layout()

# %%
# In the thermionic limit (mobility 5e4) the two agree to 1e-3 or better.
# Toward the diffusion limit the difference grows to a few percent: the
# Crowell-Sze form takes the drift velocity at the field maximum and
# treats the two limits as series resistances, which is an interpolation,
# while the solver integrates drift and diffusion through the actual
# depletion region.  The difference grows with forward bias as the field
# falls.
#
# Depletion width and band diagram
# --------------------------------
#
# The depletion width is measured from the solved charge, :math:`W =
# \int (N_D - n)\,dx / N_D`, and compared with the depletion
# approximation :math:`W = \sqrt{2\varepsilon(V_{bi} - V - kT/q)/(qN_D)}`.

problem = diode(500.0)
for V in (-1.0, 0.0, 0.3):
    P = steady(problem, V).prof[-1]
    W_solver = np.trapezoid(ND - P.C[:, 0], P.x_um * 1e-4) / ND
    W_formula = np.sqrt(2 * eps * (Vbi - V - kT) / (q * ND))
    print(f'V = {V:+.1f} V: W solver {1e4 * W_solver:.4f} um, formula {1e4 * W_formula:.4f} um, ratio - 1 = {W_solver / W_formula - 1:+.1e}')
    if V == -1.0:
        fig, ax = plt.subplots(figsize=(7, 3.8))
        ax.plot(P.x_um, P.EC, label='$E_c$')
        ax.plot(P.x_um, P.EFn, 'k--', label='$E_{Fn}$')
        ax.axvline(1e4 * W_formula, color='gray', ls=':', label='W, depletion approximation')
        ax.set_xlim(0, 1.5)
        ax.set_xlabel('Depth (um)')
        ax.set_ylabel('Energy (eV)')
        ax.set_title('Reverse bias 1 V')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.4)
        fig.tight_layout()

# %%
# Mesh
# ----
#
# The current changes by less than 1e-5 between meshes, so the 1 %
# difference at mobility 500 is the Crowell-Sze interpolation, not the
# mesh.

for hmax in (0.4, 0.1, 0.025):
    J = steady(diode(500.0, hmax), 0.2).currents.J_total[-1]
    print(f'hmax {hmax:5.3f} um: J at 0.2 V = {J:.6e} A/cm2, J / Crowell-Sze - 1 = {J / crowell_sze(500.0, 0.2) - 1:+.4f}')
