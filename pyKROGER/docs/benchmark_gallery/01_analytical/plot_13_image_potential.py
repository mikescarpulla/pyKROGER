r"""
Schottky diode: thermionic emission over the image-lowered barrier
==================================================================

A charge near a metal is attracted by its image.  With
``conditions.image_potential_flag = 'On'`` (off by default;
``pykroger.d3rp.image_potential``) every charged species, band carriers and
defects alike, gets the image energy

.. math::

    E(x) = -\frac{Z^2 q}{16\pi\epsilon_0\epsilon_r \max(x, d_c)}

at distance :math:`x` from a Schottky contact, with
:math:`\epsilon_r` = ``schottky_ifl_eps_r`` for band carriers and
``eps_r`` for defects and :math:`d_c` = ``image_potential_cutoff_nm``
(default 0.2 nm).  The energy enters the bands like the position-dependent
bands of layers, so it moves the carriers, the defects and the trap levels
of trap-assisted tunneling, Hurkx and Poole-Frenkel.

For the band electrons, the image added to the field of the depletion
region lowers the barrier by the Schottky effect (Sze and Ng, Physics of
Semiconductor Devices, 3rd ed., Wiley 2007, section 3.2.4,
https://doi.org/10.1002/9780470068328)

.. math::

    \Delta\phi = \sqrt{\frac{q E_m}{4\pi\epsilon_s}}, \qquad
    E_m = \sqrt{\frac{2 q N_D (V_{bi} - V - kT/q)}{\epsilon_s}},

and in the thermionic limit (a high mobility, so diffusion does not limit
the current) the current is

.. math::

    J = q N_c v_R\, e^{-(\phi_B - \Delta\phi)/kT}\left(e^{qV/kT} - 1\right),
    \qquad v_R = \frac{A^* T^2}{q N_c}.

The diode here is a 0.8 eV barrier on 5 um of n-type semiconductor
(:math:`N_D` = 1e16 cm\ :sup:`-3`, electron mobility 5e4
cm\ :sup:`2`/V s) with the thermionic contact
(``schottky_thermionic_emission_contact``).  Its own field-based
image-force lowering (the switch's default without the image potential)
is the second solver curve.
"""

import contextlib
import copy
import io

import matplotlib.pyplot as plt
import numpy as np

from pykroger import D3RP1D_TD
from pykroger.d3rp import hypothetical_ab
from pykroger.d3rp.image_potential import image_energy_eV


def quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


ND = 1e16
phi_B = 0.8
parameters = hypothetical_ab.default_parameters()
parameters.acceptor_total_cm3 = 1e5
parameters.donor_total_cm3 = 1e5
parameters.donor_mobility_cm2_Vs = 0.0
parameters.right_donor_concentration_cm3 = 1e5
parameters.electron_mobility_cm2_Vs = 5e4
base, defects, rxns = quiet(hypothetical_ab.setup, parameters)
del base['thickness_um']
base.layers = [dict(name='n', thickness_um=5.0, donor_density_cm3=ND)]
base.EFs_ref = ['Ec', 'bulk']
base.EFs_left_eV = phi_B
base.schottky_thermionic_emission_contact = True
base.schottky_ifl_eps_r = float(base.eps_r)
base.carrier_surface_velocity_left_cm_s = [np.nan, np.nan]
base.carrier_vsat_cm_s = [np.nan, np.nan]
base.carrier_vsat_beta = [np.nan, np.nan]
base.bias_series_resistance_ohm = 0.0
base.device_area_cm2 = 1.0
base.steady_state = True
base.mesh_hmax_um = 0.1
base.mesh_h0_nm = 0.1          # the image well and the barrier top need sub-nm cells
base.bias_times_s = [0.0]
base.t_out = [1e-9, 1e-6]


def current(voltage, image):
    conditions = copy.deepcopy(base)
    conditions.bias_voltages_V = [voltage]
    if image:
        conditions.image_potential_flag = 'On'
    result = quiet(D3RP1D_TD, conditions, defects, rxns, accept_warnings=True)
    return float(np.ravel(result.currents.J_total)[-1])


q = base.q
kT = base.kB * 300
eps_s = base.eps_r * base.eps0
Nc = parameters.Nc_cm3
v_R = 120.17 * parameters.electron_thermal_mass * 300 ** 2 / (q * Nc)
V_bi = phi_B - kT * np.log(Nc / ND)


def lowering(V):
    E_m = np.sqrt(2 * q * ND * (V_bi - V - kT) / eps_s)
    return np.sqrt(q * E_m / (4 * np.pi * eps_s))


def thermionic(V, lowered=True):
    barrier = phi_B - (lowering(V) if lowered else 0.0)
    return q * Nc * v_R * np.exp(-barrier / kT) * (np.exp(V / kT) - 1)


voltages = np.array([-0.25, -0.5, -1.0, -2.0, -4.0])
J_image = np.array([current(V, True) for V in voltages])
J_field = np.array([current(V, False) for V in voltages])
for V, a, b in zip(voltages, J_image, J_field):
    print(f'V {V:+.2f} V: lowering {1e3 * lowering(V):5.1f} meV, J {a:.4e} A/cm2 with the image '
          f'({100 * (a / thermionic(V) - 1):+.2f} % from the formula), field-based {100 * (b / thermionic(V) - 1):+.2f} %')

fine = np.linspace(-4.2, -0.1, 200)
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
axes[0].semilogy(-fine, -thermionic(fine), 'k-', lw=1, label='thermionic, lowered barrier')
axes[0].semilogy(-fine, -thermionic(fine, lowered=False), 'k--', lw=1, label='thermionic, no lowering')
axes[0].semilogy(-voltages, -J_image, 'o', ms=5, label='solver, image potential')
axes[0].semilogy(-voltages, -J_field, 'x', ms=6, label='solver, field-based lowering')
axes[0].set_xlabel('Reverse bias (V)')
axes[0].set_ylabel(r'$|J|$ (A cm$^{-2}$)')
axes[0].legend(fontsize=8)

# the image energies themselves: a band electron (charge 1, schottky_ifl_eps_r)
# and a charge-3 ion (eps_r) near the metal, with the 0.2 nm cutoff
distance_nm = np.linspace(0.0, 5.0, 501)
energies = image_energy_eV([1, 3], [base.schottky_ifl_eps_r, base.eps_r], distance_nm, 0.2)
axes[1].plot(distance_nm, -energies[0], label='charge 1 (band electron)')
axes[1].plot(distance_nm, -energies[1], label='charge 3 (ion)')
axes[1].set_xlabel('Distance from the metal (nm)')
axes[1].set_ylabel('Image energy (eV)')
axes[1].set_ylim(-1.8, 0.05)
axes[1].legend(fontsize=8)
for ax in axes:
    ax.grid(True, alpha=0.3)
fig.tight_layout()

# %%
# The solver's current follows thermionic emission over the lowered barrier
# to 0.6 % from -0.25 to -4 V, and the thermionic contact's own field-based
# lowering (no image potential) to about 1 %: for the band electrons the two
# give the same lowering, and the image potential adds the image of every
# other charged species.  The lowering grows from 29 to 43 meV over this
# range, which raises the reverse current by a factor of 3 to 5 over the
# unlowered barrier.
#
# The right panel shows why the cutoff matters: the image energy goes as
# :math:`Z^2`, so a charge-3 ion 0.2 nm from the metal sits 1.6 eV below its
# bulk energy, and mobile ions collect in that well.  The checker notes the
# deepest well of a run and warns when the cutoff is under 0.1 nm.
