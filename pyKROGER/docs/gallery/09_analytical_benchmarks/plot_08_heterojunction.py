r"""
Abrupt p/n heterojunction: the Anderson model
=============================================

A p layer (1 um, :math:`N_A` = 1e17 cm\ :sup:`-3`) on an n layer (2 um,
:math:`N_D` = 1e16 cm\ :sup:`-3`) of a different material: the n layer has
an electron affinity 0.1 eV larger, a band gap 0.2 eV wider, a
permittivity of 12 instead of 10 and twice the conduction band density of
states.  Each layer gives its own bands in ``conditions.layers``
(``electron_affinity_eV``, ``band_gap_eV``, ``Nc_cm3``, ``Nv_cm3``,
``eps_r``), next to the material's own affinity
``conditions.electron_affinity_eV``.

In the Anderson model (Anderson, Solid-State Electron. 5, 341 (1962),
https://doi.org/10.1016/0038-1101(62)90115-6; Sze and Ng, *Physics of
Semiconductor Devices*, 3rd ed., Wiley (2006), ch. 2,
https://doi.org/10.1002/0470068329) the vacuum level is continuous, so the
conduction band steps by :math:`\Delta E_c = -\Delta\chi` and the valence
band by :math:`\Delta E_v = \Delta E_c - \Delta E_g` at the interface.  The
built-in voltage is the difference of the two bulk Fermi levels,

.. math::

    qV_{bi} = E_{F,n} - E_{F,p}, \qquad
    E_{F,p} = -(\chi_p + E_{g,p}) + kT\ln\frac{N_{v,p}}{N_A}, \qquad
    E_{F,n} = -\chi_n - kT\ln\frac{N_{c,n}}{N_D},

and, with the electric displacement continuous at the interface, the
depletion approximation splits it in the ratio
:math:`V_p/V_n = \epsilon_n N_D/(\epsilon_p N_A)`.  Each side's share also
carries the :math:`kT` of its majority carriers' tail, so the band bending
on the p side is :math:`(V_{bi} - 2kT)\,\epsilon_n N_D/(\epsilon_p N_A +
\epsilon_n N_D) + kT`.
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


NA, ND = 1e17, 1e16
chi_p = 4.0
parameters = hypothetical_ab.default_parameters()
parameters.acceptor_total_cm3 = 1e5                # the layers' doping is the only doping
parameters.donor_total_cm3 = 1e5
parameters.donor_mobility_cm2_Vs = 0.0
parameters.right_donor_concentration_cm3 = 1e5
base, defects, rxns = quiet(hypothetical_ab.setup, parameters)
del base['thickness_um']
base.electron_affinity_eV = chi_p                  # the material (and the p layer)
base.EFs_ref = ['bulk', 'bulk']
base.carrier_vsat_cm_s = [np.nan, np.nan]
base.carrier_vsat_beta = [np.nan, np.nan]
base.bias_series_resistance_ohm = 0.0
base.device_area_cm2 = 1.0
base.steady_state = True
base.mesh_hmax_um = 0.02
base.bias_times_s = [0.0]
base.t_out = [1e-9, 1e-6]
kT = base.kB * 300


def junction(n_layer, voltage=0.0, thermionic='Off'):
    conditions = copy.deepcopy(base)
    conditions.layers = [dict(name='p', thickness_um=1.0, acceptor_density_cm3=NA),
                         dict(name='n', thickness_um=2.0, donor_density_cm3=ND, **n_layer)]
    conditions.bias_voltages_V = [voltage]
    conditions.heterojunction_thermionic_flag = thermionic
    return quiet(D3RP1D_TD, conditions, defects, rxns)


# %%
# Equilibrium against Anderson
# ----------------------------

dchi, dEg, eps_n, Nc_n = 0.1, 0.2, 12.0, 2 * parameters.Nc_cm3
result = junction(dict(electron_affinity_eV=chi_p + dchi, band_gap_eV=parameters.band_gap_eV + dEg,
                       eps_r=eps_n, Nc_cm3=Nc_n))
P = result.prof[-1]
EF_p = -(chi_p + parameters.band_gap_eV) + kT * np.log(parameters.Nv_cm3 / NA)
EF_n = -(chi_p + dchi) - kT * np.log(Nc_n / ND)
Vbi = EF_n - EF_p
share_p = eps_n * ND / (base.eps_r * NA + eps_n * ND)
interface = int(np.argmin(np.abs(P.x_um - 1.0)))
print(f'built-in voltage: solver {P.psi[-1] - P.psi[0]:.6f} V, Anderson {Vbi:.6f} V')
print(f'p-side bending:  solver {P.psi[interface] - P.psi[0]:.4f} V, '
      f'depletion with kT {(Vbi - 2 * kT) * share_p + kT:.4f} V')
print(f'EFn flat to {np.ptp(P.EFn[P.C[:, 0] > 1]):.1e} eV, EFp flat to {np.ptp(P.EFp[P.C[:, 1] > 1]):.1e} eV')

fig, ax = plt.subplots(figsize=(6.5, 4.2))
ax.plot(P.x_um, P.EC, label='$E_c$')
ax.plot(P.x_um, P.EV, label='$E_v$')
ax.plot(P.x_um, P.EFn, 'k--', lw=1, label='$E_F$')
ax.axvline(1.0, color='0.6', lw=0.8)
ax.set_xlabel('Depth (um)')
ax.set_ylabel('Energy (eV, KROGER scale)')
ax.legend()
ax.grid(True, alpha=0.4)
fig.tight_layout()

# %%
# The built-in voltage is exact, the band bending on each side agrees with
# the depletion approximation to 2e-4 V, and the Fermi level is flat across
# the band offsets, which is detailed balance with position-dependent bands.
#
# A spike, with and without thermionic emission
# ---------------------------------------------
#
# With an affinity 0.3 eV smaller in the n layer, the conduction band of
# the n layer sits 0.3 eV higher and the electrons injected from it into
# the p layer cross a spike at the interface.  Drift-diffusion treats the
# step like any other change of the band over the first cell past the
# interface.  With ``conditions.heterojunction_thermionic_flag = 'On'``
# the band carriers cross each layer interface by thermionic emission
# instead, at the Richardson velocity :math:`v_R = \sqrt{kT/2\pi m^*}`
# from the higher side (Perlman and Feucht, Solid-State Electron. 7, 911
# (1964), https://doi.org/10.1016/0038-1101(64)90070-X), which leaves the
# equilibrium as it is and lowers the forward current when the emission,
# not the diffusion, is the slower step.

spike = dict(electron_affinity_eV=chi_p - 0.3, band_gap_eV=parameters.band_gap_eV + 0.4, eps_r=12.0, Nc_cm3=Nc_n)
voltages = [1.0, 1.1, 1.2, 1.3]
fig, ax = plt.subplots(figsize=(6.5, 4.2))
for thermionic, marker in (('Off', 'o'), ('On', 's')):
    currents = [abs(junction(spike, V, thermionic).currents.J_total[-1]) for V in voltages]
    print(f'thermionic {thermionic}: J = ' + ', '.join(f'{J:.2e}' for J in currents) + ' A/cm2 at ' +
          ', '.join(f'{V} V' for V in voltages))
    ax.semilogy(voltages, currents, marker + '-', label=f'thermionic {thermionic}')
ax.set_xlabel('Forward bias (V)')
ax.set_ylabel('|J| (A/cm$^2$)')
ax.legend()
ax.grid(True, which='both', alpha=0.4)
fig.tight_layout()
