r"""
Trap emission after a reverse-bias step
=======================================

A Schottky diode on n-type material (1e16 cm\ :sup:`-3`) with an electron
trap: the material's acceptor :math:`X_B` (0/-1), 1e15 cm\ :sup:`-3` at
:math:`E_c` - 0.45 eV, immobile.  At 0 V the traps in most of the
depletion region hold electrons.  When the bias steps to -3 V, the traps
in the depleted region empty by thermal emission, the basis of
capacitance transient spectroscopy (Lang, J. Appl. Phys. 45, 3023 (1974),
https://doi.org/10.1063/1.1663719).  Where no free electrons are left to
be recaptured, the trapped density decays as :math:`e^{-e_n t}`, with the
emission rate from detailed balance with capture (Shockley and Read, Phys.
Rev. 87, 835 (1952), https://doi.org/10.1103/PhysRev.87.835):

.. math::

    e_n = \sigma_n v_{th} N_c\, e^{-(E_c - E_t)/kT}, \qquad
    v_{th} = \sqrt{3kT/m^*_{th}}.

:math:`\sigma_n` = 1e-15 cm\ :sup:`2` is KROGER's default electron
capture cross section of a neutral center (``rxns_default_sigma``).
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
Nt = 1e15
Et = 0.45
parameters = hypothetical_ab.default_parameters()
parameters.acceptor_total_cm3 = Nt
parameters.acceptor_level_above_Ev_eV = parameters.band_gap_eV - Et
parameters.donor_total_cm3 = 1e5
parameters.donor_mobility_cm2_Vs = 0.0
parameters.right_donor_concentration_cm3 = 1e5
conditions, defects, rxns = quiet(hypothetical_ab.setup, parameters)
del conditions['thickness_um']
conditions.layers = [dict(name='n', thickness_um=3.0, donor_density_cm3=ND)]
conditions.EFs_ref = ['Ec', 'bulk']
conditions.EFs_left_eV = 0.8                       # Schottky barrier 0.8 eV
conditions.schottky_thermionic_emission_contact = True
conditions.schottky_ifl_eps_r = 1e12
conditions.carrier_surface_velocity_left_cm_s = [np.nan, np.nan]
conditions.carrier_vsat_cm_s = [np.nan, np.nan]
conditions.carrier_vsat_beta = [np.nan, np.nan]
conditions.bias_series_resistance_ohm = 0.0
conditions.device_area_cm2 = 1.0
conditions.steady_state = True                     # start from the steady state at 0 V
conditions.mesh_hmax_um = 0.02
kT = conditions.kB * 300
v_th = 100 * np.sqrt(3 * conditions.kB * conditions.q * 300 / (parameters.electron_thermal_mass * conditions.mo))
e_n = 1e-15 * v_th * parameters.Nc_cm3 * np.exp(-Et / kT)
print(f'v_th = {v_th:.3e} cm/s, e_n = {e_n:.1f} 1/s')


def step(rtol):
    run = copy.deepcopy(conditions)
    run.solver.rtol = rtol
    run.bias_times_s = [0.0, 1e-9]
    run.bias_voltages_V = [0.0, -3.0]
    run.t_out = np.r_[1e-9, np.geomspace(1e-6, 6 / e_n, 40)]
    return quiet(D3RP1D_TD, run, defects, rxns, accept_warnings=True)


final = copy.deepcopy(conditions)
final.bias_times_s = [0.0]
final.bias_voltages_V = [-3.0]
final.t_out = [1e-9, 1e-6]
final = quiet(D3RP1D_TD, final, defects, rxns, accept_warnings=True)


# %%
# The trapped density in the depletion region
# -------------------------------------------
#
# At a depth of 0.16 um, inside the depletion region at both biases, for
# the earlier default time tolerance (``solver.rtol`` 0.02), the default
# 1e-3 and a tight 2e-4.  The
# steady state at -3 V still holds a few traps filled; that remainder
# :math:`n_{T\infty}` is subtracted, so the comparison is of
# :math:`(n_T - n_{T\infty})/(n_{T0} - n_{T\infty})` with
# :math:`e^{-e_n t}`.

fig, (decay, error) = plt.subplots(1, 2, figsize=(10, 4.2))
for rtol in (0.02, 1e-3, 2e-4):
    result = step(rtol)
    t = np.array(result.t)
    names = list(result.names)
    trapped = names.index('X_{B}^{-1}')
    node = np.argmin(np.abs(result.prof[0].x_um - 0.16))
    occupancy = np.array([P.C[node, trapped] for P in result.prof])
    remainder = np.interp(result.prof[0].x_um[node], final.prof[-1].x_um, final.prof[-1].C[:, trapped])
    ratio = (occupancy - remainder) / (occupancy[0] - remainder)
    later = t > 2e-9
    deviation = np.abs(ratio[later] - np.exp(-e_n * t[later])) / np.exp(-e_n * t[later])
    print(f'rtol {rtol:g}: largest |n_T / (n_T0 exp(-e_n t)) - 1| up to e_n t = 1: {deviation[e_n * t[later] <= 1].max():.1e}, '
          f'up to e_n t = 4: {deviation[e_n * t[later] <= 4].max():.1e}')
    decay.semilogy(e_n * t[later], ratio[later], 'o', ms=4, label=f'solver, rtol {rtol:g}')
    error.loglog(e_n * t[later], deviation, 'o-', ms=3, label=f'rtol {rtol:g}')
decay.semilogy(e_n * t[later], np.exp(-e_n * t[later]), 'k-', label='$e^{-e_n t}$')
decay.set_xlabel('$e_n t$')
decay.set_ylabel(r'$(n_T - n_{T\infty})/(n_{T0} - n_{T\infty})$')
decay.legend(fontsize=8)
decay.grid(True, alpha=0.4)
error.set_xlabel('$e_n t$')
error.set_ylabel('relative difference from $e^{-e_n t}$')
error.legend(fontsize=8)
error.grid(True, which='both', alpha=0.4)
fig.tight_layout()

# %%
# Over the first time constant the decay follows :math:`e^{-e_n t}` to
# 3e-4 at the default tolerance and 1e-4 at rtol 2e-4, so the emission
# rate and its detailed balance with capture are right.  Later the
# difference grows with the time-step error: the step size is chosen to
# keep each step's error near rtol, and those errors add up over a long
# decay, at four time constants to 10 % for rtol 0.02 (the default before
# December 2026), 2 % for the default 1e-3 and 1 % for 2e-4 (the global
# error falls roughly as rtol\ :sup:`0.5`).  Set
# ``conditions.solver.rtol`` to 2e-4 when a long transient must be right
# to better than 1 %.
#
# At the edge of the depletion region, where the free electron density is
# not negligible, recapture slows the decay to :math:`e_n + c_n n`, as in
# a real junction; that region is the "lambda" correction of capacitance
# transient analysis and is left out of the comparison.
