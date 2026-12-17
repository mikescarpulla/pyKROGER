r"""
Space-charge-limited current: Mott-Gurney and the trap-filled limit
===================================================================

An undoped layer between two contacts that inject electrons (the Fermi
level at the band edge, ``EFs_ref = ['Ec', 'Ec']``, both faces ohmic for
electrons and blocking for holes).  Once the injected charge exceeds the
material's own, the current is limited by its space charge.  Without traps
the drift-only result is the Mott-Gurney law (Mott and Gurney, *Electronic
Processes in Ionic Crystals*, Oxford (1940)):

.. math::

    J_{MG} = \frac{9}{8}\,\varepsilon\mu\,\frac{V^2}{L^3}.

With a shallow electron trap of density :math:`N_t` at :math:`E_c - E_t`,
only the fraction :math:`\theta = n/(n + n_t) \approx (N_c/N_t)
e^{-E_t/kT}` of the injected charge is free, so :math:`J = \theta J_{MG}`,
until the traps are filled at the trap-filled-limit voltage, after which
the current jumps to :math:`J_{MG}` (Lampert, Phys. Rev. 103, 1648 (1956),
https://doi.org/10.1103/PhysRev.103.1648):

.. math::

    V_{TFL} = \frac{q N_t L^2}{2\varepsilon}.

Both laws leave out diffusion.  A third reference keeps it: the exact
single-carrier drift-diffusion problem with :math:`n = N_c` at both faces,
solved here independently with ``scipy.integrate.solve_bvp``.
"""

import contextlib
import copy
import io

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_bvp

from pykroger import D3RP1D_TD
from pykroger.d3rp import hypothetical_ab


def quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def layer(L_um, Nt=1e5, Et_below_Ec=0.4):
    """Undoped layer L_um thick; the material's acceptor X_B is the electron trap (0/-1) at E_c - Et_below_Ec."""
    parameters = hypothetical_ab.default_parameters()
    parameters.acceptor_total_cm3 = Nt
    parameters.acceptor_level_above_Ev_eV = parameters.band_gap_eV - Et_below_Ec
    parameters.donor_total_cm3 = 1e5
    parameters.donor_mobility_cm2_Vs = 0.0
    parameters.right_donor_concentration_cm3 = 1e5
    conditions, defects, rxns = quiet(hypothetical_ab.setup, parameters)
    del conditions['thickness_um']
    conditions.layers = [dict(name='i', thickness_um=L_um)]
    conditions.EFs_ref = ['Ec', 'Ec']
    conditions.EFs_left_eV = 0.0
    conditions.EFs_right_eV = 0.0
    conditions.carrier_surface_velocity_left_cm_s = [np.inf, 0.0]     # inject electrons, block holes
    conditions.carrier_surface_velocity_right_cm_s = [np.inf, 0.0]
    conditions.carrier_vsat_cm_s = [np.nan, np.nan]
    conditions.carrier_vsat_beta = [np.nan, np.nan]
    conditions.bias_series_resistance_ohm = 0.0
    conditions.device_area_cm2 = 1.0
    conditions.steady_state = True
    conditions.mesh_hmax_um = 0.002 * L_um       # the field and density vary over the whole layer
    return conditions, defects, rxns, parameters


def current(problem, V):
    conditions, defects, rxns, _ = problem
    run = copy.deepcopy(conditions)
    run.bias_times_s = [0.0]
    run.bias_voltages_V = [V]
    run.t_out = [1e-9, 1e-6]
    return abs(quiet(D3RP1D_TD, run, defects, rxns, accept_warnings=True).currents.J_total[-1])


def drift_diffusion_reference(V, L, mu, Nc, eps, kT, q):
    """Exact trap-free single-carrier drift-diffusion with n = Nc at both faces; unknowns ln n, E, psi and J."""
    D = mu * kT

    def rhs(x, y, p):
        n = np.exp(y[0])
        return np.vstack([(p[0] / (q * n) - mu * y[1]) / D, -q * n / eps, -y[1]])

    J_mg = 9 / 8 * eps * mu * V ** 2 / L ** 3
    x = np.unique(np.r_[0.0, np.geomspace(1e-9, L / 2, 400), L - np.geomspace(1e-9, L / 2, 400), L])
    E = -np.sqrt(np.maximum(2 * J_mg * x / (eps * mu), 1e-30))
    n = np.clip(eps * np.sqrt(J_mg / (eps * mu)) / (q * np.sqrt(np.maximum(2 * x, 1e-12))), 1e10, Nc)
    y = np.vstack([np.log(n), E, -np.cumsum(np.r_[0, np.diff(x)] * E)])
    J = -J_mg * 0.01
    for Vs in np.geomspace(min(0.05, V), V, 12):        # continuation in the voltage
        bc = (lambda a, b, p, Vs=Vs: np.array([a[0] - np.log(Nc), b[0] - np.log(Nc), a[2], b[2] - Vs]))
        solution = solve_bvp(rhs, bc, x, y, p=[J], tol=1e-5, max_nodes=1000000)
        x, y, J = solution.x, solution.y, solution.p[0]
    return abs(J)


# %%
# Trap-free layer, 5 um
# ---------------------

L_um = 5.0
problem = layer(L_um)
conditions, _, _, parameters = problem
q = conditions.q
kT = conditions.kB * 300
eps = conditions.eps_r * conditions.eps0
mu = parameters.electron_mobility_cm2_Vs
L = L_um * 1e-4
voltages = np.array([0.5, 1, 2, 5, 10, 20])
J_solver = np.array([current(problem, V) for V in voltages])
J_mg = 9 / 8 * eps * mu * voltages ** 2 / L ** 3
for V, J in zip(voltages[[0, 2, 4]], J_solver[[0, 2, 4]]):
    J_ref = drift_diffusion_reference(V, L, mu, parameters.Nc_cm3, eps, kT, q)
    print(f'V = {V:5.1f} V: J / J_Mott-Gurney = {J / (9 / 8 * eps * mu * V ** 2 / L ** 3):.4f}, '
          f'J / J_drift-diffusion - 1 = {J / J_ref - 1:+.1e}')

fig, ax = plt.subplots(figsize=(7, 4.2))
ax.loglog(voltages, J_solver, 'o', label='solver')
ax.loglog(voltages, J_mg, '-', label='Mott-Gurney')
ax.set_xlabel('Bias (V)')
ax.set_ylabel('J (A cm$^{-2}$)')
ax.set_title('Trap-free, 5 um')
ax.legend()
ax.grid(True, which='both', alpha=0.4)
fig.tight_layout()

# %%
# The solver agrees with the exact drift-diffusion problem to a few 1e-4
# (the mesh error of the drift-dominated interior).  Both lie above
# Mott-Gurney by 11 % at 20 V and more at low bias: diffusion from the
# contacts fills the layer with charge that the drift-only law leaves out,
# and the ratio approaches 1 only slowly, roughly as :math:`V^{-2/3}`.
#
# A layer with a shallow electron trap, 20 um
# -------------------------------------------
#
# :math:`N_t` = 1e15 cm\ :sup:`-3` at :math:`E_c` - 0.3 eV gives
# :math:`\theta` = 0.018 and :math:`V_{TFL}` = 362 V.  The layer is thick
# so that diffusion from the contacts does not fill the traps at zero
# bias: the electron density it leaves in the middle,
# :math:`\sim 8\varepsilon kT/(q^2L^2)`, must stay well below
# :math:`n_t = N_c e^{-E_t/kT}`.

L_um = 20.0
Nt = 1e15
Et = 0.3
problem = layer(L_um, Nt, Et)
L = L_um * 1e-4
theta = parameters.Nc_cm3 / Nt * np.exp(-Et / kT)
theta = theta / (1 + theta)
V_TFL = q * Nt * L ** 2 / (2 * eps)
print(f'theta = {theta:.3g}, V_TFL = {V_TFL:.0f} V')
voltages = np.array([5, 20, 50, 100, 200, 300, 500, 1000])
J_solver = np.array([current(problem, V) for V in voltages])
J_mg = 9 / 8 * eps * mu * voltages ** 2 / L ** 3
for V, J, J0 in zip(voltages, J_solver, J_mg):
    print(f'V = {V:5.0f} V: J / J_MG = {J / J0:.4f}, J / (theta J_MG) = {J / (theta * J0):.3f}')

fig, ax = plt.subplots(figsize=(7, 4.2))
ax.loglog(voltages, J_solver, 'o', label='solver')
ax.loglog(voltages, J_mg, '-', label='Mott-Gurney, traps filled')
ax.loglog(voltages, theta * J_mg, '--', label=r'$\theta\,J_{MG}$, shallow traps')
ax.axvline(V_TFL, color='gray', ls=':', label='$V_{TFL}$')
ax.set_xlabel('Bias (V)')
ax.set_ylabel('J (A cm$^{-2}$)')
ax.set_title('Electron trap 1e15 cm$^{-3}$ at $E_c$ - 0.3 eV, 20 um')
ax.legend(fontsize=8)
ax.grid(True, which='both', alpha=0.4)
fig.tight_layout()

# %%
# Well below :math:`V_{TFL}` the current follows :math:`\theta J_{MG}`, 23
# to 50 % above it for the same diffusion reason as the trap-free layer; the
# knee sits at :math:`V_{TFL}`, and above it the current approaches
# :math:`J_{MG}`.  The knee is a smooth rise over a decade of bias, not
# Lampert's vertical step: Lampert's step assumes the traps fill
# everywhere at once, while in the solver (as in a real layer) they fill
# from the contacts inward and the Fermi level passes the trap level
# over a few kT.  The trap occupancy comes from the capture and emission
# reactions, in detailed balance with the electrons.
