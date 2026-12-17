"""E22: KROGER.D3RP1D for a made-up binary semiconductor AB (Eg = 2 eV) at
300 K with a mobile interstitial donor (pykroger.d3rp.hypothetical_ab).

Defects: shallow acceptor X_B (Ev + 0.05 eV, 1e16 cm^-3, immobile) and
shallow interstitial donor M_i (Ec - 0.05 eV, 0.9e16 cm^-3, mobility 10
cm2/Vs), so the 10 um wafer starts p-type (net 1e15 cm^-3).  Electrons 500,
holes 100 cm2/Vs.  The interstitial sites (5e22 cm^-3) are limited by site
exclusion, so M_i can never exceed 5e22 cm^-3.
Surfaces: left (x = 0) Fermi level pinned at midgap for electrons and holes,
no flux of M_i; right (x = L) ohmic for electrons and holes, M_i held at
0.9e16 cm^-3.  The wafer floats (zero total current).

The midgap pinning depletes the p-type wafer near the left surface; the
field pushes the positive donors out of the depletion region toward the
bulk and out through the right contact.  While the ions move, the hole
current that balances their current must cross the barrier at the left
surface, so an open-circuit voltage builds up (vR, up to ~0.65 V) and the
ions leave only as fast as holes can be supplied: the last part of the
relaxation takes ~1e3 s, not the ~1e-5 s of ionic diffusion across the wafer.

Checks:
  (a) steady state: the profiles stop changing and vR -> 0;
  (b) the steady state is the thermodynamic equilibrium: an independent
      Poisson-Boltzmann solve on the same mesh (carriers, X_B chargestates
      and lattice-gas M_i, all at the single Fermi level E_ref, M_i in
      equilibrium with the right contact) gives the same psi and
      concentrations;
  (c) X_B (immobile, no flux) is conserved; M_i stays below the
      interstitial site density.
Run with --plot for the figure.
"""

import sys
import time

import numpy as np
import scipy.sparse as sparse
import scipy.sparse.linalg as sparse_linalg

import _setup  # noqa: F401
from pykroger.d3rp import D3RP1D, hypothetical_ab
from pykroger.loops import report_check

parameters = hypothetical_ab.default_parameters()
print('Hypothetical AB:')
for key, value in parameters.items():
    print(f'  {key:<32s} {value:g}')
conditions, defects, rxns = hypothetical_ab.setup(parameters)
conditions.t_out = np.logspace(-12, 5, 35)
element_names = list(defects.element_names)
mu_M = conditions.ambient_right[element_names.index('M')]
print(f'mu_M at the right contact: {mu_M:.4f} eV (holds M_i at {parameters.right_donor_concentration_cm3:.2e} cm^-3)')

tic = time.time()
result = D3RP1D(conditions, defects, rxns)
print(f'run: {result.nsteps} steps, {time.time() - tic:.1f} s')

kT = conditions.kB * conditions.T_anneal
names = result.names
i_e = names.index('e^{-}')
i_h = names.index('h^{+}')
i_acceptor = names.index('X_{B}^{-1}')
i_donor = names.index('M_{i}^{+1}')
k_peak = int(np.argmax(np.abs(result.vR)))
print(f'\nopen-circuit voltage vR (left contact relative to right): peak {result.vR[k_peak]:+.3f} V at t = '
      f'{result.t[k_peak]:.1e} s, {result.vR[-1]:+.2e} V at t = {result.t[-1]:.0e} s')

# (a) steady state
P = result.prof[-1]
P_before = result.prof[-2]
print('\n(a) steady state')
significant = P.C > 1e4
change = np.max(np.abs(np.log(P.C[significant] / P_before.C[significant])))
report_check(f'max |d ln c| between t = {result.t[-2]:.1e} and {result.t[-1]:.1e} s (c > 1e4)', change, 1e-6)
report_check('|vR| at the end (V)', abs(result.vR[-1]), 1e-6)

# (b) independent Poisson-Boltzmann equilibrium on the final mesh
E_ref = result.E_ref
Ec = parameters.band_gap_eV
Ev = 0.0
Nc = parameters.Nc_cm3
Nv = parameters.Nv_cm3
cs_names = list(defects.cs_names)
Eform = np.asarray(defects.cs_Eform)
prefactor = np.asarray(defects.cs_tot_prefactor)
acceptor_states = [cs_names.index('X_{B}^{0}'), cs_names.index('X_{B}^{-1}')]
donor_states = [cs_names.index('M_{i}^{+1}'), cs_names.index('M_{i}^{0}')]
interstitial_sites = parameters.interstitial_site_density_cm3


def equilibrium_charge(psi):
    """Charge density (cm^-3, units of e) and its derivative w.r.t. psi (V)."""
    EF_local = E_ref + psi
    n = Nc * np.exp(-(Ec - EF_local) / kT)
    p = Nv * np.exp(-(EF_local - Ev) / kT)
    # X_B: fixed total, chargestates Boltzmann at the local Fermi level
    weights = np.array([prefactor[k] * np.exp(-(Eform[k] + defects.cs_q[k] * EF_local) / kT) for k in acceptor_states])
    acceptor_fraction = weights[1] / weights.sum(axis=0)
    acceptor = parameters.acceptor_total_cm3 * acceptor_fraction
    d_acceptor = acceptor * (1 - acceptor_fraction) / kT
    # M_i: open to the right contact (mu_M), lattice gas of the interstitial sites
    dilute = np.array([prefactor[k] * np.exp(-(Eform[k] - mu_M + defects.cs_q[k] * EF_local) / kT) for k in donor_states])
    Z = dilute.sum(axis=0)
    donor = dilute[0] * interstitial_sites / (interstitial_sites + Z)
    d_donor = -donor / kT * (1 - dilute[0] / (interstitial_sites + Z))
    rho = p - n - acceptor + donor
    d_rho = -p / kT - n / kT - d_acceptor + d_donor
    return rho, d_rho, n, p, acceptor, donor


x = P.x_um * 1e-4
J = x.size
h = np.diff(x)
volume = np.zeros(J)
volume[:-1] += h / 2
volume[1:] += h / 2
eps = conditions.eps_r * conditions.eps0
e = conditions.q
psi = np.linspace(Ev + parameters.left_EF_above_Ev_eV - E_ref, 0, J)
for iteration in range(100):
    rho, d_rho = equilibrium_charge(psi)[:2]
    F = np.zeros(J)
    F[:-1] -= eps * np.diff(psi) / h
    F[1:] += eps * np.diff(psi) / h
    F -= e * volume * rho
    diagonal = np.zeros(J)
    diagonal[:-1] += eps / h
    diagonal[1:] += eps / h
    diagonal -= e * volume * d_rho
    lower = -eps / h
    upper = -eps / h
    F[0] = 0
    F[-1] = 0
    diagonal[0] = 1
    diagonal[-1] = 1
    upper[0] = 0
    lower[-1] = 0
    step = -sparse_linalg.spsolve(sparse.diags([lower, diagonal, upper], [-1, 0, 1], format='csc'), F)
    psi = psi + np.clip(step, -0.1, 0.1)
    if np.max(np.abs(step)) < 1e-12:
        break
_, _, n_eq, p_eq, acceptor_eq, donor_eq = equilibrium_charge(psi)
print(f'\n(b) steady state = equilibrium (independent Poisson-Boltzmann solve, {iteration + 1} Newton iterations)')
report_check('max |psi - psi_PB| (V)', np.max(np.abs(P.psi - psi)), 1e-6)
for label, column, reference in (('holes', i_h, p_eq), ('X_B^-', i_acceptor, acceptor_eq), ('M_i^+', i_donor, donor_eq)):
    keep = reference > 1e4
    report_check(f'max relative error of {label} (c > 1e4 cm^-3)',
                 np.max(np.abs(P.C[keep, column] / reference[keep] - 1)), 1e-4)

# (c) conservation and the site limit
print('\n(c) conservation and site exclusion')
thickness = x[-1] - x[0]
acceptor_ratio = result.areal_fam[0, -1] / (parameters.acceptor_total_cm3 * thickness)
report_check('X_B areal total / (1e16 cm^-3 * L) - 1', abs(acceptor_ratio - 1), 1e-10)
donor_max = max(np.max(prof.Cfam[:, 1]) for prof in result.prof)
report_check('max M_i over all times / interstitial site density', donor_max / interstitial_sites, 1)
donor_loss = 1 - result.areal_fam[1, -1] / result.areal_fam[1, 0]
print(f'  M_i lost through the right contact: {donor_loss:.2%} of the initial content')
left_region = P.x_um < 1.0
depleted = P.x_um[left_region][np.argmax(P.C[left_region, i_donor] > 0.5 * parameters.donor_total_cm3)]
analytic = np.sqrt(2 * eps * (parameters.left_EF_above_Ev_eV - (E_ref - Ev) - kT) / (e * parameters.acceptor_total_cm3)) * 1e4
print(f'  donor-free layer: M_i^+ reaches half its bulk value at {depleted:.3f} um '
      f'(depletion approximation with only X_B^- charged: {analytic:.3f} um)')

if __name__ == '__main__' and '--plot' in sys.argv:
    import matplotlib.pyplot as plt
    times = [1e-11, 1e-9, 1e-7, 1e-5, 1e-2, 1e5]
    figure, axes = plt.subplots(2, 2, figsize=(11, 8))
    for t_show in times:
        k = int(np.argmin(np.abs(np.log(result.t[1:] / t_show)))) + 1
        prof = result.prof[k]
        label = f't = {result.t[k]:.0e} s'
        axes[0, 0].plot(prof.x_um, prof.EC, label=label)
        axes[0, 0].plot(prof.x_um, prof.EV, color=axes[0, 0].lines[-1].get_color())
        axes[0, 1].semilogy(prof.x_um, np.maximum(prof.C[:, i_donor], 1), label=label)
        axes[1, 0].semilogy(prof.x_um, np.maximum(prof.C[:, i_h], 1), label=label)
    axes[0, 0].axhline(E_ref, color='k', linestyle=':', label='E_ref (left contact)')
    axes[0, 0].set(xlim=(0, 2), xlabel='x (um)', ylabel='E (eV)', title='band edges')
    axes[0, 1].set(xlim=(0, 2), ylim=(1e10, 2e16), xlabel='x (um)', ylabel='M_i^+ (cm^-3)', title='mobile donor')
    axes[1, 0].set(xlim=(0, 2), xlabel='x (um)', ylabel='p (cm^-3)', title='holes')
    axes[1, 1].semilogx(result.t[1:], result.vR[1:])
    axes[1, 1].set(xlabel='t (s)', ylabel='vR (V)', title='open-circuit voltage (left vs right contact)')
    for axis in (axes[0, 0], axes[0, 1], axes[1, 0]):
        axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig('E22_D3RP_mobile_donor.png', dpi=130)
    plt.show()
