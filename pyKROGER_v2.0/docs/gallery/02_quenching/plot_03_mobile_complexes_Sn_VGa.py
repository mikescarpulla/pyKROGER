"""
A mobile complex: how Sn diffuses in Ga2O3 as V_Ga-Sn_Ga pairs
===============================================================

Sn on a Ga site does not move by itself.  It moves when a gallium vacancy
binds to it: the V_Ga-Sn_Ga pair diffuses as a unit, then breaks up and
leaves the Sn on a new site.  Frodason *et al.* fitted secondary-ion mass
spectrometry profiles of Sn in (001) Ga2O3, annealed at 1050-1250 C in O2,
with this mechanism and found the pair diffusivity
:math:`D_{pair} = 0.2 \\exp(-3.0\\ \\text{eV}/k_BT)` cm^2/s [1]_; Rock *et al.*
measured vacancy diffusion in Sn-doped (010) wafers that agrees with it
[2]_.  The Ga2O3 kinetic database of KROGER uses exactly this: isolated
Sn_Ga is immobile and the pairs carry the Sn.

KROGER treats the pair as a defect of its own, with its own formation
energy, charge states and diffusivity, formed and broken by reactions in
the ``rxns`` database:

.. math::

    V_{Ga}^{q-1} + Sn_{Ga}^{+} \\rightleftharpoons (V_{Ga}\\text{-}Sn_{Ga})^{q} ,

with a diffusion-limited forward rate :math:`4\\pi r_c (D_V + D_{Sn})`
(capture radius :math:`r_c` = 5 A, times the Debye-Smoluchowski factor for
charged pairs) and the reverse rate from detailed balance.

When the pairs form and break up much faster than they move, the Sn moves
with an effective diffusivity, the pair diffusivity weighted by the share
of the Sn held in pairs:

.. math::

    D_{Sn}^{eff} = \\frac{\\sum_k D_k\\, [Sn]_k}{[Sn]_{total}} .

.. [1] Y. K. Frodason, P. P. Krzyzaniak, L. Vines, J. B. Varley,
   C. G. Van de Walle and K. M. H. Johansen, APL Mater. 11, 041121 (2023),
   https://doi.org/10.1063/5.0142671
.. [2] N. Rock et al., APL Mater. 12, 081101 (2024),
   https://doi.org/10.1063/5.0206398
"""

import matplotlib.pyplot as plt
import numpy as np

from pykroger.d3rp import ga2o3
from pykroger.kinetics import DK, ambient_mu_table, kinetic_network

conditions, defects, rxns = ga2o3.setup()
conditions.T_dep_matrix_mu_flag = 'Off'     # O-rich limit, no thermochemistry tables
conditions.mu_O_fixed = 0.0
conditions.fixed_element_names = ['Sn']
conditions.fixed_element_concs = [1.4e18]   # the Sn level of the SIMS samples in [1]
iSn = list(defects.element_names).index('Sn')

# %%
# The share of Sn in pairs, and the effective Sn diffusivity
# ----------------------------------------------------------
#
# ``DK`` with ``DK_init = 'equilibrium'`` starts from equilibrium with the
# ambient; its first output is that state, species by species, in the order
# of ``sol.names``.  ``kinetic_network`` gives every species' diffusivity
# ``D`` (along the depth direction) and atom content ``dm``.

T_C = np.arange(1000, 1301, 25.0)
share = []
D_eff = []
for T in T_C + 273.15:
    c = conditions.copy()
    c.DK_time = [0, 1e-9]
    c.T_anneal = T
    c.DK_mu_T = [T]
    c.DK_mu = ambient_mu_table([T], 1, c, defects)
    c.DK_t_out = [0, 1e-9]
    sol = DK(c, defects, rxns)
    model = kinetic_network(defects, c, T, rxns)
    tin = np.asarray(model.dm)[:, iSn] * sol.c[:, 0]          # Sn atoms held by each species
    share.append(1 - tin[list(sol.names).index('Sn_{Ga}^{+1}')] / tin.sum() - tin[list(sol.names).index('Sn_{Ga}^{0}')] / tin.sum())
    D_eff.append(np.sum(np.asarray(model.D) * tin) / tin.sum())
share = np.array(share)
D_eff = np.array(D_eff)
D_pair = 0.2 * np.exp(-3.0 / (8.617333e-5 * (T_C + 273.15)))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
ax1.plot(T_C, 100 * share, 'o-')
ax1.set_xlabel('T (C)')
ax1.set_ylabel('Sn held in V$_{Ga}$-Sn$_{Ga}$ pairs (%)')
ax1.set_title('1.4e18 Sn/cm$^3$, O-rich')
ax2.semilogy(T_C, D_pair, 'k--', label='$D_{pair}$, Frodason et al. [1]')
ax2.semilogy(T_C, D_eff, 'o-', label='$D_{Sn}^{eff}$ from KROGER')
ax2.axvspan(1050, 1250, color='gray', alpha=0.15, label='anneals of [1]')
ax2.set_xlabel('T (C)')
ax2.set_ylabel('diffusivity (cm$^2$/s)')
ax2.legend(fontsize=8)
fig.tight_layout()

# %%
# How fast the pairs form
# -----------------------
#
# Break every pair apart, keeping the charge (pair :math:`q` becomes
# :math:`V_{Ga}^{q-1} + Sn_{Ga}^{+}`), and let a closed crystal at 1250 C
# recover.  With no ``DK_mu`` the crystal is closed: no element can enter
# or leave, so only the reactions act.

T = 1250 + 273.15
c = conditions.copy()
c.DK_time = [0, 1e-9]
c.T_anneal = T
c.DK_mu_T = [T]
c.DK_mu = ambient_mu_table([T], 1, c, defects)
c.DK_t_out = [0, 1e-9]
start = DK(c, defects, rxns)
names = list(start.names)
broken = start.c[:, 0].copy()
for j, name in enumerate(names):
    if name.startswith('V_{Ga') and '-Sn_{Ga}' in name:
        q = int(name[name.rindex('^{') + 2:-1])
        vacancy = name[:name.index('-Sn')] + '^{' + (f'{q - 1:+d}' if q - 1 else '0') + '}'
        moved = broken[j] * (1 - 1e-9)       # leave a trace: DK works in log concentrations
        broken[names.index(vacancy)] += moved
        broken[names.index('Sn_{Ga}^{+1}')] += moved
        broken[j] -= moved

closed = conditions.copy()
closed.DK_time = [0, 10]
closed.T_anneal = T
closed.DK_init = 'user'
closed.DK_init_c = broken
closed.DK_t_out = np.concatenate([[0], np.logspace(-8, 1, 46)])
rec = DK(closed, defects, rxns)
pair_rows = [j for j, n in enumerate(rec.names) if n.startswith('V_{Ga') and '-Sn_{Ga}' in n]
paired = rec.c[pair_rows].sum(axis=0)

fig, ax = plt.subplots(figsize=(6.5, 4))
ax.semilogx(rec.t[1:], paired[1:], label='V$_{Ga}$-Sn$_{Ga}$ pairs')
ax.axhline(start.c[pair_rows, 0].sum(), color='gray', ls='--', lw=0.8, label='equilibrium')
ax.set_xlabel('time at 1250 C (s)')
ax.set_ylabel('pairs (cm$^{-3}$)')
ax.legend(fontsize=8)
fig.tight_layout()

# %%
# Reading the result
# ------------------
#
# * Between 18 % (1000 C) and 6 % (1300 C) of the Sn sits in pairs at any
#   moment, so the Sn moves 6 to 18 times more slowly than the pairs do.
#   Because that share falls as the temperature rises, the effective
#   activation energy of Sn diffusion is lower than the pair's 3.0 eV.
# * The pairs form within about a microsecond at 1250 C, far faster than the
#   hours of the SIMS anneals, which is what lets the Sn diffusion be
#   described by one effective diffusivity.  A full depth profile needs the
#   1D solver (D3RP1D), with the same database; see the D3RP examples.
# * The O-rich limit used here overstates the gallium vacancies of a real
#   anneal in 1 atm O2, where the oxygen chemical potential is lower; with
#   the G functions installed, ``T_dep_matrix_mu_flag = 'On'`` uses it.
