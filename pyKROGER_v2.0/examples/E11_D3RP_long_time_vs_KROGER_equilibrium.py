"""E11: a 10 um beta-Ga2O3 wafer (Sn 1e18 cm^-3) cut on (001), annealed by
KROGER.D3RP1D at 1273 K in 1 atm O2 for 1e8 s after a full quench from
equilibrium at 2073 K in 0.02 atm O2.  V_Ga diffuse in from the surfaces to
the 1273 K equilibrium (3.3e17 cm^-3 in all forms), which compensates the Sn.
The wafer centre is then compared with KROGER equilibrium solves on the same
defect database and carriers:
  (a) the centre has stopped changing, apart from V_O2 and V_O3, which drain
      slowly to their surface value (neutral V_O migrate over 2.6 eV, Kyrtsos
      et al.; 1e8 s rather than 1e7 s lets them drain enough for (c));
  (b) full equilibrium with the ambient (mu_Ga, mu_O of the surfaces, the
      local Sn total fixed), from kinetic_equilibrium and from KROGER.EQ:
      the families without V_O agree to a few 1e-3.  O vacancies quenched in
      from 2073 K remain bound in the immobile V_Ga1,ib-V_O1 complex; O
      interstitials from the surfaces fill them, so a healed layer grows from
      each surface (its depth and the time it needs to reach the centre are
      printed);
  (c) local equilibrium at the local composition: KROGER.EQ with the Ga, O
      and Sn totals of the centre fixed.  Every species matches except V_O2
      and V_O3 (held by diffusion, see (a)) and O_i.
Needs the G thermochemistry functions of Ga2O3, Ga and O2; a few minutes.
(MATLAB: examples/E11_D3RP_long_time_vs_KROGER_equilibrium.m)
"""

import time

import numpy as np

import _setup  # noqa: F401
from pykroger import EQ, load_defects
from pykroger.carriers import carrier_degeneracy
from pykroger.d3rp import D3RP1D, ga2o3
from pykroger.kinetics import kinetic_equilibrium, kinetic_network, kinetic_reaction_rates
from pykroger.loops import report_check

conditions, defects, rxns = ga2o3.setup()
conditions.solver.verbose = 0
conditions.thickness_um = 10
conditions.mesh_hmax_um = 0.5
conditions.t_out = np.logspace(-9, 8, 35)
T = conditions.T_anneal

tic = time.time()
sol = D3RP1D(conditions, defects, rxns)
print(f'anneal: {sol.nsteps} steps, {time.time() - tic:.0f} s')

# the centre of the (symmetric) wafer at the last two output times
P = sol.prof[-1]
P0 = sol.prof[-2]
c_mid = P.C[-1].copy()
c_mid0 = P0.C[-1].copy()
model = kinetic_network(defects, conditions, T, rxns)
big = c_mid > 1e8
# V_O2 and V_O3: their only local reaction partners are the scarce O
# interstitials, so they follow the surfaces by (slow) diffusion
drained_family = np.array([name in ('V_{O2}', 'V_{O3}') for name in model.fam_names])
drained = np.zeros(model.Ns, dtype=bool)
for f in np.flatnonzero(drained_family):
    drained[model.fam_members[f]] = True
steady = big & ~drained
print(f'\nsteady state: largest change of ln c between t = {sol.t[-2]:.1e} and {sol.t[-1]:.1e} s')
report_check('max |d ln c| at the wafer centre, all but V_O2, V_O3 (c > 1e8 cm^-3)', np.max(np.abs(np.log(c_mid[steady] / c_mid0[steady]))), 1e-3)
if np.any(big & drained):
    print(f'    V_O2, V_O3 (still draining): max |d ln c| {np.max(np.abs(np.log(c_mid[big & drained] / c_mid0[big & drained]))):.3e}')

# (a) kinetic_equilibrium with the ambient mu and the local Sn content
element_names = list(defects.element_names)
iGa = element_names.index('Ga')
iO = element_names.index('O')
iSn = element_names.index('Sn')
mu_Ga, mu_O, _ = ga2o3.chem_potentials(T, conditions.ambient_left, conditions)
mu = np.full(int(defects.num_elements), -np.inf)
mu[iGa] = mu_Ga
mu[iO] = mu_O
mu[iSn] = np.nan
Sn_mid = model.dm[:, iSn] @ c_mid
eqk = kinetic_equilibrium(model, conditions, T, mu, [iSn], [Sn_mid])
dEF_mid = P.EC[-1] - P.EFn[-1]
print(f'\n(a) kinetic_equilibrium at the centre (Sn = {Sn_mid:.4e} cm^-3)')
print(f'    Ec - EF: KROGER.D3RP1D {dEF_mid:.6f} eV, equilibrium {model.bands.Ec - eqk.EF:.6f} eV')
# the O vacancies still present shift the charge balance, so the centre is only
# close to the ambient equilibrium: loose tolerances here; the tight comparison is (c)
report_check('|Ec - EF| difference (eV)', abs(dEF_mid - (model.bands.Ec - eqk.EF)), 2e-3)
slow_family = np.array(['V_{O' in name for name in model.fam_names])
slow = np.zeros(model.Ns, dtype=bool)
for f in np.flatnonzero(slow_family):
    slow[model.fam_members[f]] = True
fast_big = big & ~slow
report_check('max |ln(c_D3RP/c_eq)|, families without V_O (c > 1e8)', np.max(np.abs(np.log(c_mid[fast_big] / eqk.c[fast_big]))), 5e-2)

# (b) the KROGER engine on the same database and carriers
kdb = load_defects(conditions.defect_db_fname)
num_cs = int(kdb.num_cs)
kc = conditions.copy()
kc.T_equilibrium = [T]
kc.num_T_equilibrium = 1
kc.kBT_equilibrium = [conditions.kB * T]
kc.T_dep_bands_flag = 'On'
kc.EgT_equilibrium = [model.bands.Eg]
kc.EcT_equilibrium = [model.bands.Ec]
kc.EvT_equilibrium = [model.bands.Ev]
kc.NcT_equilibrium = [model.bands.Nc]
kc.NvT_equilibrium = [model.bands.Nv]
kc.num_elements = kdb.num_elements
muT = -30 * np.ones(int(kdb.num_elements))
muT[iGa] = mu_Ga
muT[iO] = mu_O
kc.muT_equilibrium = muT[None, :]
kc.Nd = 0
kc.Na = 0
kc.fixed_defects = np.zeros(int(kdb.num_defects))
kc.num_fixed_defects = 0
kc.T_dep_fixed_defect_flag = 'Off'
kc.fixed_defects_concentrations = 0
kc.fixed_conc_flag = np.zeros(int(kdb.num_elements))
kc.fixed_conc_flag[iSn] = 1
kc.fixed_conc_values = np.zeros(int(kdb.num_elements))
kc.fixed_conc_values[iSn] = Sn_mid
kc.num_fixed_elements = 1
kc.indices_of_fixed_elements = [iSn]
kc.search_method_flag = 'Newton'
kc.Ef_mu_guesses_supplied_flag = 'Off'
kc.site_blocking_flag = 'Off'
kc.host_element_names = ['Ga', 'O']
kc.host_element_sites = [[0, 1], [2, 3, 4]]
eqK = EQ(kc, kdb)
c_mid_cs = c_mid[model.cs_map[:num_cs]]
big_K = c_mid_cs > 1e8
print(f'\n(b) KROGER.EQ (Newton, Sn fixed): {int(eqK.newton_iterations[0])} iterations')
print(f'    Ec - EF: KROGER.D3RP1D {dEF_mid:.6f} eV, KROGER.EQ {model.bands.Ec - eqK.EFn[0]:.6f} eV')
report_check('|Ec - EF| difference KROGER.D3RP1D vs KROGER.EQ (eV)', abs(dEF_mid - (model.bands.Ec - eqK.EFn[0])), 2e-3)
fast_K = big_K & ~slow[model.cs_map[:num_cs]]
report_check('max |ln(c_D3RP/c_KROGER)|, families without V_O (c > 1e8)', np.max(np.abs(np.log(c_mid_cs[fast_K] / eqK.cs[0][fast_K]))), 5e-2)
report_check('KROGER vs kinetic_equilibrium: max |ln ratio|',
             np.max(np.abs(np.log(eqk.c[model.cs_map[:num_cs]][big_K] / eqK.cs[0][big_K]))), 1e-8)

# (c) local equilibrium at the local Ga, O and Sn content
totals_mid = model.dm.T @ c_mid
kl = kc.copy()
kl.fixed_conc_flag[[iGa, iO, iSn]] = 1
kl.fixed_conc_values = np.zeros(int(kdb.num_elements))
kl.fixed_conc_values[[iGa, iO, iSn]] = totals_mid[[iGa, iO, iSn]]
kl.num_fixed_elements = 3
kl.indices_of_fixed_elements = [iGa, iO, iSn]
eqL = EQ(kl, kdb)
print(f'\n(c) KROGER with the centre Ga, O, Sn defect totals fixed ({totals_mid[iGa]:.3e}, {totals_mid[iO]:.3e}, '
      f'{totals_mid[iSn]:.3e} cm^-3): {int(eqL.newton_iterations[0])} Newton iterations')
print(f'    mu_Ga, mu_O: local {eqL.mu[0][iGa]:.4f}, {eqL.mu[0][iO]:.4f} eV; ambient {mu_Ga:.4f}, {mu_O:.4f} eV')
report_check('|Ec - EF| difference KROGER.D3RP1D vs local equilibrium (eV)', abs(dEF_mid - (model.bands.Ec - eqL.EFn[0])), 1e-4)
# families held by diffusion: V_O2 and V_O3 (see the steady state above), and
# the scarce O interstitials (left out as well)
oi_family = np.array(['O_{i}' in name for name in model.fam_names])
held_family = oi_family | drained_family
held = np.zeros(model.Ns, dtype=bool)
for f in np.flatnonzero(held_family):
    held[model.fam_members[f]] = True
not_held = big_K & ~held[model.cs_map[:num_cs]]
report_check('max |ln(c_D3RP/c_local)|, all but O_i, V_O2, V_O3 (c > 1e8)', np.max(np.abs(np.log(c_mid_cs[not_held] / eqL.cs[0][not_held]))), 1e-2)
is_held = big_K & held[model.cs_map[:num_cs]]
print(f'    O_i, V_O2, V_O3 chargestates: KROGER.D3RP1D / local equilibrium = '
      f'{np.array2string(c_mid_cs[is_held] / eqL.cs[0][is_held], precision=3)} '
      f'(/ ambient equilibrium: {np.array2string(c_mid_cs[is_held] / eqK.cs[0][is_held], precision=4)})')

# the families at the centre
print('\nlargest families and the O-vacancy families at the centre (cm^-3)')
print(f'  {"family":<26s} {"D3RP1D":>11s} {"ambient eq":>11s} {"local eq":>11s}')
fam = np.zeros((len(model.fam_names), 3))
for f, members in enumerate(model.fam_members):
    fam[f, 0] = np.sum(c_mid[members])
    codes = model.code[members]
    codes = codes[codes >= 0]
    fam[f, 1] = np.sum(eqK.cs[0][codes])
    fam[f, 2] = np.sum(eqL.cs[0][codes])
order = np.argsort(-fam[:, 0], kind='stable')
show = list(dict.fromkeys(list(order[:6]) + list(np.flatnonzero((slow_family | oi_family) & (fam[:, 0] > 1e8)))))
for k in show:
    print(f'  {model.fam_names[k]:<26s} {fam[k, 0]:11.4e} {fam[k, 1]:11.4e} {fam[k, 2]:11.4e}')

# remaining relaxation: O Frenkel recombination, free and inside complexes
with np.errstate(divide="ignore"):
    lnm = np.log(c_mid)
delta = carrier_degeneracy(lnm[model.icar][:, None] - model.lnN[model.icar][:, None], model.car_is_band, model.car_degen, conditions)[0]
rate = kinetic_reaction_rates(model.rx, c_mid, lnm, delta)[2][:, 0]
is_frenkel = np.array([(category in ('frenkel', 'complex_frenkel')) and ('O_{i}' in label)
                       for category, label in zip(model.rx.category, model.rx.label)])
net_frenkel = np.sum(rate[is_frenkel])
VO_excess = np.sum(fam[slow_family, 0] - fam[slow_family, 1])
print(f'\nnet O Frenkel recombination (free and in complexes) at the centre {net_frenkel:.2e} cm^-3/s; '
      f'O vacancies in excess {VO_excess:.2e} cm^-3')

# the O vacancies are drained from the surfaces: a front limited by the O_i supply moves in
complex_members = model.fam_members[model.fam_names.index('V_{Ga1,ib}-V_{O1}')]
complex_profile = P.C[:, complex_members].sum(axis=1)
x_um = P.x_um
i_half = int(np.flatnonzero(complex_profile > 0.5 * complex_profile[-1])[0])
x_front = x_um[i_half]
x_centre = x_um[-1]
print(f'V_Ga1,ib-V_O1 healed (below half its centre value) to {x_front:.3f} um from the surface at {sol.t[-1]:.1e} s;')
print(f'a parabolic front reaches the centre ({x_centre:.2f} um) after about {sol.t[-1] * (x_centre / x_front) ** 2:.1e} s')
