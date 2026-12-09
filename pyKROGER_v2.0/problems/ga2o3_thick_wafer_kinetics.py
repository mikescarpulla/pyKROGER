"""Thick-wafer kinetics in beta-Ga2O3 (a problem, not an example: the results are
reported, not checked against tolerances).

A 600 um beta-Ga2O3 wafer cut on (001) is annealed by KROGER.D3RP1D at 1273 K in
1 atm O2 for 1e7 s, the anneal of examples/E11 (which uses a 10 um wafer).  Two
initial states, each uniform through the wafer:
  1  3e18 cm^-3 Sn and 2e16 cm^-3 Ga vacancies
  2  the same plus ADDED_DIVACANCIES V_Ga-V_O divacancies (1e17 cm^-3), all of
     them V_Ga1,ib-V_O1, the only V_Ga-V_O complex of the database
The defects of each initial state are spread over their configurations, charge
states and complexes (free and Sn-paired V_Ga, ...) as in local equilibrium at
the anneal temperature: KROGER.EQ with the Ga, O and Sn defect totals fixed
(Sn_Ga is a Ga deficit of one and an Sn excess of one, a Ga vacancy a Ga
deficit of one, a divacancy a deficit of one Ga and one O).  The divacancies are
held at their total in that calculation (only their charge states follow local
equilibrium), so they start as divacancies and not as whatever local
equilibrium would make of the extra Ga and O vacancies.

For each scenario the script reports, at the wafer centre: how much it still
changes over the last output interval; the comparison with equilibrium with the
ambient (Sn fixed) and with local equilibrium at the local Ga, O and Sn content;
the largest defect families; how far the V_Ga have diffused in from the surfaces
and how deep the layer healed of O vacancies is.  Each result is saved (JSON)
and, with MAKE_PLOTS, plotted.
Needs the G thermochemistry functions of Ga2O3, Ga and O2; 13-19 min per
scenario.  (MATLAB: problems/Ga2O3_thick_wafer_kinetics.m)
"""

import time

import matplotlib.pyplot as plt
import numpy as np

import _setup  # noqa: F401
from pykroger import EQ, load_defects
from pykroger.d3rp import D3RP1D, ga2o3
from pykroger.d3rp.plots import plot_results
from pykroger.io import save_json
from pykroger.kinetics import kinetic_equilibrium, kinetic_network
from pykroger.struct import Struct

# ---- scenario settings -------------------------------------------------------------
THICKNESS_UM = 600
MESH_HMAX_UM = 1
OUTPUT_TIMES_S = np.logspace(-9, 7, 33)
SN_TOTAL = 3e18                   # cm^-3
GA_VACANCIES = 2e16               # cm^-3, all configurations, free and Sn-paired
ADDED_DIVACANCIES = 1e17          # cm^-3, scenario 2 only, all charge states
DIVACANCY_NAME = 'V_{Ga1,ib}-V_{O1}'
SCENARIOS = [('Sn + V_Ga', 0.0), ('Sn + V_Ga + V_Ga-V_O divacancies', ADDED_DIVACANCIES)]
MAKE_PLOTS = True
# ------------------------------------------------------------------------------------


def kroger_conditions(conditions, model, kroger_defects, T, mu_Ga, mu_O, fixed_elements, fixed_totals):
    """KROGER.EQ settings at T on the bands of the kinetic model: the totals of
    fixed_elements (0-based) fixed, the other host chemical potentials from the
    ambient (also the starting point when every host element is fixed)."""
    element_names = list(kroger_defects.element_names)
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
    kc.num_elements = kroger_defects.num_elements
    mu_T = -30 * np.ones(int(kroger_defects.num_elements))
    mu_T[element_names.index('Ga')] = mu_Ga
    mu_T[element_names.index('O')] = mu_O
    kc.muT_equilibrium = mu_T[None, :]
    kc.Nd = 0
    kc.Na = 0
    kc.fixed_defects = np.zeros(int(kroger_defects.num_defects))
    kc.num_fixed_defects = 0
    kc.T_dep_fixed_defect_flag = 'Off'
    kc.fixed_defects_concentrations = 0
    kc.fixed_conc_flag = np.zeros(int(kroger_defects.num_elements))
    kc.fixed_conc_flag[fixed_elements] = 1
    kc.fixed_conc_values = np.zeros(int(kroger_defects.num_elements))
    kc.fixed_conc_values[fixed_elements] = fixed_totals
    kc.num_fixed_elements = len(fixed_elements)
    kc.indices_of_fixed_elements = list(fixed_elements)
    kc.search_method_flag = 'Newton'
    kc.Ef_mu_guesses_supplied_flag = 'Off'
    kc.site_blocking_flag = 'Off'
    kc.host_element_names = ['Ga', 'O']
    kc.host_element_sites = [[0, 1], [2, 3, 4]]
    return kc


def family_totals(model, c):
    return np.array([np.sum(c[members]) for members in model.fam_members])


def front_depth(x_um, profile, level):
    """First depth from the surface where the profile crosses level (NaN if it does not)."""
    above = profile > level
    crossing = np.flatnonzero(above != above[0])
    return x_um[crossing[0]] if crossing.size else np.nan


results = []
for scenario_number, (scenario_name, divacancies) in enumerate(SCENARIOS, start=1):
    print(f'\n===== scenario {scenario_number}: {scenario_name} =====')
    conditions, defects, rxns = ga2o3.setup()
    conditions.solver.verbose = 0
    conditions.thickness_um = THICKNESS_UM
    conditions.mesh_hmax_um = MESH_HMAX_UM
    conditions.t_out = OUTPUT_TIMES_S
    conditions.fixed_element_concs = [SN_TOTAL]
    T = conditions.T_anneal
    model = kinetic_network(defects, conditions, T, rxns)
    kroger_defects = load_defects(conditions.defect_db_fname)
    num_cs = int(kroger_defects.num_cs)
    element_names = list(defects.element_names)
    iGa = element_names.index('Ga')
    iO = element_names.index('O')
    iSn = element_names.index('Sn')
    mu_Ga, mu_O, _ = ga2o3.chem_potentials(T, conditions.ambient_left, conditions)

    # initial state: local equilibrium at T of the scenario's defect totals, with
    # the added divacancies held at their total
    initial_totals = [-(SN_TOTAL + GA_VACANCIES + divacancies), -divacancies, SN_TOTAL]
    kc_initial = kroger_conditions(conditions, model, kroger_defects, T, mu_Ga, mu_O, [iGa, iO, iSn], initial_totals)
    if divacancies > 0:
        i_divacancy = list(kroger_defects.defect_names).index(DIVACANCY_NAME)
        kc_initial.fixed_defects[i_divacancy] = 1
        kc_initial.num_fixed_defects = 1
        kc_initial.fixed_defects_concentrations = np.zeros(int(kroger_defects.num_defects))
        kc_initial.fixed_defects_concentrations[i_divacancy] = divacancies
    eq_initial = EQ(kc_initial, kroger_defects)
    c_initial = np.zeros(model.Ns)
    c_initial[model.cs_map[:num_cs]] = eq_initial.cs[0]
    conditions.init_mode = 'user'
    conditions.init_user_cbulk = c_initial
    fam_initial = family_totals(model, c_initial)
    print(f'initial state (local equilibrium at {T:.0f} K, Ga, O, Sn defect totals {initial_totals[0]:.3e}, '
          f'{initial_totals[1]:.3e}, {initial_totals[2]:.3e} cm^-3): Ec - EF = {model.bands.Ec - eq_initial.EFn[0]:.4f} eV')
    for k in np.argsort(-fam_initial, kind='stable')[:6]:
        print(f'  {model.fam_names[k]:<26s} {fam_initial[k]:.4e}')

    tic = time.time()
    sol = D3RP1D(conditions, defects, rxns)
    print(f'anneal: {sol.nsteps} steps, {time.time() - tic:.0f} s')

    # the centre of the (symmetric) wafer at the last two output times
    P = sol.prof[-1]
    P_before = sol.prof[-2]
    c_mid = P.C[-1].copy()
    c_mid_before = P_before.C[-1].copy()
    big = c_mid > 1e8
    print(f'\nstill changing: largest |d ln c| at the centre between t = {sol.t[-2]:.1e} and {sol.t[-1]:.1e} s '
          f'(c > 1e8 cm^-3): {np.max(np.abs(np.log(c_mid[big] / c_mid_before[big]))):.3e}')

    # equilibrium with the ambient (mu_Ga, mu_O of the surfaces) at the centre Sn content
    Sn_mid = model.dm[:, iSn] @ c_mid
    mu = np.full(int(defects.num_elements), -np.inf)
    mu[iGa] = mu_Ga
    mu[iO] = mu_O
    mu[iSn] = np.nan
    eq_ambient = kinetic_equilibrium(model, conditions, T, mu, [iSn], [Sn_mid])
    # local equilibrium at the centre Ga, O and Sn content
    totals_mid = model.dm.T @ c_mid
    kc_local = kroger_conditions(conditions, model, kroger_defects, T, mu_Ga, mu_O, [iGa, iO, iSn], totals_mid[[iGa, iO, iSn]])
    eq_local = EQ(kc_local, kroger_defects)
    c_local = np.zeros(model.Ns)
    c_local[model.cs_map[:num_cs]] = eq_local.cs[0]
    dEF_mid = P.EC[-1] - P.EFn[-1]
    print(f'Ec - EF at the centre: KROGER.D3RP1D {dEF_mid:.4f} eV, ambient equilibrium {model.bands.Ec - eq_ambient.EF:.4f} eV, '
          f'local equilibrium {model.bands.Ec - eq_local.EFn[0]:.4f} eV (initially {model.bands.Ec - eq_initial.EFn[0]:.4f} eV)')
    print(f'centre Ga, O, Sn defect totals {totals_mid[iGa]:.3e}, {totals_mid[iO]:.3e}, {totals_mid[iSn]:.3e} cm^-3; '
          f'mu_Ga, mu_O local {eq_local.mu[0][iGa]:.4f}, {eq_local.mu[0][iO]:.4f} eV, ambient {mu_Ga:.4f}, {mu_O:.4f} eV')
    near_local = big & (c_local > 0)
    print(f'max |ln(c/c_local)| over the species above 1e8 cm^-3: {np.max(np.abs(np.log(c_mid[near_local] / c_local[near_local]))):.3e}')

    # the families at the centre
    fam_mid = family_totals(model, c_mid)
    fam_ambient = family_totals(model, eq_ambient.c)
    fam_local = family_totals(model, c_local)
    is_O_vacancy_family = np.array(['V_{O' in name for name in model.fam_names])
    is_Ga_vacancy_family = np.array(['V_{Ga' in name for name in model.fam_names])
    print('\nlargest families and the O-vacancy families at the centre (cm^-3)')
    print(f'  {"family":<26s} {"initial":>11s} {"D3RP1D":>11s} {"ambient eq":>11s} {"local eq":>11s}')
    order = np.argsort(-fam_mid, kind='stable')
    show = list(dict.fromkeys(list(order[:6]) + list(np.flatnonzero(is_O_vacancy_family & (fam_mid > 1e8)))))
    for k in show:
        print(f'  {model.fam_names[k]:<26s} {fam_initial[k]:11.4e} {fam_mid[k]:11.4e} {fam_ambient[k]:11.4e} {fam_local[k]:11.4e}')

    # depth profiles: Ga vacancies diffusing in, O vacancies drained from the surfaces
    x_um = P.x_um
    fam_profile = np.column_stack([P.C[:, members].sum(axis=1) for members in model.fam_members])
    Ga_vacancies_profile = fam_profile[:, is_Ga_vacancy_family].sum(axis=1)
    O_vacancies_profile = fam_profile[:, is_O_vacancy_family].sum(axis=1)
    i_divacancy_family = list(model.fam_names).index(DIVACANCY_NAME)
    divacancies_profile = fam_profile[:, i_divacancy_family]
    x_centre = x_um[-1]
    print(f'\nGa vacancies (all forms): surface {Ga_vacancies_profile[0]:.3e}, centre {Ga_vacancies_profile[-1]:.3e} cm^-3 '
          f'(initially {fam_initial[is_Ga_vacancy_family].sum():.3e}, ambient equilibrium {fam_ambient[is_Ga_vacancy_family].sum():.3e})')
    # in-diffusion front: where the total falls below the logarithmic midpoint of
    # the initial and the ambient-equilibrium bulk values
    Ga_vacancies_level = np.sqrt(fam_initial[is_Ga_vacancy_family].sum() * fam_ambient[is_Ga_vacancy_family].sum())
    x_VGa = front_depth(x_um, Ga_vacancies_profile, Ga_vacancies_level)
    if np.isfinite(x_VGa):
        print(f'  in-diffusion front ({Ga_vacancies_level:.2e} cm^-3, midway on a log scale) at {x_VGa:.2f} um '
              f'(half thickness {x_centre:.1f} um) at {sol.t[-1]:.1e} s')
    else:
        print(f'  above {Ga_vacancies_level:.2e} cm^-3 (midway on a log scale) through the whole wafer at {sol.t[-1]:.1e} s')
    print(f'O vacancies (all forms): surface {O_vacancies_profile[0]:.3e}, centre {O_vacancies_profile[-1]:.3e} cm^-3 '
          f'(initially {fam_initial[is_O_vacancy_family].sum():.3e}, ambient equilibrium {fam_ambient[is_O_vacancy_family].sum():.3e})')
    x_VO = front_depth(x_um, O_vacancies_profile, 0.5 * O_vacancies_profile[-1])
    if O_vacancies_profile[-1] > 2 * O_vacancies_profile[0] and np.isfinite(x_VO):
        print(f'  healed layer (below half the centre value) {x_VO:.3f} um deep at {sol.t[-1]:.1e} s; a parabolic front '
              f'reaches the centre after about {sol.t[-1] * (x_centre / x_VO) ** 2:.1e} s')
    else:
        print('  no healed layer: the centre value is not above the surface value')
    print(f'{DIVACANCY_NAME} divacancies: surface {divacancies_profile[0]:.3e}, centre {divacancies_profile[-1]:.3e} cm^-3 '
          f'(initially {fam_initial[i_divacancy_family]:.3e}, ambient equilibrium {fam_ambient[i_divacancy_family]:.3e}, '
          f'local equilibrium at the centre {fam_local[i_divacancy_family]:.3e})')

    save_name = f'Ga2O3_thick_wafer_kinetics_scenario{scenario_number}.json'
    save_json(save_name, Struct(D3RP_sol=sol, conditions=conditions, defects=defects, rxns=rxns))
    print(f'Saved results to {save_name}')
    results.append(sol)
    if MAKE_PLOTS:
        plot_results(sol, defects, conditions)

if MAKE_PLOTS:
    plt.show()
