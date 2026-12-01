"""GaN set-up (MATLAB: GaN/KROGER_Set_GaN_Material_Conditions.m and
Ga_N2_GaN_chem_potentials_from_conditions.m).

Site convention (0-based indices into conditions.num_sites): Ga, N,
tetrahedral interstitial, octahedral interstitial.  The MATLAB GaN script
still writes the old field name cs_prefactor; here (and in the loader) the
current name cs_tot_prefactor is used.
"""

import numpy as np

from ..io import load_defects
from ..thermo import G
from .common import band_parameters, new_conditions, nothing_fixed, set_prefactors

DEFAULT_DATABASE = 'Milo_GaN_defects.json'


def set_material_conditions(conditions, defects):
    """Bands (Varshni, Eg0 = 3.47 eV), DOS, sites (4.38e22 cm^-3) and T0 = 200 K of GaN."""
    conditions.vibent_T0 = 200
    conditions.EgRef = 3.4
    conditions.EvRef = 0
    conditions.EcRef = conditions.EgRef
    band_parameters(conditions, Eg0=3.47, varshini_a=9.39e-4, varshini_b=772, EcT_fraction=0.80,
                    NcRef=1e18, NvRef=1e19)
    conditions.num_sites = np.full(4, 4.38e22)
    set_prefactors(conditions, defects)
    return conditions, defects


def chem_potentials_from_conditions(conditions):
    """mu_Ga and mu_N of GaN at every T of conditions.T_equilibrium.

    'Off': 'N-rich' (mu_N = 0, mu_Ga = mu_GaN) or 'Ga-rich'.  'On' (G
    functions): 'GaN_touching_Ga(l,s)', 'pN2-variable' (conditions.pN2),
    'N2-1atm', 'air-1atm', 'N2 determined from NH3/H2 Equilibrium'
    (conditions.pNH3, pH2).  Returns (mu_Ga, mu_N); conditions gets the
    partial pressures of the case (pN2, pH2, pNH3, pGa_vap).
    """
    kB_eV = 8.617333262e-5
    T = np.atleast_1d(np.asarray(conditions.T_equilibrium, dtype=float))
    flag = conditions.mu_conditions_flag
    if conditions.T_dep_matrix_mu_flag == 'Off':
        if flag == 'N-rich':
            mu_N = 0.0
            mu_Ga = conditions.mu_GaN
        elif flag == 'Ga-rich':
            mu_Ga = 0.0
            mu_N = conditions.mu_GaN
        else:
            raise ValueError('using T-independent mu values, conditions.mu_conditions_flag should be Ga-rich or N-rich')
        conditions.pH2 = 0
        conditions.pNH3 = 0
        conditions.pGa_vap = 0
        return np.full(T.size, mu_Ga), np.full(T.size, mu_N)
    P_tot = conditions.get('P_tot', 1)
    P_units = conditions.get('P_units', 'atm')
    if flag == 'GaN_touching_Ga(l,s)':
        mu_Ga = G('Ga_ls', T, P_tot, 1, P_units)
        mu_N = G('GaN_ls', T, P_tot, 1, P_units) - mu_Ga
        conditions.update(pN2=0, pH2=0, pNH3=0, pGa_vap=0)
    elif flag == 'Ga_equilibrium_vapor_pressure_over_Ga_at_T':
        raise NotImplementedError('mu_conditions_flag Ga_equilibrium_vapor_pressure_over_Ga_at_T needs '
                                  'Ga_equilib_vap_pres, which the MATLAB code does not define; not ported')
    elif flag == 'pN2-variable':
        if conditions.get('pN2') is None:
            raise ValueError('if using conditions.mu_conditions_flag = pN2-variable, user must specify a pN2')
        mu_N = G('N2_gv', T, P_tot, conditions.pN2 / P_tot, P_units) / 2
        mu_Ga = G('GaN_ls', T, P_tot, 1, P_units) - mu_N
        conditions.update(pH2=0, pNH3=0, pGa_vap=0)
    elif flag == 'N2-1atm':
        conditions.pN2 = 1
        conditions.P_tot = P_tot = 1
        conditions.X_N2 = conditions.pN2 / P_tot
        mu_N = G('N2_gv', T, P_tot, conditions.X_N2, P_units) / 2
        mu_Ga = G('GaN_ls', T, P_tot, 1, P_units) - mu_N
        conditions.update(pH2=0, pNH3=0, pGa_vap=0)
    elif flag == 'air-1atm':
        conditions.pN2 = 0.8
        conditions.P_tot = P_tot = 1
        mu_N = G('N2_gv', T, P_tot, conditions.pN2 / P_tot, P_units) / 2
        mu_Ga = G('GaN_ls', T, P_tot, 1, P_units) - mu_N
        conditions.update(pH2=0, pNH3=0, pGa_vap=0)
    elif flag == 'N2 determined from NH3/H2 Equilibrium':
        X_H2 = conditions.pH2 / P_tot
        X_NH3 = conditions.pNH3 / P_tot
        kBT = kB_eV * T
        mu_N = 0.5 * (2 * G('NH3_gv', T, P_tot, X_NH3, P_units) - 3 * G('H2_gv', T, P_tot, X_H2, P_units))
        conditions.pN2 = P_tot * np.exp(-2 * mu_N / kBT)
        mu_Ga = G('GaN_ls', T, P_tot, 1, P_units) - mu_N
        conditions.pGa_vap = P_tot * np.exp(-mu_Ga / kBT)
    else:
        raise ValueError('using T dependent chemical potentials, conditions.mu_conditions_flag must be one of the coded scenarios')
    pressures = [conditions.get(k, 0) for k in ('pGa_vap', 'pN2', 'pH2', 'pNH3')]
    if all(np.ndim(p) == 0 for p in pressures) and np.ndim(P_tot) == 0:
        if P_tot < sum(pressures):
            raise ValueError('the total pressure must be >= sum of reactive (non inert) species pressures')
    elif flag != 'N2 determined from NH3/H2 Equilibrium':
        raise ValueError('all pressures must scalar values - loop over pressure in the calling script if multiple P values are desired')
    return np.asarray(mu_Ga, dtype=float).ravel(), np.asarray(mu_N, dtype=float).ravel()


def default_conditions(T_list=None, database_file=None, mu_GaN=-1.8, mu_conditions_flag='Ga-rich'):
    """A complete KROGER problem for GaN (Milo's database), T-independent mu.

    The settings of the MATLAB scripts KROGER_Set_GaN_Thermo_Conditions.m
    and KROGER_Load_GaN_Database_and_Calc_Settings.m: Ga-rich (mu_Ga = 0,
    mu_N = mu_GaN = -1.8 eV), T = 1500, 1400, ..., 300 K, impurities absent
    (mu = -30 eV), nothing fixed, full quench to 300 K.  (The MATLAB GaN
    folder has only these interactive scripts, no default-conditions
    function.)
    """
    if T_list is None:
        T_list = np.arange(1500, 299, -100)
    defects = load_defects(database_file or DEFAULT_DATABASE)
    conditions = new_conditions(T_list, defects)
    conditions.sth_flag = 0
    conditions.host_element_names = ['Ga', 'N']
    conditions.host_element_sites = [[0], [1]]
    set_material_conditions(conditions, defects)
    conditions.T_dep_matrix_mu_flag = 'Off'
    conditions.mu_conditions_flag = mu_conditions_flag
    conditions.mu_GaN = mu_GaN
    mu_Ga, mu_N = chem_potentials_from_conditions(conditions)
    names = list(defects.element_names)
    conditions.muT_equilibrium = -30 * np.ones((conditions.num_T_equilibrium, defects.num_elements))
    conditions.muT_equilibrium[:, names.index('Ga')] = mu_Ga
    conditions.muT_equilibrium[:, names.index('N')] = mu_N
    nothing_fixed(conditions, defects)
    return conditions, defects
