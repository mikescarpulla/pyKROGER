"""CdTe set-up (MATLAB: CdTe/KROGER_Set_CdTe_Material_Conditions.m,
Cd_Te_CdTe_chem_potentials_from_conditions.m, KROGER_CdTe_default_conditions.m,
KROGER_CdTe_set_stoichiometry.m, Cd_CdTe_Te_Thermochem.m).

Site convention (0-based indices into conditions.num_sites): Cd, Te, Cd
interstitial, Te interstitial.
"""

import numpy as np

from ..io import load_defects
from ..thermo import G
from .common import band_parameters, new_conditions, nothing_fixed, set_prefactors

DEFAULT_DATABASE = 'CdTe_Intuon_natives.json'


def set_material_conditions(conditions, defects):
    """Bands (Varshni, Eg0 = 1.586 eV, 80 % of the shrinkage in the CB), DOS,
    sites (1.47e22 cm^-3 each) and phonon temperature (T0 = 200 K) of CdTe."""
    conditions.vibent_T0 = 200
    conditions.EgRef = 1.5
    conditions.EvRef = 0
    conditions.EcRef = conditions.EgRef
    band_parameters(conditions, Eg0=1.5860, varshini_a=5.9117e-4, varshini_b=160, EcT_fraction=0.80,
                    NcRef=1e18, NvRef=1e19)
    conditions.num_sites = np.full(4, 1.47e22)
    set_prefactors(conditions, defects)
    return conditions, defects


def chem_potentials_from_conditions(conditions):
    """mu_Cd and mu_Te of CdTe at every T of conditions.T_equilibrium.

    T_dep_matrix_mu_flag 'Off': mu_conditions_flag 'Te-rich' (mu_Te = 0,
    mu_Cd = mu_CdTe) or 'Cd-rich'.  'On' (needs the G functions):
    'CdTe_touching_Cd(l,s)' or 'CdTe_touching_Te(l,s)'.
    Returns (mu_Cd, mu_Te), 1-D.
    """
    T = np.atleast_1d(np.asarray(conditions.T_equilibrium, dtype=float))
    flag = conditions.mu_conditions_flag
    if conditions.T_dep_matrix_mu_flag == 'Off':
        if flag == 'Te-rich':
            mu_Te = 0.0
            mu_Cd = conditions.mu_CdTe
        elif flag == 'Cd-rich':
            mu_Cd = 0.0
            mu_Te = conditions.mu_CdTe
        else:
            raise ValueError('using T-independent mu values, conditions.mu_conditions_flag should be Cd-rich or Te-rich')
        return np.full(T.size, mu_Cd), np.full(T.size, mu_Te)
    if conditions.T_dep_matrix_mu_flag != 'On':
        raise ValueError('T_dep_matrix_mu_flag must be On or Off')
    P_tot = conditions.get('P_tot', 1)
    P_units = conditions.get('P_units', 'atm')
    if flag == 'CdTe_touching_Cd(l,s)':
        mu_Cd = G('Cd_ls', T, P_tot, 1, P_units)
        mu_Te = G('CdTe_ls', T, P_tot, 1, P_units) - mu_Cd
    elif flag == 'CdTe_touching_Te(l,s)':
        mu_Te = G('Te_ls', T, P_tot, 1, P_units)
        mu_Cd = G('CdTe_ls', T, P_tot, 1, P_units) - mu_Te
    elif flag in ('Cd_vapor_over_Cd_at_T_Cd', 'Te2_vapor_over_Te_at_T_Te'):
        raise NotImplementedError(f'mu_conditions_flag {flag}: this case is not finished in the MATLAB code '
                                  '(Cd_Te_CdTe_chem_potentials_from_conditions.m) and is not ported')
    else:
        raise ValueError('using T dependent chemical potentials, conditions.mu_conditions_flag must be one of the coded scenarios')
    return np.asarray(mu_Cd, dtype=float).ravel(), np.asarray(mu_Te, dtype=float).ravel()


def default_conditions(T_list=None, database_file=None):
    """A complete, non-interactive KROGER problem for CdTe (Intuon native defects).

    Te-rich, T-independent chemical potentials (mu_Te = 0, mu_Cd = mu_CdTe =
    -1.39 eV); Fermi-Dirac carriers, no self-trapped holes, quantum
    vibrational entropy, nothing fixed, full quench to 300 K.
    T_list default: 1173 K.  Returns (conditions, defects).
    """
    if T_list is None:
        T_list = [1173]
    defects = load_defects(database_file or DEFAULT_DATABASE)
    conditions = new_conditions(T_list, defects)
    conditions.sth_flag = 0
    conditions.host_element_names = ['Cd', 'Te']
    conditions.host_element_sites = [[0], [1]]
    set_material_conditions(conditions, defects)
    conditions.T_dep_matrix_mu_flag = 'Off'
    conditions.mu_conditions_flag = 'Te-rich'
    conditions.mu_CdTe = -1.39
    mu_Cd, mu_Te = chem_potentials_from_conditions(conditions)
    names = list(defects.element_names)
    conditions.muT_equilibrium = np.zeros((conditions.num_T_equilibrium, defects.num_elements))
    conditions.muT_equilibrium[:, names.index('Cd')] = mu_Cd
    conditions.muT_equilibrium[:, names.index('Te')] = mu_Te
    nothing_fixed(conditions, defects)
    return conditions, defects


def set_stoichiometry(conditions, defects, x_Te):
    """Fixes the atomic fraction x_Te = [Te]/([Te] + [Cd]) at every temperature.

    With N_FU formula units per cm^3 and the defect totals Te_def and Cd_def
    (relative to the perfect crystal), x_Te = (N_FU + Te_def)/(2 N_FU +
    Te_def + Cd_def), i.e. the exact linear constraint
    (1 - x_Te) Te_def - x_Te Cd_def = (2 x_Te - 1) N_FU, solved by the
    fixed-composition Newton solver.  The starting mu (muT_equilibrium) must
    lie on the host line mu_Cd + mu_Te = G_CdTe.  Usable as the apply
    function of a stoichiometry loop variable.
    """
    names = list(defects.element_names)
    host_names = list(conditions.host_element_names)
    num_sites = np.asarray(conditions.num_sites, dtype=float).ravel()
    sites_Cd = np.atleast_1d(conditions.host_element_sites[host_names.index('Cd')]).astype(int)
    sites_Te = np.atleast_1d(conditions.host_element_sites[host_names.index('Te')]).astype(int)
    formula_units = (num_sites[sites_Cd].sum() + num_sites[sites_Te].sum()) / 2
    A = np.zeros(defects.num_elements)
    A[names.index('Cd')] = -x_Te
    A[names.index('Te')] = 1 - x_Te
    conditions.fixed_composition_flag = 'On'
    conditions.fixed_composition_A = A
    conditions.fixed_composition_b = (2 * x_Te - 1) * formula_units
    conditions.pop('fixed_composition_host_coeffs', None)
    conditions.search_method_flag = 'Newton'
    return conditions


def vapor_pressures(T, P_units='atm'):
    """Equilibrium vapor pressures of Cd over Cd and Te over Te, and G of the phases.

    Returns a dict with T, pvap_Cd_over_Cd, pvap_Te_over_Te, G_Cd_ls, G_Cd_gv,
    G_Te_ls, G_Te_gv, G_CdTe_ls (MATLAB: Cd_CdTe_Te_Thermochem.m).
    """
    kB = 8.617333262e-5
    T = np.atleast_1d(np.asarray(T, dtype=float))
    out = {'T': T}
    for name in ('Cd_gv', 'Cd_ls', 'Te_gv', 'Te_ls', 'CdTe_ls'):
        out['G_' + name] = G(name, T, 1, 1, P_units)
    out['pvap_Cd_over_Cd'] = np.exp(-(out['G_Cd_gv'] - out['G_Cd_ls']) / (kB * T))
    out['pvap_Te_over_Te'] = np.exp(-(out['G_Te_gv'] - out['G_Te_ls']) / (kB * T))
    return out
