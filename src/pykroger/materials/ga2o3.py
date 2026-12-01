"""beta-Ga2O3 set-up (MATLAB: Ga2O3/KROGER_Set_Ga2O3_Material_Conditions.m,
Ga_O_Ga2O3_chem_potentials_from_conditions.m, KROGER_Ga2O3_default_conditions.m,
KROGER_Ga2O3_set_pO2.m).

Site convention (0-based indices into conditions.num_sites):
Ga1, Ga2, O1, O2, O3, ia, ib, ic, unspecified interstitial.
"""

import numpy as np

from ..constants import physical_constants
from ..io import load_defects
from ..thermo import G

DEFAULT_DATABASE = 'Ga2O3_Varley_all_defects_new_092724.json'


def set_material_conditions(conditions, defects):
    """Bands, densities of states, site densities and phonon temperature of Ga2O3.

    Needs conditions.T_equilibrium and conditions.T_fullquench.  Sets the
    T-dependent band edges (Varshni, Eg0 = 5.1 eV, a fraction EcT_fraction =
    0.40 of the gap shrinkage in the conduction band), Nc and Nv ~ T^1.5,
    conditions.num_sites, and the chargestate prefactors
    defects.cs_site_prefactor and defects.cs_tot_prefactor.
    """
    conditions.vibent_T0 = 870
    conditions.TRef = 300
    conditions.EgRef = 4.8
    conditions.EvRef = 0
    conditions.EcRef = conditions.EgRef
    conditions.NcRef = 1e19
    conditions.NvRef = 5e20
    conditions.Eg0 = 5.1
    conditions.varshini_a = 0.00105248259206626
    conditions.varshini_b = 676.975385507958
    conditions.EcT_fraction = 0.40
    conditions.EvT_fraction = 1 - conditions.EcT_fraction

    T = np.atleast_1d(np.asarray(conditions.T_equilibrium, dtype=float))
    conditions.NcT_equilibrium = conditions.NcRef * (T / conditions.TRef) ** 1.5
    conditions.NvT_equilibrium = conditions.NvRef * (T / conditions.TRef) ** 1.5
    delta_Eg = (conditions.varshini_a * T**2) / (T + conditions.varshini_b)
    conditions.EgT_equilibrium = conditions.Eg0 - delta_Eg
    conditions.EcT_equilibrium = conditions.Eg0 * np.ones(delta_Eg.shape) - conditions.EcT_fraction * delta_Eg
    conditions.EvT_equilibrium = np.zeros(delta_Eg.shape) + conditions.EvT_fraction * delta_Eg

    Tq = conditions.T_fullquench
    conditions.NcT_fullquench = conditions.NcRef * (Tq / conditions.TRef) ** 1.5
    conditions.NvT_fullquench = conditions.NvRef * (Tq / conditions.TRef) ** 1.5
    delta_Eg_q = (conditions.varshini_a * Tq**2) / (Tq + conditions.varshini_b)
    conditions.EgT_fullquench = conditions.Eg0 - delta_Eg_q
    conditions.EcT_fullquench = conditions.Eg0 - conditions.EcT_fraction * delta_Eg_q
    conditions.EvT_fullquench = conditions.EvT_fraction * delta_Eg_q

    conditions.num_sites = np.full(9, 1.91e22)
    set_prefactors(conditions, defects)
    return conditions, defects


def set_prefactors(conditions, defects):
    """Chargestate prefactors from site densities and degeneracies.

    cs_site_prefactor = the largest number of the chargestate the sites can
    hold (min over sites of num_sites/cs_num_each_site); cs_tot_prefactor =
    config degeneracy * electronic degeneracy * cs_site_prefactor.
    """
    num_sites = np.asarray(conditions.num_sites, dtype=float).ravel()
    need = np.atleast_2d(np.asarray(defects.cs_num_each_site, dtype=float))
    with np.errstate(divide='ignore'):
        ratio = num_sites[None, :] / need
    defects.cs_site_prefactor = np.sort(ratio, axis=1)[:, 0]
    defects.cs_tot_prefactor = (np.asarray(defects.cs_degen_factor_config, dtype=float).ravel() *
                                np.asarray(defects.cs_degen_factor_elec, dtype=float).ravel() *
                                defects.cs_site_prefactor)
    return defects


def chem_potentials_from_conditions(conditions):
    """mu_Ga and mu_O of Ga2O3 at every T of conditions.T_equilibrium.

    conditions.T_dep_matrix_mu_flag 'Off' (constant mu from
    conditions.mu_Ga2O3, mu_conditions_flag 'O-rich' or 'Ga-rich') or 'On'
    (thermochemistry; mu_conditions_flag 'O2-1atm', 'air-1atm',
    'pO2-variable' (conditions.pO2, P_tot, P_units), 'pGa_vap-variable'
    (conditions.pGa_vap) or 'Ga_ls-rich').  The 'On' cases need the G
    functions (see :mod:`pykroger.thermo`).  Returns (mu_Ga, mu_O), 1-D.
    """
    T = np.atleast_1d(np.asarray(conditions.T_equilibrium, dtype=float))
    flag = conditions.mu_conditions_flag
    if conditions.T_dep_matrix_mu_flag == 'Off':
        if flag == 'O-rich':
            mu_O = 0.0
            mu_Ga = conditions.mu_Ga2O3 / 2
        elif flag == 'Ga-rich':
            mu_Ga = 0.0
            mu_O = conditions.mu_Ga2O3 / 3
        else:
            raise ValueError('using T-independent mu values, conditions.mu_conditions_flag should be O-rich or Ga-rich')
        return np.full(T.size, mu_Ga), np.full(T.size, mu_O)
    if conditions.T_dep_matrix_mu_flag != 'On':
        raise ValueError('T_dep_matrix_mu_flag must be On or Off')
    pressures = {'pGa_vap': 0, 'pGaO_vap': 0, 'pGa2O_vap': 0, 'pO2': conditions.get('pO2', 0)}
    P_tot = conditions.get('P_tot', 1)
    P_units = conditions.get('P_units', 'atm')
    if flag == 'O2-1atm':
        pressures['pO2'] = 1
        P_tot = 1
        P_units = 'atm'
        G_Ga2O3 = G('Ga2O3_ls', T, P_tot, 1, P_units)
        mu_O = G('O2_gv', T, P_tot, 1, P_units) / 2
        mu_Ga = (G_Ga2O3 - 3 * mu_O) / 2
    elif flag == 'air-1atm':
        pressures['pO2'] = 0.2
        P_tot = 1
        P_units = 'atm'
        G_Ga2O3 = G('Ga2O3_ls', T, P_tot, 1, P_units)
        mu_O = G('O2_gv', T, P_tot, 0.2 / P_tot, P_units) / 2
        mu_Ga = (G_Ga2O3 - 3 * mu_O) / 2
    elif flag == 'pO2-variable':
        if conditions.get('pO2') is None:
            raise ValueError('if using conditions.mu_conditions_flag = pO2-variable, user must specify a pO2')
        G_Ga2O3 = G('Ga2O3_ls', T, P_tot, 1, P_units)
        mu_O = G('O2_gv', T, P_tot, conditions.pO2 / P_tot, P_units) / 2
        mu_Ga = (G_Ga2O3 - 3 * mu_O) / 2
    elif flag == 'pGa_vap-variable':
        if conditions.get('pGa_vap') is None:
            raise ValueError('if using conditions.mu_conditions_flag = pGa_vap-variable, user must specify a pGa_vap')
        pressures['pO2'] = 0
        pressures['pGa_vap'] = conditions.pGa_vap
        G_Ga2O3 = G('Ga2O3_ls', T, P_tot, 1, P_units)
        mu_Ga = G('Ga_gv', T, P_tot, conditions.pGa_vap / P_tot, P_units)
        mu_O = (G_Ga2O3 - 2 * mu_Ga) / 3
    elif flag == 'Ga_ls-rich':
        pressures['pO2'] = 0
        G_Ga2O3 = G('Ga2O3_ls', T, P_tot, 1, P_units)
        mu_Ga = G('Ga_ls', T, P_tot, 1, P_units)
        mu_O = (G_Ga2O3 - 2 * mu_Ga) / 3
    else:
        raise ValueError('using T dependent chemical potentials, conditions.mu_conditions_flag must be one of the coded scenarios')
    if any(np.ndim(v) != 0 for v in pressures.values()) or np.ndim(P_tot) != 0:
        raise ValueError('all pressures must scalar values - loop over pressure in the calling script if multiple P values are desired')
    if P_tot < sum(pressures.values()):
        raise ValueError('the total pressure must be >= sum of reactive (non inert) species pressures')
    return np.asarray(mu_Ga, dtype=float).ravel(), np.asarray(mu_O, dtype=float).ravel()


def default_conditions(T_list=None, database_file=None):
    """A complete, non-interactive KROGER problem for beta-Ga2O3 (Varley database).

    Bands, DOS and sites from :func:`set_material_conditions`; mu_Ga and mu_O
    of Ga2O3 in O2 at 1 atm (needs the G functions); every impurity absent
    (mu = -30 eV); Fermi-Dirac carriers with self-trapped holes, quantum
    vibrational entropy, nothing fixed, full quench to 300 K.
    T_list default: 2100, 1900, ..., 500 K.  Returns (conditions, defects).
    """
    if T_list is None:
        T_list = np.arange(2100, 499, -200)
    T_list = np.atleast_1d(np.asarray(T_list, dtype=float))
    defects = load_defects(database_file or DEFAULT_DATABASE)
    conditions = physical_constants()
    conditions.T_equilibrium = T_list
    conditions.num_T_equilibrium = T_list.size
    conditions.kBT_equilibrium = conditions.kB * T_list
    conditions.T_fullquench = 300
    conditions.kBT_fullquench = conditions.kB * conditions.T_fullquench
    conditions.fullquench_EF_search_step_divisor = 5
    conditions.T_dep_bands_flag = 'On'
    conditions.Boltz_or_FD_flag = 'FD'
    conditions.vib_ent_flag = 'Quantum'
    conditions.site_blocking_flag = 'Off'
    conditions.sth_flag = 1
    conditions.E_relax_sth1 = 0.52
    conditions.E_relax_sth2 = 0.53
    conditions.search_method_quiet_flag = 'On'
    conditions.Ef_mu_guesses_supplied_flag = 'Off'
    conditions.num_elements = defects.num_elements
    conditions.host_element_names = ['Ga', 'O']
    conditions.host_element_sites = [[0, 1], [2, 3, 4]]

    set_material_conditions(conditions, defects)

    conditions.T_dep_matrix_mu_flag = 'On'
    conditions.mu_conditions_flag = 'O2-1atm'
    conditions.P_units = 'atm'
    conditions.P_tot = 1
    mu_Ga, mu_O = chem_potentials_from_conditions(conditions)
    element_names = list(defects.element_names)
    conditions.muT_equilibrium = -30 * np.ones((conditions.num_T_equilibrium, defects.num_elements))
    conditions.muT_equilibrium[:, element_names.index('Ga')] = mu_Ga
    conditions.muT_equilibrium[:, element_names.index('O')] = mu_O

    conditions.Nd = 0
    conditions.Na = 0
    conditions.fixed_defects = np.zeros(defects.num_defects)
    conditions.num_fixed_defects = 0
    conditions.T_dep_fixed_defect_flag = 'Off'
    conditions.fixed_defects_concentrations = 0
    conditions.fixed_conc_flag = np.zeros(defects.num_elements)
    conditions.fixed_conc_values = np.zeros(defects.num_elements)
    conditions.num_fixed_elements = 0
    conditions.indices_of_fixed_elements = []
    return conditions, defects


def set_pO2(conditions, defects, pO2):
    """Sets mu_Ga and mu_O to equilibrium of Ga2O3 with O2 at partial pressure pO2.

    pO2 in conditions.P_units, at every T of conditions.T_equilibrium (needs
    the G functions).  Usable as the apply function of a pO2 loop variable.
    """
    conditions.T_dep_matrix_mu_flag = 'On'
    conditions.mu_conditions_flag = 'pO2-variable'
    conditions.pO2 = pO2
    mu_Ga, mu_O = chem_potentials_from_conditions(conditions)
    element_names = list(defects.element_names)
    conditions.muT_equilibrium[:, element_names.index('Ga')] = mu_Ga
    conditions.muT_equilibrium[:, element_names.index('O')] = mu_O
    return conditions
