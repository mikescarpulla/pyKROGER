"""beta-Ga2O3 set-up (MATLAB: Ga2O3/KROGER_Set_Ga2O3_Material_Conditions.m,
Ga_O_Ga2O3_chem_potentials_from_conditions.m, KROGER_Ga2O3_default_conditions.m,
KROGER_Ga2O3_set_pO2.m).

Site convention (0-based indices into conditions.num_sites):
Ga1, Ga2, O1, O2, O3, ia, ib, ic, unspecified interstitial.
"""

import numpy as np

from ..io import load_defects
from ..thermo import G
from .common import band_parameters, new_conditions, nothing_fixed, set_prefactors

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
    conditions.EgRef = 4.8
    conditions.EvRef = 0
    conditions.EcRef = conditions.EgRef
    band_parameters(conditions, Eg0=5.1, varshini_a=0.00105248259206626, varshini_b=676.975385507958,
                    EcT_fraction=0.40, NcRef=1e19, NvRef=5e20)
    conditions.num_sites = np.full(9, 1.91e22)
    set_prefactors(conditions, defects)
    return conditions, defects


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
    conditions = new_conditions(T_list, defects)
    conditions.sth_flag = 1
    conditions.E_relax_sth1 = 0.52
    conditions.E_relax_sth2 = 0.53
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

    nothing_fixed(conditions, defects)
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


def impurity_mu_limit_imposed_by_pO2(T, P_tot, P_units, mu_O):
    """Upper limits of the impurity chemical potentials set by their oxides at mu_O.

    Returns an array (num_T x 17), columns Si H Fe Sn Cr Ti Ir Mg Ca Zn Co Zr
    Hf Ta Ge Pt Rh (elements 2.. of the Varley database); -30 eV where no
    oxide data exist.  Needs the G functions of the oxides.
    """
    T = np.atleast_1d(np.asarray(T, dtype=float))
    mu_O = np.asarray(mu_O, dtype=float).ravel()

    def g(name):
        return G(name, T, P_tot, 1, P_units)

    def lowest(*values):
        return np.min(np.column_stack(values), axis=1)

    Si = lowest(g('SiO2_ls') - 2 * mu_O, g('SiO_gv') - mu_O)
    H = (lowest(g('H2O_ls'), g('H2O_gv')) - mu_O) / 2
    Fe = lowest(g('FeO_ls') - mu_O, (g('Fe2O3_ls') - 3 * mu_O) / 2, (g('Fe3O4_ls') - 4 * mu_O) / 3)
    Sn = lowest(g('SnO2_ls') - 2 * mu_O, g('SnO_ls') - mu_O)
    Cr = lowest(g('CrO_ls') - mu_O, g('CrO2_ls') - 2 * mu_O, (g('Cr2O3_ls') - 3 * mu_O) / 2, (g('Cr3O4_ls') - 4 * mu_O) / 3)
    Ti = lowest(g('TiO_ls') - mu_O, g('TiO2_ls') - 2 * mu_O, (g('Ti2O3_ls') - 3 * mu_O) / 2)
    Ir = lowest(lowest(g('IrO2_ls'), g('IrO2_gv')) - 2 * mu_O, g('IrO3_gv') - 3 * mu_O)
    Mg = lowest(g('MgO_ls'), g('MgO_gv')) - mu_O
    Ca = lowest(g('CaO_ls'), g('CaO_gv')) - mu_O
    none = -30 * np.ones(T.size)
    Zr = lowest(g('ZrO2_ls'), g('ZrO2_gv')) - 2 * mu_O
    Hf = g('HfO2_ls') - 2 * mu_O
    out = np.column_stack([Si, H, Fe, Sn, Cr, Ti, Ir, Mg, Ca, none, none, Zr, Hf, none, none, none, none])
    if np.any(np.isinf(out)):
        raise ValueError('Infinite mu detected - this happens when there is no model for G0 for the T requested for some substance(s)')
    return out


def mu_boundaries(T_list=(300, 600, 900, 1200, 1500, 1800, 2100), P=1, P_units='atm'):
    """The Ga-rich/O-rich lines of Ga2O3 (and of Ga2O vapor) in the (mu_Ga, mu_O) plane.

    Returns a dict: for each T, the end points (mu_Ga at mu_O = 0, mu_O at
    mu_Ga = 0) of 2 mu_Ga + 3 mu_O = G_Ga2O3 and 2 mu_Ga + mu_O = G_Ga2O
    (MATLAB: Ga2O3/Mu_Boundaries.m; plot with pykroger.plotting.plot_mu_boundaries).
    """
    T = np.atleast_1d(np.asarray(T_list, dtype=float))
    G_Ga2O3 = G('Ga2O3_ls', T, P, 1, P_units)
    G_Ga2O = G('Ga2O_gv', T, P, 1, P_units)
    return {'T': T, 'Ga2O3_mu_Ga': G_Ga2O3 / 2, 'Ga2O3_mu_O': G_Ga2O3 / 3, 'Ga2O_mu_Ga': G_Ga2O / 2, 'Ga2O_mu_O': G_Ga2O}
