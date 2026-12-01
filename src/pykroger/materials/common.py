"""Pieces shared by the material set-ups."""

import numpy as np

from ..constants import physical_constants


def band_parameters(conditions, Eg0, varshini_a, varshini_b, EcT_fraction, NcRef, NvRef, TRef=300):
    """Varshni band gap and T^1.5 densities of states at T_equilibrium and T_fullquench.

    A fraction EcT_fraction of the gap shrinkage happens in the conduction
    band, the rest in the valence band (Ev(0 K) = 0).
    """
    conditions.TRef = TRef
    conditions.NcRef = NcRef
    conditions.NvRef = NvRef
    conditions.Eg0 = Eg0
    conditions.varshini_a = varshini_a
    conditions.varshini_b = varshini_b
    conditions.EcT_fraction = EcT_fraction
    conditions.EvT_fraction = 1 - EcT_fraction
    T = np.atleast_1d(np.asarray(conditions.T_equilibrium, dtype=float))
    conditions.NcT_equilibrium = NcRef * (T / TRef) ** 1.5
    conditions.NvT_equilibrium = NvRef * (T / TRef) ** 1.5
    delta = (varshini_a * T**2) / (T + varshini_b)
    conditions.EgT_equilibrium = Eg0 - delta
    conditions.EcT_equilibrium = Eg0 * np.ones(delta.shape) - EcT_fraction * delta
    conditions.EvT_equilibrium = np.zeros(delta.shape) + conditions.EvT_fraction * delta
    Tq = conditions.T_fullquench
    conditions.NcT_fullquench = NcRef * (Tq / TRef) ** 1.5
    conditions.NvT_fullquench = NvRef * (Tq / TRef) ** 1.5
    delta_q = (varshini_a * Tq**2) / (Tq + varshini_b)
    conditions.EgT_fullquench = Eg0 - delta_q
    conditions.EcT_fullquench = Eg0 - EcT_fraction * delta_q
    conditions.EvT_fullquench = conditions.EvT_fraction * delta_q
    return conditions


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


def new_conditions(T_list, defects, T_fullquench=300):
    """Conditions with temperatures and the usual calculation settings, nothing fixed."""
    T_list = np.atleast_1d(np.asarray(T_list, dtype=float))
    conditions = physical_constants()
    conditions.T_equilibrium = T_list
    conditions.num_T_equilibrium = T_list.size
    conditions.kBT_equilibrium = conditions.kB * T_list
    conditions.T_fullquench = T_fullquench
    conditions.kBT_fullquench = conditions.kB * T_fullquench
    conditions.fullquench_EF_search_step_divisor = 5
    conditions.T_dep_bands_flag = 'On'
    conditions.Boltz_or_FD_flag = 'FD'
    conditions.vib_ent_flag = 'Quantum'
    conditions.site_blocking_flag = 'Off'
    conditions.search_method_quiet_flag = 'On'
    conditions.Ef_mu_guesses_supplied_flag = 'Off'
    conditions.num_elements = defects.num_elements
    return conditions


def nothing_fixed(conditions, defects):
    """No doping, no fixed defects or elements."""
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
    return conditions
