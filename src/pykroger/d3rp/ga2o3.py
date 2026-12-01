"""beta-Ga2O3 problem of the kinetic codes (KROGER.D3RP1D, KROGER.DK, KROGER.SQ).

MATLAB: D3RP/D3RP_Ga2O3_setup.m, D3RP_Ga2O3_Set_Material_Conditions.m,
D3RP_Ga2O3_Set_Thermo_Conditions.m, D3RP_Ga2O3_Set_Kinetic_Conditions.m,
D3RP_Ga2O3_Set_Geometry_BC.m, D3RP_Ga2O3_ambient_mu.m,
D3RP_Ga2O3_chem_potentials.m.  Indices are 0-based (carrier_site_index,
growth_element_sites).
"""

import warnings

import numpy as np

from ..constants import physical_constants
from ..defects_db import defects_db_load
from ..functions import register
from ..kinetics.rxns import rxns_load
from ..struct import Struct
from ..thermo import G
from .common import set_solver_defaults

DEFECT_DATABASE = 'Ga2O3_D3RP_defects_11262026.json'
RXNS_DATABASE = 'Ga2O3_D3RP_rxns_11262026.json'


def set_material_conditions(conditions):
    """Bands, statistics, dielectric constant, lattice, sites and electronic carriers of beta-Ga2O3."""
    conditions.vibent_T0 = 870
    conditions.vib_ent_flag = 'Quantum'
    conditions.vibent_f_S = 1
    conditions.TRef = 300
    conditions.EgRef = 4.8
    conditions.EvRef = 0
    conditions.NcRef = 1e19
    conditions.NvRef = 5e20
    conditions.T_dep_bands_flag = 'On'
    conditions.Eg0 = 5.1
    conditions.varshini_a = 0.00105248259206626
    conditions.varshini_b = 676.975385507958
    conditions.EcT_fraction = 0.40
    conditions.Boltz_or_FD_flag = 'Hybrid'
    conditions.FD_threshold_kT = 3
    conditions.FD_blend_kT = 1
    conditions.eps_r = 10.0
    conditions.lattice_constants_A = [12.214, 3.0371, 5.7981]
    conditions.lattice_angles_deg = [90, 103.83, 90]
    conditions.num_sites = np.full(9, 1.91e22)
    conditions.carrier_names = ['e^{-}', 'h^{+}', 'STH_{1}^{+1}', 'STH_{2}^{+1}']
    conditions.carrier_kind = ['band', 'band', 'localized', 'localized']
    conditions.carrier_q = np.array([-1, 1, 1, 1], dtype=float)
    conditions.carrier_band_ref = ['CB', 'VB', 'VB', 'VB']
    conditions.carrier_dE = np.array([0, 0, 0.4, 0.4])
    conditions.carrier_N_ratio = np.array([1, 1, np.nan, np.nan])
    conditions.carrier_site_index = np.array([np.nan, np.nan, 2, 3])   # O1, O2 (0-based)
    conditions.carrier_degen = np.array([1, 1, 1, 1], dtype=float)
    conditions.carrier_mstar_th = np.array([0.28, 3.0, np.nan, np.nan])
    conditions.carrier_mu300 = np.array([150, 5, np.nan, np.nan], dtype=float)
    conditions.carrier_mu_Texp = np.array([-1.5, -1.5, np.nan, np.nan])
    conditions.carrier_hop_D0 = np.array([np.nan, np.nan, 0, 0])
    conditions.carrier_hop_Em = np.array([np.nan, np.nan, 0, 0])
    return conditions


def set_thermo_conditions(conditions):
    """Anneal temperature, ambient (pO2 at both faces) and the initial state."""
    conditions.T_anneal = 1273.15
    conditions.T_dep_matrix_mu_flag = 'On'
    conditions.P_units = 'atm'
    conditions.P_tot = 1
    conditions.mu_O_fixed = 0
    conditions.mu_Ga2O3 = -10.22
    conditions.ambient_mu_function = 'D3RP_Ga2O3_ambient_mu'
    conditions.ambient_left = 1
    conditions.ambient_right = 1
    conditions.init_mode = 'fullquench'
    conditions.T_init = 2073.15
    conditions.ambient_init = 0.02
    conditions.fixed_element_names = ['Sn']
    conditions.fixed_element_concs = [1e18]
    return conditions


def set_kinetic_conditions(conditions):
    """Defects to simulate, mediated diffusion and anisotropic diffusion."""
    conditions.kinetic_defect_list = []
    conditions.mediated_diffusion_flag = 'Off'
    conditions.mediated_diffusion_norm = 'site_fraction'
    conditions.diffusion_anisotropy_flag = 'On'
    return conditions


def set_geometry_bc(conditions):
    """Wafer geometry, mesh, surface conditions and output times of the anneal."""
    conditions.depth_direction = '(001)'
    conditions.thickness_um = 650
    conditions.mesh_h0_nm = 0.5
    conditions.mesh_ratio = 1.08
    conditions.mesh_hmax_um = 5
    conditions.symmetry_flag = 'Auto'
    conditions.EFs_ref = 'Ec'
    conditions.EFs_left_eV = 1.0
    conditions.EFs_right_eV = 1.0
    conditions.surface_exchange_flag = 'Dirichlet'
    conditions.surface_velocity_cm_s = 1
    conditions.surface_growth_flag = 'On'
    conditions.growth_element = 'Ga'
    conditions.growth_element_sites = [0, 1]
    conditions.t_out = np.logspace(-9, np.log10(3600), 50)
    return conditions


def setup():
    """The beta-Ga2O3 kinetic problem: (conditions, defects, rxns)."""
    conditions = physical_constants()
    conditions.defect_db_fname = DEFECT_DATABASE
    conditions.rxns_db_fname = RXNS_DATABASE
    defects = defects_db_load(DEFECT_DATABASE)
    set_material_conditions(conditions)
    set_thermo_conditions(conditions)
    set_kinetic_conditions(conditions)
    set_geometry_bc(conditions)
    set_solver_defaults(conditions)
    rxns = rxns_load(RXNS_DATABASE, defects, conditions)
    return conditions, defects, rxns


def chem_potentials(T, pO2, conditions):
    """mu_Ga, mu_O (eV/atom) at T and pO2 (conditions.P_units) over Ga2O3, mu_Ga capped at
    G_Ga_ls (Ga metal); T_dep_matrix_mu_flag 'Off': mu_O = mu_O_fixed,
    mu_Ga = (mu_Ga2O3 - 3 mu_O)/2.  Returns (mu_Ga, mu_O, info)."""
    T = np.asarray(T, dtype=float)
    info = Struct(Ga_rich_capped=np.zeros(T.shape, dtype=bool))
    if conditions.T_dep_matrix_mu_flag == 'On':
        P_tot = conditions.P_tot
        units = conditions.P_units
        G_O2 = np.reshape(G('O2_gv', np.atleast_1d(T), P_tot, pO2 / P_tot, units), T.shape)
        G_Ga2O3 = np.reshape(G('Ga2O3_ls', np.atleast_1d(T), P_tot, 1, units), T.shape)
        G_Ga = np.reshape(G('Ga_ls', np.atleast_1d(T), P_tot, 1, units), T.shape)
        mu_O = G_O2 / 2
        mu_Ga = (G_Ga2O3 - 3 * mu_O) / 2
        capped = mu_Ga > G_Ga
        if np.any(capped):
            mu_Ga = np.where(capped, G_Ga, mu_Ga)
            mu_O = np.where(capped, (G_Ga2O3 - 2 * mu_Ga) / 3, mu_O)
            info.Ga_rich_capped = capped
            warnings.warn('D3RP_Ga2O3_chem_potentials: pO2 below the Ga2O3/Ga coexistence value - mu_Ga capped at G_Ga_ls')
        info.G_O2 = G_O2
        info.G_Ga2O3 = G_Ga2O3
        info.G_Ga_ls = G_Ga
    else:
        mu_O = conditions.mu_O_fixed * np.ones(T.shape)
        mu_Ga = (conditions.mu_Ga2O3 - 3 * mu_O) / 2
    return mu_Ga, mu_O, info


def ambient_mu(T, pO2, conditions, defects):
    """Element chemical potentials of an O2 ambient over Ga2O3 (NaN for all but Ga and O)."""
    mu = np.full(int(defects.num_elements), np.nan)
    mu_Ga, mu_O, _ = chem_potentials(T, pO2, conditions)
    names = list(defects.element_names)
    mu[names.index('Ga')] = float(np.ravel(mu_Ga)[0])
    mu[names.index('O')] = float(np.ravel(mu_O)[0])
    return mu


ambient_mu.kroger_name = 'D3RP_Ga2O3_ambient_mu'
register('D3RP_Ga2O3_ambient_mu', ambient_mu)
