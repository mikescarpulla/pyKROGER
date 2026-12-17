"""A made-up binary semiconductor AB for the D3RP1D examples (E22, E23).

Band gap 2 eV, a shallow acceptor X on the B site (X_B, level Ev + 0.05 eV,
immobile) and a shallow interstitial donor M (M_i, level Ec - 0.05 eV,
mobile).  Every number is a placeholder chosen for the examples; none
describes a real material.  Sites: A and B sublattices and one interstitial
site type; the interstitial occupancy is limited by site exclusion
(conditions.site_exclusion_site_types), so M_i saturates at the
interstitial site density.

Surfaces of the default problem: left (x = 0) Fermi level pinned at midgap
for electrons and holes, no flux of M_i; right (x = L) ohmic for electrons
and holes (flat bands, equilibrium carrier densities) and M_i held at a
fixed concentration.
"""

import numpy as np

from ..constants import physical_constants
from ..defects_db import defects_db_load
from ..kinetics.network import kinetic_network
from ..kinetics.rxns import rxns_finalize, rxns_generate
from ..materials.common import set_prefactors
from ..struct import Struct
from .common import set_solver_defaults
from .initial import initial_bulk
from .site_exclusion import site_exclusion_setup

SITE_A = 0
SITE_B = 1
SITE_INTERSTITIAL = 2


def default_parameters():
    """Parameters of the problem (read once by :func:`setup`; not stored elsewhere)."""
    return Struct(
        T_K=300.0,
        band_gap_eV=2.0,
        Nc_cm3=2e18,
        Nv_cm3=1e19,
        eps_r=10.0,
        electron_mobility_cm2_Vs=500.0,
        hole_mobility_cm2_Vs=100.0,
        electron_thermal_mass=0.3,
        hole_thermal_mass=0.6,
        acceptor_level_above_Ev_eV=0.05,
        acceptor_total_cm3=1e16,
        donor_level_below_Ec_eV=0.05,
        donor_total_cm3=0.9e16,
        donor_mobility_cm2_Vs=10.0,
        site_density_A_cm3=2.5e22,
        site_density_B_cm3=2.5e22,
        interstitial_site_density_cm3=5e22,
        thickness_um=10.0,
        left_EF_above_Ev_eV=1.0,
        right_donor_concentration_cm3=0.9e16,
        auger_Cn_cm6_s=0.0,           # Auger coefficients (cm^6/s); 0 = no Auger reactions
        auger_Cp_cm6_s=0.0)


def build_database(parameters, kB):
    """The defect database: X_B (0/-1, immobile) and M_i (+1/0, mobile).

    Formation energies are at EF = Ev = 0 and mu = 0; their absolute values
    do not matter here because the X and M totals are fixed (bulk) or set
    through mu_M (right surface).  The diffusivity of M_i follows from its
    mobility by the Einstein relation at T_K, D = mobility*kB*T.
    """
    Eg = parameters.band_gap_eV
    acceptor_level = parameters.acceptor_level_above_Ev_eV
    donor_level = Eg - parameters.donor_level_below_Ec_eV
    Eform_X_neutral = 1.0
    Eform_M_neutral = 2.0
    D_donor = parameters.donor_mobility_cm2_Vs * kB * parameters.T_K
    source = Struct()
    source.element_names = ['A', 'B', 'X', 'M']
    source.defect_names = ['X_{B}', 'M_{i}']
    source.cs_names = ['X_{B}^{0}', 'X_{B}^{-1}', 'M_{i}^{+1}', 'M_{i}^{0}']
    source.cs_q = [0.0, -1.0, 1.0, 0.0]
    source.cs_Eform = [Eform_X_neutral, Eform_X_neutral + acceptor_level,
                       Eform_M_neutral - donor_level, Eform_M_neutral]
    source.cs_dm = [[0, -1, 1, 0], [0, -1, 1, 0], [0, 0, 0, 1], [0, 0, 0, 1]]
    source.cs_num_each_site = [[0, 1, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1]]
    source.cs_indices_lo = [0, 2]
    source.cs_indices_hi = [1, 3]
    source.cs_degen_factor_elec = [1, 1, 1, 1]
    source.cs_degen_factor_config = [1, 1, 1, 1]
    source.cs_Do = [0.0, 0.0, D_donor, D_donor]
    source.cs_Emigration = [0.0, 0.0, 0.0, 0.0]
    return defects_db_load(source)


def setup(parameters=None):
    """(conditions, defects, rxns) of the AB problem; conditions.ambient_right is
    set by :func:`set_right_donor_contact` (it needs the bulk Fermi level)."""
    if parameters is None:
        parameters = default_parameters()
    conditions = physical_constants()
    # material
    conditions.T_anneal = parameters.T_K
    conditions.T_dep_bands_flag = 'Off'
    conditions.TRef = 300
    conditions.EgRef = parameters.band_gap_eV
    conditions.EvRef = 0
    conditions.NcRef = parameters.Nc_cm3
    conditions.NvRef = parameters.Nv_cm3
    conditions.Boltz_or_FD_flag = 'Boltz'
    conditions.eps_r = parameters.eps_r
    conditions.vib_ent_flag = 'Off'
    conditions.num_sites = np.array([parameters.site_density_A_cm3, parameters.site_density_B_cm3,
                                     parameters.interstitial_site_density_cm3])
    conditions.site_exclusion_site_types = [SITE_INTERSTITIAL]
    conditions.carrier_names = ['e^{-}', 'h^{+}']
    conditions.carrier_kind = ['band', 'band']
    conditions.carrier_q = np.array([-1.0, 1.0])
    conditions.carrier_band_ref = ['CB', 'VB']
    conditions.carrier_dE = np.array([0.0, 0.0])
    conditions.carrier_N_ratio = np.array([1.0, 1.0])
    conditions.carrier_site_index = np.array([np.nan, np.nan])
    conditions.carrier_degen = np.array([1.0, 1.0])
    conditions.carrier_mstar_th = np.array([parameters.electron_thermal_mass, parameters.hole_thermal_mass])
    conditions.carrier_mu300 = np.array([parameters.electron_mobility_cm2_Vs, parameters.hole_mobility_cm2_Vs])
    conditions.carrier_mu_Texp = np.array([0.0, 0.0])
    conditions.carrier_hop_D0 = np.array([np.nan, np.nan])
    conditions.carrier_hop_Em = np.array([np.nan, np.nan])
    conditions.mediated_diffusion_flag = 'Off'
    conditions.kinetic_defect_list = []
    conditions.diffusion_anisotropy_flag = 'Off'
    # initial state: uniform equilibrium with the X and M totals fixed
    conditions.ambient_mu_function = 'D3RP_constant_ambient_mu'
    conditions.init_mode = 'equilibrium'
    conditions.init_mu = [0.0, 0.0, np.nan, np.nan]
    conditions.fixed_element_names = ['X', 'M']
    conditions.fixed_element_concs = [parameters.acceptor_total_cm3, parameters.donor_total_cm3]
    # surfaces: left closed to M (all mu NaN), right sets mu_M
    conditions.ambient_left = [np.nan, np.nan, np.nan, np.nan]
    conditions.ambient_right = [np.nan, np.nan, np.nan, np.nan]
    conditions.EFs_ref = ['Ev', 'bulk']
    conditions.EFs_left_eV = parameters.left_EF_above_Ev_eV
    conditions.EFs_right_eV = 0.0
    conditions.surface_exchange_flag = 'Dirichlet'
    conditions.surface_velocity_cm_s = 1
    conditions.surface_growth_flag = 'Off'
    # geometry and output
    conditions.thickness_um = parameters.thickness_um
    conditions.mesh_h0_nm = 1.0
    conditions.mesh_ratio = 1.1
    conditions.mesh_hmax_um = 0.1
    conditions.symmetry_flag = 'Off'
    conditions.t_out = np.logspace(-12, -3, 37)
    set_solver_defaults(conditions)
    conditions.solver.verbose = 0

    defects = build_database(parameters, conditions.kB)
    defects = set_prefactors(conditions, defects)
    generation = Struct(nu0_attempt=1e13, r_capture_cm=0.5e-7, coulomb_flag=1, complex_dissociation_flag='DetailedBalance',
                        frenkel_flag='On', B_rad=1e-10, relax_Ea=0.5, interband_k0=1e13, polaron_nu0=1e13,
                        polaron_E_trap=[np.nan, np.nan], polaron_sigma=[np.nan, np.nan],
                        auger_Cn_cm6_s=parameters.get('auger_Cn_cm6_s', 0.0),
                        auger_Cp_cm6_s=parameters.get('auger_Cp_cm6_s', 0.0))
    rxns = rxns_finalize(rxns_generate(defects, conditions, generation), defects, conditions, 'hypothetical_AB')
    set_right_donor_contact(conditions, defects, rxns, parameters.right_donor_concentration_cm3)
    return conditions, defects, rxns


def set_right_donor_contact(conditions, defects, rxns, concentration):
    """Sets mu_M of conditions.ambient_right so that the right surface holds
    M_i (all chargestates) at `concentration` (cm^-3), with the surface
    Fermi level at the bulk value of the initial state (ohmic contact) and
    the lattice-gas statistics of the interstitial site.  Returns mu_M (eV)."""
    T = conditions.T_anneal
    kT = conditions.kB * T
    model = kinetic_network(defects, conditions, T, rxns)
    E_ref = initial_bulk(model, conditions, defects, rxns, T, conditions.init_mode)[1]
    element = list(defects.element_names).index('M')
    members = np.flatnonzero(model.dm[:, element] != 0)
    # dilute concentrations at mu_M = 0, then the lattice gas of the site
    dilute = np.exp(model.lnN[members] - (model.g[members] + model.q[members] * E_ref) / kT)
    site_exclusion = site_exclusion_setup(model, conditions, defects)
    if site_exclusion is None:
        occupied = concentration
    else:
        sites = conditions.num_sites[SITE_INTERSTITIAL]
        occupied = concentration * sites / (sites - concentration)
    mu_M = kT * np.log(occupied / np.sum(dilute))
    ambient = np.array(conditions.ambient_right, dtype=float)
    ambient[element] = mu_M
    conditions.ambient_right = list(ambient)
    return mu_M
