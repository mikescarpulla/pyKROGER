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


def kinetic_setup(insert_negative_U=True):
    """CdTe problem of the kinetic codes (KROGER.DK, KROGER.D3RP1D, precipitates).

    The native-defect database CdTe_Intuon_natives, band, carrier and
    transport parameters (placeholders), the standard reaction network
    (rxns_generate) and a Te precipitate definition (Te_i attach).
    insert_negative_U inserts the metastable intermediates of the negative-U
    centers V_Te and Te_Cd (U = -0.3 eV, placeholder).
    Returns (conditions, defects, rxns, precips).  (MATLAB: CdTe/CdTe_kinetic_setup.m)
    """
    from ..constants import physical_constants
    from ..defects_db import defects_db_insert_intermediates, defects_db_load
    from ..kinetics.precipitates import precips_new
    from ..kinetics.rxns import rxns_finalize, rxns_generate
    from ..struct import Struct
    conditions = physical_constants()
    defects = defects_db_load('CdTe_Intuon_natives.json')
    if insert_negative_U:
        defects = defects_db_insert_intermediates(defects, 'all', -0.3)
    conditions.vib_ent_flag = 'Off'
    conditions.T_dep_bands_flag = 'On'
    conditions.TRef = 300
    conditions.Eg0 = 1.606
    conditions.varshini_a = 4.0e-4
    conditions.varshini_b = 160
    conditions.EcT_fraction = 0.5
    conditions.NcRef = 7.5e17
    conditions.NvRef = 1.8e19
    conditions.EgRef = 1.5
    conditions.EvRef = 0
    conditions.Boltz_or_FD_flag = 'Hybrid'
    conditions.FD_threshold_kT = 3
    conditions.FD_blend_kT = 1
    conditions.eps_r = 10.4
    conditions.num_sites = np.full(4, 1.47e22)
    conditions.carrier_names = ['e^{-}', 'h^{+}']
    conditions.carrier_kind = ['band', 'band']
    conditions.carrier_q = np.array([-1.0, 1.0])
    conditions.carrier_band_ref = ['CB', 'VB']
    conditions.carrier_dE = np.array([0.0, 0.0])
    conditions.carrier_N_ratio = np.array([1.0, 1.0])
    conditions.carrier_site_index = np.array([np.nan, np.nan])
    conditions.carrier_degen = np.array([1.0, 1.0])
    conditions.carrier_mstar_th = np.array([0.1, 0.8])
    conditions.carrier_mu300 = np.array([1000.0, 80.0])
    conditions.carrier_mu_Texp = np.array([-1.5, -1.5])
    conditions.carrier_hop_D0 = np.array([np.nan, np.nan])
    conditions.carrier_hop_Em = np.array([np.nan, np.nan])
    conditions.mediated_diffusion_flag = 'Off'
    conditions.kinetic_defect_list = []
    conditions.T_anneal = 1173
    gen = Struct(nu0_attempt=1e13, r_capture_cm=0.5e-7, coulomb_flag=1, complex_dissociation_flag='DetailedBalance',
                 frenkel_flag='On', B_rad=1e-10, relax_Ea=0.5, interband_k0=1e13, polaron_nu0=1e13,
                 polaron_E_trap=[np.nan, np.nan], polaron_sigma=[np.nan, np.nan])
    rl = rxns_generate(defects, conditions, gen)
    rxns = rxns_finalize(rl, defects, conditions, 'CdTe_Intuon_natives.mat')
    precips = precips_new('Te_precips')
    precips.unit_element_names = ['Te']
    precips.unit_element_counts = [1]
    precips.Omega = 3.40e-23
    precips.gamma = None
    precips.g_unit_T = [300]
    precips.g_unit = [0]
    precips.attach_names = ['Te_{I,split}']
    precips.N_explicit = 50
    precips.N_max = 1e9
    precips.bin_ratio = 1.25
    return conditions, defects, rxns, precips


def dbt_params():
    """Optical (trap <-> band) problem of CdTe for the dbt optics package, used by
    KROGER.DK for illumination (MATLAB: CdTe/CdTe_dbt_params.m).  Placeholder
    values; Gaussian light of 1e17 photons cm^-2 s^-1 at 1.0 eV."""
    from ..struct import Struct
    p = Struct()
    p.q = 1.602176634e-19
    p.h_J = 6.62607015e-34
    p.hbar_J = p.h_J / (2 * np.pi)
    p.h_eV = p.h_J / p.q
    p.hbar_eV = p.hbar_J / p.q
    p.kB_J = 1.380649e-23
    p.kB_eV = p.kB_J / p.q
    p.c = 2.99792458e8
    p.c_cms = p.c * 100
    p.eps0 = 8.8541878128e-12
    p.m0 = 9.1093837015e-31
    p.Ry_H = 13.605693122994
    p.T = 300
    p.kBT_eV = p.T * p.kB_eV
    p.material = Struct(eps_s=10.4, nr=2.9)
    p.bands = Struct(Eg_0K=1.606, gapModel='varshni', aV=4.0e-4, bV=160, Sg=2.0, hw_ph=0.015, xv=0.3, massModel='kane',
                     mc=0.09, mv=0.70, EP=20.0, Dso=0.90, Mc=1, bgr_on=False, bgr_Cc=[], bgr_Cv=[], bgr_tol=1e-8,
                     bgr_maxiter=300)
    p.bands.Ry_c = p.Ry_H * p.bands.mc / p.material.eps_s ** 2
    p.bands.Ry_v = p.Ry_H * p.bands.mv / p.material.eps_s ** 2
    p.carriers = Struct(vth_n_300=1e7, vth_p_300=1e7, vth_n=1e7, vth_p=1e7, EF0=0.75, EFn0=0.75, EFp0=0.75,
                        nonEQ_mode='densities', n=1, p=1, EFn=[], EFp=[])
    p.trap = Struct(NT=1e16, ET0=0.90, xT=0.3, g=1, wv=0.7, wc=0.3, envelope='auto', a_v_nm=0.5, a_c_nm=0.5, S=5,
                    hw0=0.020, Z_TC=0, Z_VT=0, nonrad_captureModel='constant', sig_n=1e-15, sig_p=1e-15, nsig=8,
                    trim=1e-14, gammaFWHM=0.020, keepChannels=False, maxChannelElements=2e6)
    p.light = Struct(int_BB_flag=False, Phi_ext_type='gaussian', gauss_tot_flux=1e17, gauss_center=1.00, gauss_fwhm=0.05,
                     uni_density=1e18, uni_Elo=0.2, uni_Ehi=1.0, extBB_tot_flux=1e18, extBB_T=5800, custom=[], Eph_eV=[],
                     Emin=[], Emax=[], dE=[], maxPoints=20000)
    p.light.extBB_kBT = p.light.extBB_T * p.kB_eV
    p.b2b = Struct(on=True)
    return p
