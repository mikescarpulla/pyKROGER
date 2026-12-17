"""beta-Ga2O3 problem of the kinetic codes (KROGER.D3RP1D, KROGER.DK, KROGER.SQ).

MATLAB: D3RP/D3RP_Ga2O3_setup.m, D3RP_Ga2O3_Set_Material_Conditions.m,
D3RP_Ga2O3_Set_Thermo_Conditions.m, D3RP_Ga2O3_Set_Kinetic_Conditions.m,
D3RP_Ga2O3_Set_Geometry_BC.m, D3RP_Ga2O3_Set_QFL_Conditions.m,
D3RP_Ga2O3_ambient_mu.m, D3RP_Ga2O3_chem_potentials.m,
D3RP_Ga2O3_Build_Database.m, D3RP_Ga2O3_Build_Reactions.m.  Indices are
0-based (carrier_site_index, growth_element_sites).
"""

import re
import warnings

import numpy as np

from ..constants import physical_constants
from ..defects_db import defects_db_add_defect, defects_db_finalize, defects_db_load, defects_db_new
from ..functions import register
from ..kinetics.rxns import rxns_finalize, rxns_find, rxns_generate, rxns_load, rxns_print
from ..struct import Struct
from ..thermo import G
from .common import set_solver_defaults

DEFECT_DATABASE = 'Ga2O3_D3RP_defects_12082026.json'
RXNS_DATABASE = 'Ga2O3_D3RP_rxns_12082026.json'

# Sources of the diffusion and reaction parameters (checked December 2026; the
# MATLAB README_D3RP.md lists them with DOIs):
#   Lee, Scarpulla and Ertekin, Phys. Rev. Mater. 8, 054603 (2024)          V_Ga, Ga_i tensors
#   Frodason, Varley, Johansen, Vines and Van de Walle, PRB 107, 024109 (2023)  V_Ga, Ga_i NEB barriers
#   Azarov, Venkatachalapathy, Monakhov and Kuznetsov, APL 118, 232101 (2021)   V_Ga migration 0.8 eV
#   Kyrtsos, Matsubara and Bellotti, PRB 95, 245202 (2017)                  V_O barriers
#   McKnight, Lee and Ertekin, PRB 112, 024112 (2025)                       O_i tensor
#   Uhlendorf, Galazka and Schmidt, APL 119, 242106 (2021); Uhlendorf and Schmidt,
#     Phys. Rev. Mater. 7, 093402 (2023) and Z. Naturforsch. B 79, 225 (2024)   18O tracer diffusion
#   Frodason, Krzyzaniak, Vines, Varley, Van de Walle and Johansen, APL Mater. 11, 041121 (2023)
#                                                                            V_Ga-Sn_Ga pairs
#   Rock et al., APL Mater. 12, 081101 (2024)                               vacancy D normal to (010)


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


def set_qfl_conditions(conditions):
    """Quasi-Fermi-level (steady-state) calculation: band electrons and holes at
    EFn and EFp, chargestates and self-trapped carriers from the capture /
    emission / trapping reactions (pykroger.d3rp.qfl_steady_state)."""
    conditions.qfl_T = 300
    # defect totals: 'fullquench' (equilibrium at T_init and ambient_init,
    # frozen), 'equilibrium' (at qfl_T and ambient_init) or 'user'
    conditions.qfl_totals_mode = 'fullquench'
    # 'band_edges': EFn = Ec(T) - qfl_EFn_below_Ec, EFp = Ev(T) + qfl_EFp_above_Ev
    # 'absolute'  : qfl_EFn, qfl_EFp on the KROGER energy scale
    conditions.qfl_EF_ref = 'band_edges'
    conditions.qfl_EFp_above_Ev = np.linspace(4.0, 0.2, 39)
    conditions.qfl_EFn_below_Ec = 0.1 * np.ones(conditions.qfl_EFp_above_Ev.size)
    conditions.qfl_tol = 1e-11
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


def build_database(source='Ga2O3_Varley_all_defects_new_092724.json', print_summary=False):
    """The defect database of KROGER.D3RP1D for beta-Ga2O3 (MATLAB: D3RP_Ga2O3_Build_Database.m).

    Built from the Varley KROGER database with the extra per-chargestate
    fields of the kinetic codes (cs_Do, cs_Emigration and the diffusion
    tensor shape cs_D_reference_direction, cs_D_axes_prefactor,
    cs_D_axes_Eact; cs_diffusion_mediator_name; cs_is_placeholder) and the
    defect fields defect_is_complex, defect_constituents and
    defect_relax_parent.  Reaction properties are in the rxns database
    (build_reactions).  PLACEHOLDER: Sn_Ga^0, a shallow donor level
    Ec0 - Ed_Sn.  The sources of the diffusion parameters are in the comments
    below and in the MATLAB README_D3RP.md.  Save the result with
    pykroger.save_json.
    """
    src = defects_db_load(source)
    # CBM at 0 K on KROGER's absolute scale: Eg0 of the material conditions
    Ec0 = set_material_conditions(Struct()).Eg0
    Ed_Sn = 0.05                 # Sn_Ga donor ionization energy (eV) - placeholder

    # diffusion parameters (per chargestate) along the reference direction of each tensor,
    # D = D0*exp(-Em/kBT)
    # V_Ga, Ga_i along c: isolated-defect diffusivities of Lee, Scarpulla and Ertekin, Phys.
    # Rev. Mater. 8, 054603 (2024): V_Ga^3- 6.61e-10 (600 K) and 1.45e-6 cm2/s (1200 K),
    # effective barrier 0.79 eV; Ga_i^3+ 2.43e-8 and 8.89e-6 cm2/s, 0.61 eV.  They carry no
    # defect concentration, so they are absolute: D0 = D(1200 K)*exp(Em/kB/1200 K).  NEB
    # (Frodason et al., PRB 107, 024109 (2023)): V_Ga^3- 0.97 eV along [001], 2.08 eV along
    # [100] and [010]; Ga_i^3+ 0.72, 0.80, 1.02 eV along [010], [001], [100].  Experiment:
    # 0.8 +/- 0.1 eV, attributed to V_Ga (Azarov et al., APL 118, 232101 (2021))
    D0_VGa = 3.0e-3              # cm2/s
    Em_VGa = 0.79                # eV
    D0_Gai = 3.2e-3              # cm2/s
    Em_Gai = 0.61                # eV
    # V_O: Kyrtsos, Matsubara and Bellotti, PRB 95, 245202 (2017) (PBE, nu0 = 1e13 s^-1): the
    # six lowest V_O^2+ jumps (p3, p6, p4, p9, p11, p14) percolate in every direction, limited
    # by 1.6 eV; the same jumps need up to 2.6 eV for V_O^0; V_O^+ (not computed) the
    # midpoint.  Isotropic; D0 = a^2*nu0/6 with a ~ 3 A, nu0 = 1e13 s^-1
    D0_VO = 1e-3                 # cm2/s
    Em_VO = [1.6, 2.1, 2.6]      # eV, q = +2, +1, 0
    # O_i along b: McKnight, Lee and Ertekin, PRB 112, 024112 (2025), isolated-interstitial
    # diffusivities 2.30e-4 (O_i^0) and 6.33e-5 cm2/s (O_i^2-) at 1200 K, barriers 0.28 and
    # 0.24 eV; O_i^- takes the O_i^2- values.  Their O_i self-diffusivities along [100] and
    # [-201] bracket the 18O tracer activation energies of Uhlendorf et al. (3.2 +/- 0.4 eV
    # along [100], APL 119, 242106 (2021); 5.0 eV along [-201], Phys. Rev. Mater. 7, 093402
    # (2023)); the tracer D rises at low pO2 (Z. Naturforsch. B 79, 225 (2024)), where V_O
    # take over
    D0_Oi = [3.45e-3, 6.45e-4, 6.45e-4]   # cm2/s, q = 0, -1, -2
    Em_Oi = [0.28, 0.24, 0.24]           # eV
    # Sn moves only as part of a V_Ga-Sn_Ga pair (Frodason et al., APL Mater. 11, 041121
    # (2023); Rock et al., APL Mater. 12, 081101 (2024)).  Their reaction-diffusion fit took
    # free V_Ga as slow (0.1 cm2/s, 2.1 eV) and the pair binding as 1.6 eV
    D0_VGaSn = 0.2               # cm2/s, Frodason et al. (2023): fit to SIMS, (001) substrate, 1050-1250 C in O2
    Em_VGaSn = 3.0               # eV, same fit (3.0 +/- 0.4 eV)

    # anisotropy (frame e1 = a*, e2 = b, e3 = c): V_Ga, Ga_i from Lee et al. (2024), V_Ga along
    # b fitted to Rock et al. (examples/E20); O_i from McKnight et al. with equal prefactors
    # ASSUMED; V_Ga-Sn_Ga isotropic
    axes_prefactor_VGa = [13.2, 0.00146, 1]
    axes_Eact_VGa = [0.97, 0.99, 0]
    axes_prefactor_Gai = [10.5, 0.373, 1]
    axes_Eact_Gai = [0.54, 0.07, 0]
    reference_direction_c = '[001]'
    axes_prefactor_Oi = [1, 1, 1]
    axes_Eact_Oi = [[0.89, 0, 0.83], [0.94, 0, 0.94], [0.94, 0, 0.94]]   # rows: q = 0, -1, -2
    reference_direction_b = '[010]'
    axes_prefactor_VGaSn = [1, 1, 1]
    axes_Eact_VGaSn = [0, 0, 0]
    reference_direction_VGaSn = '(001)'

    q_VGa = [1, 0, -1, -2, -3]
    db = defects_db_new(src)

    # unrelaxed Ga vacancies
    options = dict(D0=D0_VGa, Em=Em_VGa, note='unrelaxed Ga vacancy; D: Lee et al. PRMater 8, 054603 (2024)', D_reference_direction=reference_direction_c,
                   D_axes_prefactor=axes_prefactor_VGa, D_axes_Eact=axes_Eact_VGa)
    db = defects_db_add_defect(db, src, 'V_{Ga1}', 'V_{GaI}', q_VGa, options)
    db = defects_db_add_defect(db, src, 'V_{Ga2}', 'V_{GaII}', q_VGa, options)

    # split (relaxed) Ga vacancies of the Varley database
    options = dict(D0=D0_VGa, Em=Em_VGa, relax_parent='V_{Ga1}', note='split vacancy, Varley database; D: Lee et al. PRMater 8, 054603 (2024), b axis fit to Rock et al. APL Mater 12, 081101 (2024)',
                   D_reference_direction=reference_direction_c, D_axes_prefactor=axes_prefactor_VGa, D_axes_Eact=axes_Eact_VGa)
    db = defects_db_add_defect(db, src, 'V_{Ga1,ib}', 'V_{GaI,ib}', q_VGa, options)
    db = defects_db_add_defect(db, src, 'V_{Ga1,ic}', 'V_{GaI,ic}', q_VGa, options)
    options['relax_parent'] = 'V_{Ga2}'
    db = defects_db_add_defect(db, src, 'V_{Ga2,ia}', 'V_{GaII,ia}', q_VGa, options)

    # O vacancies on the three O sites
    options = dict(D0=D0_VO, Em=Em_VO, note='O vacancy, Varley database; Em: Kyrtsos et al. PRB 95, 245202 (2017)')
    db = defects_db_add_defect(db, src, 'V_{O1}', 'V_{OI}', [2, 1, 0], options)
    db = defects_db_add_defect(db, src, 'V_{O2}', 'V_{OII}', [2, 1, 0], options)
    db = defects_db_add_defect(db, src, 'V_{O3}', 'V_{OIII}', [2, 1, 0], options)

    # Ga interstitial (3+ only)
    options = dict(D0=D0_Gai, Em=Em_Gai, note='Ga interstitial 3+ only; D: Lee et al. PRMater 8, 054603 (2024)', D_reference_direction=reference_direction_c,
                   D_axes_prefactor=axes_prefactor_Gai, D_axes_Eact=axes_Eact_Gai)
    db = defects_db_add_defect(db, src, 'Ga_{i}', 'Ga_{i}', 3, options)

    # O interstitial (Varley database chargestates 0, -1, -2)
    options = dict(D0=D0_Oi, Em=Em_Oi, note='O interstitial, Varley database; D: McKnight et al. PRB 112, 024112 (2025)', D_reference_direction=reference_direction_b,
                   D_axes_prefactor=axes_prefactor_Oi, D_axes_Eact=axes_Eact_Oi)
    db = defects_db_add_defect(db, src, 'O_{i}', 'O_{i}', [0, -1, -2], options)

    # Sn donor on the Ga2 (octahedral) site, +1 and 0; immobile (moves within V_Ga-Sn_Ga complexes)
    k1 = list(src.cs_names).index('Sn^{+1}_{GaII}')
    E_Sn_0 = src.cs_Eform[k1] + (Ec0 - Ed_Sn)
    options = dict(D0=0, Em=0, ph_q=0, ph_Eform=E_Sn_0, degen_elec_q=0, degen_elec_val=2,
                   note='Sn_GaII donor, immobile (moves within V_Ga-Sn_Ga complexes); 0 state PLACEHOLDER '
                        '(shallow level Ec0-Ed_Sn, spin degeneracy 2)')
    db = defects_db_add_defect(db, src, 'Sn_{Ga}', 'Sn_{GaII}', [1, 0], options)

    # complexes: V_Ga-Sn_Ga pairs mobile (Frodason et al.), the others immobile (no data)
    options = dict(D0=D0_VGaSn, Em=Em_VGaSn, is_complex=True, D_reference_direction=reference_direction_VGaSn,
                   D_axes_prefactor=axes_prefactor_VGaSn, D_axes_Eact=axes_Eact_VGaSn,
                   constituents=['V_{Ga2}', 'Sn_{Ga}'],
                   note='Varley database; mobile pair, D from Frodason et al. APL Mater. 11, 041121 (2023), consistent with Rock et al. APL Mater. 12, 081101 (2024)')
    db = defects_db_add_defect(db, src, 'V_{Ga2}-Sn_{Ga}', 'V_{GaII}-Sn_{GaII}', [1, 0, -1, -2], options)
    options['constituents'] = ['V_{Ga1,ib}', 'Sn_{Ga}']
    db = defects_db_add_defect(db, src, 'V_{Ga1,ib}-Sn_{Ga}', 'V_{GaI,ib}-Sn_{Ga}', [0, -1, -2], options)
    options['constituents'] = ['V_{Ga1,ic}', 'Sn_{Ga}']
    db = defects_db_add_defect(db, src, 'V_{Ga1,ic}-Sn_{Ga}', 'V_{GaI,ic}-Sn_{Ga}', [0, -1, -2], options)
    options = dict(D0=0, Em=0, is_complex=True, note='Varley database', constituents=['Sn_{Ga}', 'V_{O3}'])
    db = defects_db_add_defect(db, src, 'Sn_{Ga}-V_{O3}', 'Sn_{GaII}-V_{OIII}', [2, 1, 0, -1], options)
    options['constituents'] = ['V_{Ga1,ib}', 'V_{O1}']
    db = defects_db_add_defect(db, src, 'V_{Ga1,ib}-V_{O1}', 'V_{GaI,ib}-V_{OI}', [2, 1, 0, -1, -2, -3], options)
    options['constituents'] = ['O_{i}', 'Sn_{Ga}']
    db = defects_db_add_defect(db, src, 'O_{i}-Sn_{Ga}', 'O_{i}-Sn_{GaII}', [0, -1], options)
    defects = defects_db_finalize(db)

    # consistency: complexes have the composition of their constituents
    names = list(defects.defect_names)
    for k in range(defects.num_defects):
        if defects.defect_is_complex[k]:
            kA = names.index(defects.defect_constituents[k][0])
            kB = names.index(defects.defect_constituents[k][1])
            dm_AB = defects.cs_dm[defects.cs_indices_lo[k]]
            dm_A = defects.cs_dm[defects.cs_indices_lo[kA]]
            dm_B = defects.cs_dm[defects.cs_indices_lo[kB]]
            if np.any(dm_AB != dm_A + dm_B):
                warnings.warn(f'composition of {names[k]} is not that of {names[kA]} + {names[kB]}')

    if print_summary:
        print(f'\n{"chargestate":<28s} {"q":>4s} {"Eform(eV)":>10s} source')
        for k in range(defects.num_cs):
            flag = '  <-- PLACEHOLDER' if defects.cs_is_placeholder[k] else ''
            print(f'{defects.cs_names[k]:<28s} {int(defects.cs_q[k]):+4d} {defects.cs_Eform[k]:10.4f} {defects.cs_source_names[k]}{flag}')
        print('\nTransition levels on the KROGER scale (eV above the 0 K VBM):')
        for k in range(defects.num_defects):
            index = np.arange(defects.cs_indices_lo[k], defects.cs_indices_hi[k] + 1)
            for m in range(index.size - 1):
                qa = defects.cs_q[index[m]]
                qb = defects.cs_q[index[m + 1]]
                level = (defects.cs_Eform[index[m + 1]] - defects.cs_Eform[index[m]]) / (qa - qb)
                print(f'  {names[k]:<22s} ({int(qa):+d}/{int(qb):+d}) = {level:7.3f}')
    return defects


def reaction_generation_parameters():
    """Parameters of the standard Ga2O3 reaction network (stored in rxns, nowhere else)."""
    return Struct(
        # s^-1, V_Ga relaxation and 'Eb_attempt': the attempt frequency of Kyrtsos et al. (2017),
        # Frodason et al. (2023) and Lee et al. (2024) (Frodason et al., APL Mater. 2023, use
        # 1e14 s^-1 from the Debye temperature 738 K for V_Ga-Sn_Ga dissociation, which the
        # database takes from detailed balance instead)
        nu0_attempt=1e13,
        # 5 A, of the order of the lattice constant: the capture radius of the trap-limited 2H
        # diffusion model of beta-Ga2O3 (Knausgard Hommedal et al., J. Appl. Phys. 135, 170902
        # (2024)).  With the Debye-Smoluchowski factor (coulomb_flag, eps_r = 10) V_Ga^3- + Sn_Ga^+
        # capture gets 33-38 A at 1050-1250 C; Frodason et al. (APL Mater. 2023) fitted 28-32 A
        r_capture_cm=0.5e-7,
        coulomb_flag=1,                   # Debye-Smoluchowski factor for charged pairs
        complex_dissociation_flag='DetailedBalance',   # or 'Eb_attempt' (not detailed balanced)
        frenkel_flag='On',
        B_rad=1e-11,                      # band-to-band coefficient (cm3/s) - placeholder
        # unrelaxed V_Ga -> split configuration (eV): generic value for a split configuration
        # without a computed barrier (literature_reaction_edits sets the Ga2O3 ones)
        relax_Ea=0.5,
        interband_k0=1e13,                # interband / intervalley transfer (s^-1)
        # self-trapped carriers, one entry per carrier (e-, h+, STH1, STH2; band entries ignored)
        polaron_nu0=1e13,                 # self-trapping attempt frequency (s^-1)
        polaron_E_trap=[np.nan, np.nan, 0.1, 0.1],     # self-trapping barrier (eV)
        polaron_sigma=[np.nan, np.nan, 1e-14, 1e-14])  # capture of opposite-sign band carriers (cm2)


# barriers of unrelaxed V_Ga -> split configuration (eV), nudged elastic band for V_Ga^3-
# (Frodason et al., PRB 107, 024109 (2023), Table I: V_Ga1 -> ib 0.43, V_Ga1 -> ic 0.34,
# V_Ga2 -> ia 0.66 eV; Lee et al. (2024), arXiv:2402.09354 Table S2: 0.48, 0.31 and, from
# V_Ga1, 0.40 eV);
# the same barrier for every charge state
RELAXATION_BARRIERS = {'V_{Ga1,ib}': 0.43, 'V_{Ga1,ic}': 0.34, 'V_{Ga2,ia}': 0.66}


def literature_reaction_edits(rl):
    """Reaction parameters from the literature that the generator does not set: the V_Ga
    relaxation barriers of RELAXATION_BARRIERS (one per split configuration)."""
    for split_name, barrier in RELAXATION_BARRIERS.items():
        pattern = r'^relaxation: .* -> ' + re.escape(split_name) + r'\^'
        found = rxns_find(rl, pattern)
        if not found:
            warnings.warn(f'literature_reaction_edits: no relaxation reaction into {split_name}')
        for k in found:
            rl.E_activation[k] = barrier
    return rl


def build_reactions(defects=None, defects_file=DEFECT_DATABASE, generation_parameters=None, edit=None, print_table=False):
    """The reaction database of KROGER.D3RP1D for beta-Ga2O3 (MATLAB: D3RP_Ga2O3_Build_Reactions.m).

    1) generates the standard network for every defect (SRH capture/emission,
       band-to-band, STH trapping/recombination, V_Ga relaxation, complex
       formation, Frenkel pairs) and applies the literature values of
       literature_reaction_edits; 2) edit(rl) (optional) curates the list
       (rxns_find, change sigma/E_activation, freeze, close, rxns_add); 3)
       checks charge/atom balance (rxns_finalize).  Save the result with
       pykroger.save_json.
    """
    if defects is None:
        defects = defects_db_load(defects_file)
    conditions = physical_constants()
    set_material_conditions(conditions)
    set_thermo_conditions(conditions)
    set_kinetic_conditions(conditions)
    if generation_parameters is None:
        generation_parameters = reaction_generation_parameters()
    rl = rxns_generate(defects, conditions, generation_parameters)
    print(f'Generated {len(rl.name)} reactions')
    rl = literature_reaction_edits(rl)
    if edit is not None:
        rl = edit(rl)
    rxns = rxns_finalize(rl, defects, conditions, defects_file.replace('.json', '.mat'))
    if print_table:
        rxns_print(rxns, defects, conditions)
    return rxns


# Velocity saturation of the carriers in beta-Ga2O3 (d3rp.velocity_saturation;
# not applied by default: a problem gives carrier_vsat_cm_s and
# carrier_vsat_beta, e.g. from velocity_saturation below).
#   Electrons: Ghosh and Singisetti, J. Appl. Phys. 122, 035702 (2017),
#   doi:10.1063/1.4986174 (ab initio velocity-field curves): peak drift
#   velocity ~2e7 cm/s near 200 kV/cm, Barnes-model saturation velocity
#   1e7 cm/s along x and z (1.5e7 cm/s along y).  v_sat = 1e7 cm/s here.
#   No Caughey-Thomas exponent is published for beta-Ga2O3: beta = 2 is a
#   PLACEHOLDER (the common value for electrons in Si).
#   Holes and self-trapped holes: no published saturation velocity (holes
#   self-trap within ps); v_sat = 1e6 cm/s and beta = 1 are PLACEHOLDERS.
GA2O3_VELOCITY_SATURATION = {
    'e^{-}': (1e7, 2.0),          # v_sat from doi:10.1063/1.4986174; beta placeholder
    'h^{+}': (1e6, 1.0),          # placeholder
    'STH': (1e6, 1.0),            # placeholder, every self-trapped hole STH_{k}^{+1}
}


def velocity_saturation(carrier_names):
    """carrier_vsat_cm_s and carrier_vsat_beta of beta-Ga2O3 for the carriers
    carrier_names (see GA2O3_VELOCITY_SATURATION for sources and placeholders);
    NaN for a carrier with no entry."""
    vsat = np.full(len(carrier_names), np.nan)
    beta = np.full(len(carrier_names), np.nan)
    for k, name in enumerate(carrier_names):
        key = 'STH' if name.startswith('STH') else name
        if key in GA2O3_VELOCITY_SATURATION:
            vsat[k], beta[k] = GA2O3_VELOCITY_SATURATION[key]
    return vsat, beta
