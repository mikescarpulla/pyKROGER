"""Defect and reaction databases of the Ag_TID_sim problem.

A beta-Ga2O3 Schottky diode struck by a heavy ion (Ag_TID_sim_problem.json).
The databases are a simplified copy of the beta-Ga2O3 D3RP databases with only

- the band electrons e^{-} and holes h^{+} and the self-trapped hole
  STH_{1}^{+1} (on O1 sites, 0.4 eV above Ev) of the Ga2O3 carrier list
  (pykroger.d3rp.ga2o3.set_material_conditions; STH_{2} is dropped), and
- one anonymous donor-like defect D_{mid} (+1/0) with its level at midgap at
  300 K, immobile, made of the fictitious element X (one X per defect, on the
  generic interstitial site 'i'), so that its total is set through the fixed
  total of X.  The absolute formation energy of D_{mid} does not matter
  because that total is fixed.

The reactions are those the Ga2O3 reaction builder generates for these
species, with the same parameters except where noted: SRH capture and
emission of e^{-} and h^{+} by D_{mid} (placeholder cross sections of
rxns_default_sigma: 1e-14 cm2 for e^{-} on D^{+1}, 1e-15 cm2 for h^{+} on
D^{0}), band-to-band recombination (B = 1e-11 cm3/s, placeholder),
self-trapping h^{+} -> STH_{1}^{+1} with kf = 1e12 s^-1 at any T (no barrier;
the Ga2O3 database has 1e13*exp(-0.1 eV/kBT)), and STH_{1}^{+1} + e^{-} -> 0
with a capture cross section of 1e-18 cm2 (the Ga2O3 database has 1e-14
cm2).  Every reverse rate follows from detailed balance.

Writes Ag_TID_sim_defects.json and Ag_TID_sim_rxns.json in this folder.
MATLAB twin: KROGER/problems/Ag_TID_sim/Ag_TID_sim_build_databases.m
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src'))

from pykroger.constants import physical_constants  # noqa: E402
from pykroger.d3rp.ga2o3 import set_material_conditions  # noqa: E402
from pykroger.defects_db import defects_db_load  # noqa: E402
from pykroger.io import save_defects, save_rxns  # noqa: E402
from pykroger.kinetics.diffusion import kinetic_band_params  # noqa: E402
from pykroger.kinetics.rxns import rxns_finalize, rxns_generate, rxns_print  # noqa: E402
from pykroger.struct import Struct  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DEFECTS_FILE = os.path.join(HERE, 'Ag_TID_sim_defects.json')
RXNS_FILE = os.path.join(HERE, 'Ag_TID_sim_rxns.json')

KEPT_CARRIERS = [0, 1, 2]                 # e-, h+, STH1
SITE_INTERSTITIAL = 8                     # generic interstitial site 'i' (0-based)
LEVEL_TEMPERATURE_K = 300.0
EFORM_NEUTRAL_EV = 3.0


def material_conditions():
    """beta-Ga2O3 material conditions with the carriers e-, h+ and STH1 only."""
    conditions = physical_constants()
    set_material_conditions(conditions)
    for name in ('carrier_names', 'carrier_kind', 'carrier_band_ref'):
        conditions[name] = [conditions[name][k] for k in KEPT_CARRIERS]
    for name in ('carrier_q', 'carrier_dE', 'carrier_N_ratio', 'carrier_site_index', 'carrier_degen',
                 'carrier_mstar_th', 'carrier_mu300', 'carrier_mu_Texp', 'carrier_hop_D0', 'carrier_hop_Em'):
        conditions[name] = np.asarray(conditions[name], dtype=float)[KEPT_CARRIERS]
    conditions.kinetic_defect_list = []
    conditions.mediated_diffusion_flag = 'Off'
    conditions.diffusion_anisotropy_flag = 'Off'
    conditions.T_anneal = 300.0
    return conditions


def build_defects(conditions):
    """The defect database: D_{mid} (+1/0 at midgap at 300 K, immobile, element X)."""
    bands = kinetic_band_params(LEVEL_TEMPERATURE_K, conditions)
    donor_level = 0.5 * (bands.Ec + bands.Ev)
    num_each_site = np.zeros(len(conditions.num_sites))
    num_each_site[SITE_INTERSTITIAL] = 1
    source = Struct()
    source.element_names = ['Ga', 'O', 'X']
    source.defect_names = ['D_{mid}']
    source.cs_names = ['D_{mid}^{+1}', 'D_{mid}^{0}']
    source.cs_q = [1.0, 0.0]
    source.cs_Eform = [EFORM_NEUTRAL_EV - donor_level, EFORM_NEUTRAL_EV]
    source.cs_dm = [[0, 0, 1], [0, 0, 1]]
    source.cs_num_each_site = [num_each_site.tolist(), num_each_site.tolist()]
    source.cs_indices_lo = [0]
    source.cs_indices_hi = [1]
    source.cs_degen_factor_elec = [1, 1]
    source.cs_degen_factor_config = [1, 1]
    source.cs_Do = [0.0, 0.0]
    source.cs_Emigration = [0.0, 0.0]
    defects = defects_db_load(source)
    num_sites = np.asarray(conditions.num_sites, dtype=float)
    with np.errstate(divide='ignore'):
        site_ratio = np.sort(num_sites[None, :] / np.asarray(defects.cs_num_each_site, dtype=float), axis=1)
    defects.cs_site_prefactor = site_ratio[:, 0]
    defects.cs_tot_prefactor = (np.asarray(defects.cs_degen_factor_config) * np.asarray(defects.cs_degen_factor_elec)
                                * defects.cs_site_prefactor)
    print(f'D_{{mid}} (+1/0) level: {donor_level:.4f} eV on the absolute scale, '
          f'Ec - {bands.Ec - donor_level:.4f} eV, Ev + {donor_level - bands.Ev:.4f} eV at {LEVEL_TEMPERATURE_K:g} K')
    return defects


def generation_parameters():
    """Parameters of pykroger.d3rp.ga2o3.reaction_generation_parameters, with the changes above."""
    return Struct(
        nu0_attempt=1e13,
        r_capture_cm=0.5e-7,
        coulomb_flag=1,
        complex_dissociation_flag='DetailedBalance',
        frenkel_flag='On',
        B_rad=1e-11,                          # band-to-band coefficient (cm3/s) - placeholder
        relax_Ea=0.5,
        interband_k0=1e13,
        polaron_nu0=1e12,                     # self-trapping rate of a band hole (s^-1)
        polaron_E_trap=[np.nan, np.nan, 0.0],  # no self-trapping barrier: kf = 1e12 s^-1
        polaron_sigma=[np.nan, np.nan, 1e-18])  # STH1 + e- capture cross section (cm2)


def main():
    conditions = material_conditions()
    defects = build_defects(conditions)
    rl = rxns_generate(defects, conditions, generation_parameters())
    print(f'Generated {len(rl.name)} reactions')
    # USER EDITS (change parameters, freeze or close reactions, add reactions)
    rxns = rxns_finalize(rl, defects, conditions, 'Ag_TID_sim_defects.mat')
    rxns_print(rxns, defects, conditions)
    save_defects(DEFECTS_FILE, defects, 'Ag_TID_sim defect database (Ag_TID_sim_build_databases.m)')
    save_rxns(RXNS_FILE, rxns, 'Ag_TID_sim reaction database (Ag_TID_sim_build_databases.m)')
    print(f'\nSaved {defects.num_cs} chargestates to {DEFECTS_FILE} and {rxns.num_rxns} reactions to {RXNS_FILE}')


if __name__ == '__main__':
    main()
