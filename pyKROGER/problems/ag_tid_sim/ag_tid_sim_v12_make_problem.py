"""Writes version 12 of the Ag_TID_sim problem (Ag_TID_sim_v12_problem.json).

Made from version 11 (Ag_TID_sim_v11_problem.json, ag_tid_sim_v11_make_problem.py)
with these changes and nothing else:

- the beam makes Frenkel pairs: Ga_{i}^{+3} (mobile, only this charge state)
  and V_{Ga}^{-3} (only this charge state), 1e15 cm^-3 of each over the
  1000 s exposure (1e12 cm^-3 s^-1), from 10 nm below the Schottky contact to
  the back of the 9 um, added in 10 equal parts at the start of ten 100 s
  beam-on stages.  Migration along [001] (the diodes are (001) wafers):
  Ga_i^3+ 0.80 eV, V_Ga^3- 0.97 eV (Y. K. Frodason, J. B. Varley,
  K. M. H. Johansen, L. Vines, C. G. Van de Walle, Phys. Rev. B 107, 024109
  (2023), doi:10.1103/PhysRevB.107.024109); D0 3.2e-3 cm2/s (Ga_i) and
  3.0e-3 cm2/s (V_Ga) (J. Lee, M. A. Scarpulla, E. Ertekin, Phys. Rev.
  Mater. 8, 054603 (2024), doi:10.1103/PhysRevMaterials.8.054603).  Their
  formation energies (Ga_i^3+ -9 + 3 E_F, V_Ga^3- 17 - 3 E_F eV, with the
  Ga chemical potential 0) only make their equilibrium densities negligible
  before the beam.  Neither exchanges Ga with the ambient (no Ga chemical
  potential at the faces), so Ga leaves the bulk only through the interface
  reaction below.
- an interface at the Schottky contact (conditions.interfaces; Mike, Dec 15:
  "the beam induced Ga interstitials reaching the shottky contact becomes
  Dit states via interface reaction and the ga_i are annihilated").  Its
  sites Dit_site (1e14 cm^-2, far more than the Ga that can arrive) hold
  the Ga-made interface states Ga_{Dit}, donor-like (+1/0) at Ec - 0.80 eV:
    Ga_{i}^{+3}@face + 2 e^{-}@metal + Dit_site@sheet -> Ga_{Dit}^{+1}@sheet
        (velocity 1 cm/s, irreversible: every Ga_i reaching the contact
        is taken; the Ga_i drift is about 1e-8 cm/s, so the drift sets the rate)
    Ga_{Dit}^{+1}@sheet + e^{-}@face -> Ga_{Dit}^{0}@sheet   (SRH, sigma 1e-15 cm2, attractive)
    Ga_{Dit}^{0}@sheet + h^{+}@face -> Ga_{Dit}^{+1}@sheet   (SRH, sigma 1e-15 cm2, neutral)
    Ga_{Dit}^{+1}@sheet + e^{-}@metal -> Ga_{Dit}^{0}@sheet  (exchange with the metal, 1e6 s^-1)
  (the last three by detailed balance).  Each balances in Ga, charge and
  interface sites (the problem checker refuses any that does not).  The
  contact has no interfacial layer (as in v11), so the Dit charge does not
  move the barrier: Poisson's row at the contact node is the Schottky
  boundary condition.  The interface is on from the beam-on stages.
- stages: (1) the steady state under the beam at -100 V without the
  damage (as v11 stage 1); (2-11) ten 100 s beam-on stages at -100 V, each
  adding 1e14 cm^-3 of Ga_i^3+ and V_Ga^3-; (12) beam off at -100 V to 1e4 s
  (t = 0 of the measurement at shutter close).

Option (off by default, so v12 and v13 are unchanged): build(...,
gallium_interstitial_charges=(3, 2, 1)) gives Ga_i its other two charge
states, Ga_i^2+ and Ga_i^+1, immobile, at the levels of Varley's database
(Ga2O3_Varley_all_defects_new_092724.json, defect Ga_{i}): (3+/2+) 4.38 eV and
(2+/+) 3.97 eV above the VBM, with electron capture (attractive, 1e-15 cm2)
and hole capture (repulsive, 1e-18 cm2) between them by detailed balance
(Mike, Dec 15: 1e-15 cm2 attractive or neutral, 1e-18 cm2 repulsive).

Run with ag_tid_sim_v12_run.py, or with KROGER (problems/Ag_TID_sim/
Ag_TID_sim_v12_run.m, the same files).
MATLAB twin: KROGER/problems/Ag_TID_sim/Ag_TID_sim_v12_make_problem.m
"""

import copy
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src'))

from pykroger.d3rp.problem import load_problem, problem_conditions, save_problem  # noqa: E402
from pykroger.kinetics.diffusion import kinetic_band_params  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

# the changes from version 11
FRENKEL_DENSITY_CM3 = 1e15        # each of Ga_i^3+ and V_Ga^3- over the exposure
BEAM_ON_S = 1000.0
BEAM_PARTS = 10
DAMAGE_FROM_UM = 0.01             # as the carriers of v7-v9: not in the first 10 nm
DAMAGE_TO_UM = 9.0
GALLIUM_INTERSTITIAL = dict(name='Ga_{i}^{+3}', defect='Ga_{i}', q=3, Eform=-9.0, dm=1, site=8, D0=3.2e-3, Em=0.80)
GALLIUM_VACANCY = dict(name='V_{Ga}^{-3}', defect='V_{Ga}', q=-3, Eform=17.0, dm=-1, site=0, D0=3.0e-3, Em=0.97)
# Optional lower charge states of Ga_i (add_frenkel_defects(..., gallium_interstitial_charges=(3, 2, 1))).
# Their levels are Varley's (Ga2O3_Varley_all_defects_new_092724.json, defect Ga_{i}: formation energies at
# E_F = VBM of -7.40 (3+), -3.02 (2+) and 0.95 (+1) eV, so (3+/2+) is 4.38 eV and (2+/+) 3.97 eV above the VBM).
# The 3+ formation energy here stays -9.0 eV (see above), so the others keep those two levels:
# Eform(2+) = -9.0 + 4.38, Eform(+1) = Eform(2+) + 3.97.  Only Ga_i^3+ migrates (Mike, Dec 14: "mobile Ga_i
# only in 3+ state"); 2+ and +1 are immobile (D0 0).
GALLIUM_INTERSTITIAL_LEVELS_EV = {2: 4.38, 1: 3.97}   # (q+1/q) above the VBM, Varley 092724
GALLIUM_INTERSTITIAL_LOWER = {
    2: dict(name='Ga_{i}^{+2}', defect='Ga_{i}', q=2, Eform=-9.0 + 4.38, dm=1, site=8, D0=0.0, Em=0.80),
    1: dict(name='Ga_{i}^{+1}', defect='Ga_{i}', q=1, Eform=-9.0 + 4.38 + 3.97, dm=1, site=8, D0=0.0, Em=0.80)}
# Capture cross sections (Mike, Dec 15): 1e-15 cm2 when the defect is neutral or attracts the carrier,
# 1e-18 cm2 when it repels it.  Ga_i is positive in all three states, so electron capture is attractive and
# hole capture repulsive.
ATTRACTIVE_SIGMA_CM2 = 1e-15
REPULSIVE_SIGMA_CM2 = 1e-18
DIT_DEPTH_EV = 0.80
DIT_SITES_CM2 = 1e14
GA_CAPTURE_VELOCITY_CM_S = 1.0
DIT_SIGMA_CM2 = 1e-15
METAL_EXCHANGE_S = 1e6
BIAS_V = -100.0


def add_frenkel_defects(source, gallium_interstitial_charges=(3,)):
    """The v11 defect database (KROGER JSON layout, 1-based) with Ga_i and V_Ga^3- appended.

    gallium_interstitial_charges: the charge states of Ga_i, (3,) (default, as v12 and v13) or (3, 2, 1)
    (adds the immobile Ga_i^2+ and Ga_i^+1 at Varley's levels, as one defect with Ga_i^3+)."""
    charges = tuple(int(q) for q in gallium_interstitial_charges)
    if charges not in ((3,), (3, 2, 1)):
        raise ValueError('add_frenkel_defects: gallium_interstitial_charges must be (3,) or (3, 2, 1)')
    out = copy.deepcopy(source)
    db = out['defects']
    element = db['element_names'].index('Ga')
    lo = [int(v) for v in np.atleast_1d(db['cs_indices_lo'])]
    hi = [int(v) for v in np.atleast_1d(db['cs_indices_hi'])]
    listed = lambda field: list(db[field]) if isinstance(db[field], list) else [db[field]]
    specs = [GALLIUM_INTERSTITIAL] + [GALLIUM_INTERSTITIAL_LOWER[q] for q in charges[1:]] + [GALLIUM_VACANCY]
    for spec in specs:
        n = len(db['cs_names']) + 1
        if db['defect_names'][-1] == spec['defect']:
            hi[-1] = n                      # a further charge state of the defect just added
        else:
            db['defect_names'].append(spec['defect'])
            lo.append(n)
            hi.append(n)
        db['cs_names'].append(spec['name'])
        db['cs_ID'].append(len(db['defect_names']))
        _append_state(db, spec, element)
    db['cs_indices_lo'] = lo
    db['cs_indices_hi'] = hi
    db['num_cs'] = len(db['cs_names'])
    db['num_defects'] = len(db['defect_names'])
    db['defect_is_complex'] = [False] * db['num_defects']
    db['defect_constituents'] = listed('defect_constituents') + [['', ''], ['', '']]
    db['defect_relax_parent'] = listed('defect_relax_parent') + ['', '']
    return out


def _append_state(db, spec, element):
    """Appends the per-charge-state fields of spec to the defect database db."""
    db['cs_q'].append(spec['q'])
    db['cs_Eform'].append(spec['Eform'])
    dm = [0] * len(db['element_names'])
    dm[element] = spec['dm']
    db['cs_dm'].append(dm)
    sites = [0] * len(db['cs_num_each_site'][0])
    sites[spec['site']] = 1
    db['cs_num_each_site'].append(sites)
    db['cs_degen_factor_elec'].append(1)
    db['cs_degen_factor_config'].append(1)
    db['cs_site_prefactor'].append(db['cs_site_prefactor'][0])
    db['cs_tot_prefactor'].append(db['cs_tot_prefactor'][0])
    db['cs_Do'].append(spec['D0'])
    db['cs_Emigration'].append(spec['Em'])
    db['cs_D_reference_direction'].append('')
    db['cs_D_axes_prefactor'].append([1, 1, 1])
    db['cs_D_axes_Eact'].append([0, 0, 0])
    db['cs_formation_vibrational_entropy'].append([])
    db['cs_diffusion_mediator_name'].append('')
    db['cs_is_placeholder'].append(False)


def add_gallium_interstitial_capture(source, defects):
    """The reaction database source (KROGER JSON layout) with electron and hole capture between the Ga_i charge
    states of defects (from add_frenkel_defects with gallium_interstitial_charges (3, 2, 1)): SRH, detailed balance,
    electron capture attractive (1e-15 cm2), hole capture repulsive (1e-18 cm2)."""
    out = copy.deepcopy(source)
    rx = out['rxns']
    names = list(defects['defects']['cs_names'])
    pairs = [('Ga_{i}^{+3}', 'Ga_{i}^{+2}'), ('Ga_{i}^{+2}', 'Ga_{i}^{+1}')]
    for upper, lower in pairs:
        a = names.index(upper) + 1
        b = names.index(lower) + 1
        for carrier, reactant, product, index, sigma, kind in (
                ('e', upper, lower, -1, ATTRACTIVE_SIGMA_CM2, 'attractive'),
                ('h', lower, upper, -2, REPULSIVE_SIGMA_CM2, 'repulsive')):
            carrier_name = 'e^{-}' if carrier == 'e' else 'h^{+}'
            rx['rxn_names'].append(f'SRH {carrier}: {reactant} + {carrier} -> {product}')
            rx['rxn_category'].append(f'SRH_{carrier}')
            rx['notes'].append(f'Ga_i charge states: sigma = {sigma:g} cm2 ({kind}; Mike, Dec 15)')
            rx['reactant_names'].append([reactant, carrier_name])
            rx['reactants'].append([a if reactant == upper else b, index])
            rx['r_stoich'].append([1, 1])
            rx['product_names'].append([product])
            rx['products'].append([b if product == lower else a])
            rx['p_stoich'].append([1])
            rx['rate_type'].append('SRH')
            rx['k0'].append('NaN')
            rx['sigma'].append(sigma)
            rx['capture_radius'].append('NaN')
            rx['coulomb_flag'].append(1)
            rx['E_activation'].append(0)
            rx['kb_mode'].append('DetailedBalance')
            rx['kb_k0'].append('NaN')
            rx['delta_G'].append('NaN')
            rx['open_rxns'].append(True)
            rx['frozen_rxns'].append(False)
    rx['num_rxns'] = len(rx['rxn_names'])
    return out


def dit_interface(Ec):
    """The Ga-made interface states at the Schottky contact (conditions.interfaces)."""
    level = Ec - DIT_DEPTH_EV
    return dict(
        name='Ga-made interface states', location='left', reservoir='metal',
        sites=[dict(name='Dit_site', density_cm2=DIT_SITES_CM2)],
        sheet_species=[dict(name='Ga_{Dit}^{+1}', charge=1, site='Dit_site', elements={'Ga': 1},
                            standard_energy_eV=0.0),
                       dict(name='Ga_{Dit}^{0}', charge=0, site='Dit_site', elements={'Ga': 1},
                            standard_energy_eV=level)],
        reactions=[dict(name='Ga_i taken at the contact',
                        reactant_names=['Ga_{i}^{+3}@face', 'e^{-}@metal', 'Dit_site@sheet'],
                        reactant_stoichiometry=[1, 2, 1], product_names=['Ga_{Dit}^{+1}@sheet'],
                        rate_type='velocity', k0=GA_CAPTURE_VELOCITY_CM_S, kb_mode='irreversible'),
                   dict(name='Dit electron capture', reactant_names=['Ga_{Dit}^{+1}@sheet', 'e^{-}@face'],
                        product_names=['Ga_{Dit}^{0}@sheet'], rate_type='SRH', k0=DIT_SIGMA_CM2),
                   dict(name='Dit hole capture', reactant_names=['Ga_{Dit}^{0}@sheet', 'h^{+}@face'],
                        product_names=['Ga_{Dit}^{+1}@sheet'], rate_type='SRH', k0=DIT_SIGMA_CM2),
                   dict(name='Dit exchange with the metal', reactant_names=['Ga_{Dit}^{+1}@sheet', 'e^{-}@metal'],
                        product_names=['Ga_{Dit}^{0}@sheet'], rate_type='arrhenius', k0=METAL_EXCHANGE_S)])


def damage_stages(problem, interface, label):
    """Stages 2-12 of v12 and v13: ten 100 s beam-on stages with the Frenkel pairs, then the beam off."""
    beam_on = problem.stages[0]
    common = dict(bias_times_s=0.0, bias_voltages_V=BIAS_V, bias_dV_max=beam_on.bias_dV_max,
                  bias_series_resistance_ohm=beam_on.bias_series_resistance_ohm)
    length = BEAM_ON_S / BEAM_PARTS
    part = FRENKEL_DENSITY_CM3 / BEAM_PARTS
    stages = []
    for k in range(BEAM_PARTS):
        times = np.concatenate([np.logspace(-9, np.log10(length), 25)[:-1], [length]])
        stages.append(dict(name=f'beam on at -100 V with damage, part {k + 1} of {BEAM_PARTS}',
                           output_times_s=times,
                           add_at_start=dict(species=[GALLIUM_INTERSTITIAL['name'], GALLIUM_VACANCY['name']],
                                             concentrations_cm3=[part, part], x_from_um=DAMAGE_FROM_UM,
                                             x_to_um=DAMAGE_TO_UM),
                           light_photon_flux_cm2_s=beam_on.light_photon_flux_cm2_s,
                           light_absorption_cm=beam_on.light_absorption_cm, light_side='left',
                           interfaces=[interface], **common))
    extra = np.array([5, 10, 15, 20, 45, 75, 90, 120, 150, 180, 240, 300, 420, 600, 750, 900, 1050, 1200, 1350, 1500,
                      1650, 1800, 2100, 2400, 2700, 3000, 3600, 4200, 4800, 5400, 6000, 7200, 1e4], dtype=float)
    times = np.unique(np.concatenate([np.logspace(-9, 0, 19)[:-1], extra]))
    stages.append(dict(name=f'beam off at -100 V ({label})', output_times_s=times, interfaces=[interface], **common))
    return stages


def build(version, interface_of, description, gallium_interstitial_charges=(3,)):
    problem, _folder = load_problem(os.path.join(HERE, 'Ag_TID_sim_v11_problem.json'))
    conditions = problem_conditions(problem, HERE)[0]
    bands = kinetic_band_params(conditions.T_anneal, conditions)
    name = f'Ag_TID_sim_{version}'
    with open(os.path.join(HERE, 'Ag_TID_sim_v11_defects.json')) as handle:
        defects = add_frenkel_defects(json.load(handle), gallium_interstitial_charges)
    states = ('' if len(gallium_interstitial_charges) == 1 else
              ', with the immobile Ga_{i}^{+2} and Ga_{i}^{+1} at Varley\'s levels')
    defects['description'] = (f'{name} defect database ({name.lower()}_make_problem.py): Ag_TID_sim_v11 with the '
                              f'Frenkel pair Ga_{{i}}^{{+3}} (mobile) and V_{{Ga}}^{{-3}} made by the beam{states}')
    with open(os.path.join(HERE, f'{name}_defects.json'), 'w') as handle:
        json.dump(defects, handle, indent=1)
    with open(os.path.join(HERE, 'Ag_TID_sim_v11_rxns.json')) as handle:
        rxns = json.load(handle)
    if len(gallium_interstitial_charges) > 1:
        rxns = add_gallium_interstitial_capture(rxns, defects)
    rxns['rxns']['defects_file'] = f'{name}_defects.json'
    rxns['description'] = (f'{name} reaction database: Ag_TID_sim_v11_rxns.json (no reactions of Ga_i or V_Ga)'
                           if len(gallium_interstitial_charges) == 1 else
                           f'{name} reaction database: Ag_TID_sim_v11_rxns.json with electron and hole capture '
                           'between the Ga_i charge states (no reactions of V_Ga)')
    with open(os.path.join(HERE, f'{name}_rxns.json'), 'w') as handle:
        json.dump(rxns, handle, indent=1)
    interface = interface_of(float(bands.Ec))
    problem.name = name
    problem.description = description
    problem.defects_file = f'{name}_defects.json'
    problem.rxns_file = f'{name}_rxns.json'
    problem.stages = [problem.stages[0]] + damage_stages(problem, interface, name)
    save_problem(os.path.join(HERE, f'{name}_problem.json'), problem)
    print(f'Ec at 300 K {bands.Ec:.4f} eV; saved {name}_problem.json, {name}_defects.json, {name}_rxns.json')


def main():
    build('v12', dit_interface,
          'Ag_TID_sim_v11 with Frenkel pairs made by the beam (1e15 cm^-3 of Ga_i^3+ and V_Ga^3- over 1000 s, '
          'migration along [001]) and an interface at the Schottky contact where every Ga_i^3+ that arrives becomes '
          'a donor-like interface state Ga_Dit (+1/0) at Ec - 0.80 eV (the Ga_i is taken); stage 1: beam-on steady '
          'state without damage; stages 2-11: 1000 s of beam with the damage; stage 12: beam off at -100 V to 1e4 s')


if __name__ == '__main__':
    main()
