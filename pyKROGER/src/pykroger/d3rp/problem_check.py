"""Pre-run problem checker of D3RP1D, D3RP1D_TD and run_problem.

MATLAB: D3RP/D3RP_problem_check.m, D3RP_problem_check_stages.m,
D3RP_problem_check_files.m, D3RP_problem_check_decide.m.

The checker is the first thing a run does.  It returns three lists:

errors    definite conflicts: the run stops with one message that lists every
          problem and how to fix it
warnings  possible conflicts: they are printed and the user is asked whether
          to go on; with the run option accept_warnings the run goes on
          without asking, and a run that cannot ask (no terminal) stops
notes     printed only (e.g. inputs the solver ignores)

With no errors and no warnings the run starts.  Each later step of the
self-consistent Schottky work adds the checks for what it adds.

Optional inputs read only here (material section of a problem):
band_gap_fit_T_range_K  [T_min, T_max] of the band-gap fit (Varshni or
                        EgRef); a temperature outside it is a warning
breakdown_field_V_cm    breakdown field of the material; an expected field
                        above it is a warning
Velocity saturation (d3rp.velocity_saturation): carrier_vsat_cm_s <= 0 or a
saturating carrier without carrier_vsat_beta >= 1 is an error; an expected
field that drives a carrier without saturation velocity faster than
SATURATION_DRIFT_WARNING_CM_S is a warning.
Series resistance (d3rp.series_resistance), D3RP1D_TD only: a missing or
negative bias_series_resistance_ohm, a device_area_cm2 <= 0 and the old
bias_series_resistance_ohm_cm2 are errors; a missing device_area_cm2 is a
note (1 cm2 is used).
Thermionic contact (d3rp.thermionic_contact), with
schottky_thermionic_emission_contact: a hand-given band-carrier velocity at a
Schottky contact, a localized carrier without an explicit one, a missing
schottky_ifl_eps_r or thermal mass are errors; a Richardson constant more than
RICHARDSON_MISMATCH_WARNING from 120.17 * m* of the electrons, or the switch
with no Schottky contact, is a warning.  Without the switch, hand-given band
velocities at a Schottky contact are a note.
Current step control (solver.current_step_control): a value other than true
or false, or a current_atol_A_cm2 that is not one positive number, is an
error.  Held tunneling floor (solver.tunneling_floor_hold): a value other than
true or false is an error; the switch on without schottky_tunneling_feedback
is a note (it does nothing).  Smooth tunneling exit
(schottky_tunneling_exit_spread): anything but one number of 0 or more is an
error; a positive value without schottky_tunneling_feedback is a note (it
does nothing).
Tunneling feedback (schottky_tunneling_feedback, d3rp.schottky_tunneling): a
value other than true or false, or the switch on without
schottky_tunneling_mass, schottky_ifl_eps_r and schottky_richardson_A_cm2K2
(each one positive number), without a Schottky barrier at the left contact
(EFs_ref Ec) or on the symmetric half wafer, is an error; on with no series
resistance (bias_series_resistance_ohm = 0) is a warning; on without the
thermionic contact is a note.
Trap-assisted tunneling (d3rp.trap_tunneling): a name in
schottky_trap_tunneling_reactions that is not a reaction of the rxns
database, or not an electron capture X + e -> X- (two reactants, one of
them e^{-}, one product), the reactions without schottky_tunneling_mass and
schottky_ifl_eps_r (each one positive number), without a Schottky barrier at
the left contact (EFs_ref Ec), on the symmetric half wafer, or with a depth
schottky_trap_tunneling_depth_nm <= 0 or a coupling
schottky_trap_tunneling_coupling < 0, is an error; a first cell coarser than
the depth / TRAP_TUNNELING_MIN_NODES is a warning.  A name in
trap_field_enhancement_reactions that is not a reaction, or not the capture
of a band carrier (two reactants, one of them e^{-} or h^{+}, one product),
or an electron reaction without trap_field_enhancement_mass_electron or
schottky_tunneling_mass, or a hole reaction without
trap_field_enhancement_mass_hole (positive), is an error.  The same holds for
trap_poole_frenkel_reactions (no mass needed); trap_poole_frenkel_eps_r that
is not one positive number is an error, and a reaction whose empty trap does
not attract the carrier (charge <= 0 for an electron, >= 0 for a hole) is a
warning.
Interface defects (conditions.interface_defects, d3rp.interface_states): an
entry with a location other than 'left', 'right' or a layer boundary 1..n-1, a kind
other than amphoteric, donor or acceptor, not exactly one of
sheet_density_cm2 and density_per_eV_cm2 (non-negative; per eV needs a
positive width), a donor or acceptor entry without center_below_Ec_eV, an
amphoteric entry at a layer boundary without neutral_level_below_Ec_eV (or at
a face without one and without a Schottky barrier there), a negative width,
bins that are not a positive whole number, levels outside the gap, capture
carriers that are not carriers or whose values are not one non-negative cross
section (band carriers) or coefficient (localized carriers) each, a metal
exchange rate away from a contact, an interfacial layer away from the left
contact, an
interfacial layer without a positive thickness and permittivity or without a
Schottky barrier at the left contact, differing interfacial layers, a run other
than D3RP1D_TD, surface growth or a free surface Fermi level is an error; a
field the entry does not know is a warning.
"""

import os
import sys

import numpy as np

from ..kinetics.diffusion import kinetic_band_params
from ..kinetics.frozen_processes import frozen_process_problems, frozen_process_settings, frozen_process_summary
from ..kinetics.rxns import rxns_reserved
from ..struct import Struct
from .interface_states import KINDS as INTERFACE_KINDS
from .series_resistance import DEVICE_AREA_MISSING, device_area, series_resistance_problems
from .thermionic_contact import thermionic_contact_on, thermionic_contact_problems

# limits of the warnings, in one place
CONTACT_CELL_MAX_NM = 0.2               # first cell at a Schottky contact whose leakage is computed
CONTACT_CELL_MAX_DEBYE_FRACTION = 0.1   # ... and at most this fraction of the Debye length there
SITE_DENSITY_FRACTION = 0.9             # densities within 10 % of a site density
SATURATION_DRIFT_WARNING_CM_S = 1e6     # low-field drift mu0*E above which a carrier needs a saturation velocity

_PER_CARRIER_FIELDS = ('carrier_kind', 'carrier_q', 'carrier_band_ref', 'carrier_dE', 'carrier_N_ratio',
                       'carrier_site_index', 'carrier_degen', 'carrier_mstar_th', 'carrier_mu300', 'carrier_mu_Texp',
                       'carrier_hop_D0', 'carrier_hop_Em', 'carrier_vsat_cm_s', 'carrier_vsat_beta')


def new_report():
    """An empty checker report (errors, warnings, notes)."""
    return Struct(errors=[], warnings=[], notes=[])


def _values(value):
    """A numeric input as a flat float array (text and None give an empty array)."""
    if value is None or isinstance(value, str):
        return np.zeros(0)
    try:
        return np.atleast_1d(np.asarray(value, dtype=float)).ravel()
    except (TypeError, ValueError):
        return np.zeros(0)


def _present(conditions, field):
    value = conditions.get(field, None)
    if value is None:
        return False
    if isinstance(value, (list, tuple, np.ndarray)) and len(value) == 0:
        return False
    return True


def _layers(conditions):
    layers = conditions.get('layers', None)
    if layers is None or len(layers) == 0:
        return []
    return list(layers)


def _thickness_um(conditions):
    layers = _layers(conditions)
    if layers:
        return float(sum(float(layer.get('thickness_um', 0.0)) for layer in layers))
    if _present(conditions, 'thickness_um'):
        return float(_values(conditions.thickness_um)[0])
    return np.nan


def _reference(conditions, side):
    reference = conditions.get('EFs_ref', None)
    if reference is None:
        return ''
    if isinstance(reference, str):
        return reference
    reference = list(reference)
    if len(reference) != 2:
        return ''
    return reference[0] if side == 'left' else reference[1]


def _face_net_doping(conditions, side):
    """|N_D - N_A| of the layer at a face (cm^-3); NaN without layers."""
    layers = _layers(conditions)
    if not layers:
        return np.nan
    layer = layers[0] if side == 'left' else layers[-1]
    donors = float(layer.get('donor_density_cm3', 0.0) or 0.0)
    acceptors = float(layer.get('acceptor_density_cm3', 0.0) or 0.0)
    return abs(donors - acceptors)


def _bias_voltages(conditions):
    """Source voltages of the bias table (empty with a bias function or no bias)."""
    if 'bias_function' in conditions:
        offset = float(conditions.get('bias_sine_offset_V', 0.0))
        amplitude = abs(float(conditions.get('bias_sine_amplitude_V', 0.0)))
        return np.array([offset - amplitude, offset + amplitude])
    return _values(conditions.get('bias_voltages_V', None))


def expected_field_V_cm(conditions, side='left'):
    """Rough largest field (V/cm) to expect in a run: the larger of |V|/thickness
    and, at a Schottky face (EFs_ref 'Ec') of a doped layer, the field of a
    depletion layer sqrt(2 q N (phi_B + |V|) / eps)."""
    voltages = _bias_voltages(conditions)
    largest_V = float(np.max(np.abs(voltages))) if voltages.size else 0.0
    thickness_cm = _thickness_um(conditions) * 1e-4
    field = largest_V / thickness_cm if thickness_cm > 0 else 0.0
    is_schottky = _reference(conditions, side) == 'Ec'
    doping = _face_net_doping(conditions, side)
    barrier = _values(conditions.get(f'EFs_{side}_eV', None))
    has_depletion = is_schottky and np.isfinite(doping) and doping > 0 and barrier.size == 1 and 'eps_r' in conditions
    if has_depletion:
        epsilon = float(conditions.eps_r) * conditions.eps0
        depletion_field = np.sqrt(2 * conditions.q * doping * (max(barrier[0], 0.0) + largest_V) / epsilon)
        field = max(field, depletion_field)
    return field


def _carrier_names(conditions):
    """The carrier names (conditions.carrier_names, else the defaults)."""
    names = conditions.get('carrier_names', None)
    if names is None:
        return rxns_reserved(conditions)
    return [names] if isinstance(names, str) else list(names)


def _check_required(conditions, solver, report):
    errors = report.errors
    if not _present(conditions, 'T_anneal'):
        errors.append('the temperature conditions.T_anneal (K) is missing: set it in the material section')
    elif np.size(conditions.T_anneal) != 1:
        errors.append('conditions.T_anneal of a run is one temperature (K); a temperature history goes in a stage of '
                      'a problem, as T_anneal with T_anneal_times_s (d3rp.temperature_ramp)')
    from .self_heating import FIELDS as SELF_HEATING_FIELDS
    given = [field for field in SELF_HEATING_FIELDS if _present(conditions, field)]
    if given:
        errors.append(f'{given[0]}: self-heating runs in a stage of a problem (run_problem, d3rp.self_heating), '
                      'where the wafer temperature is updated between pieces of the run; a single run is at one '
                      'temperature')
    if not _layers(conditions) and not _present(conditions, 'thickness_um'):
        errors.append('the wafer thickness is missing: set conditions.thickness_um (um) or give conditions.layers')
    for field, unit in (('mesh_h0_nm', 'nm'), ('mesh_ratio', ''), ('mesh_hmax_um', 'um')):
        if not _present(conditions, field):
            errors.append(f'the mesh control conditions.{field} is missing: set it in the mesh section'
                          + (f' ({unit})' if unit else ''))
    if not _present(conditions, 't_out'):
        errors.append('the output times conditions.t_out (s) are missing (output_times_s of a problem stage)')
    if solver == 'D3RP1D_TD':
        has_table = _present(conditions, 'bias_times_s') and _present(conditions, 'bias_voltages_V')
        if not has_table and 'bias_function' not in conditions:
            errors.append('the bias is missing: give bias_times_s and bias_voltages_V (or bias_function) in the stage')
        errors.extend(series_resistance_problems(conditions))
        if not device_area(conditions)[1]:
            report.notes.append(DEVICE_AREA_MISSING)
    for side in ('left', 'right'):
        if _reference(conditions, side) == 'Ec' and not _present(conditions, f'EFs_{side}_eV'):
            errors.append(f'the {side} contact is a Schottky contact (EFs_ref Ec) but its barrier height '
                          f'conditions.EFs_{side}_eV (eV, E_c - E_F at the contact) is missing')


def _check_lengths(conditions, defects, report):
    errors = report.errors
    carriers = _carrier_names(conditions)
    num_carriers = len(carriers)
    for field in _PER_CARRIER_FIELDS:
        if field not in conditions:
            continue
        value = conditions[field]
        count = 1 if isinstance(value, str) else len(np.atleast_1d(np.asarray(value, dtype=object)).ravel())
        if count != num_carriers:
            errors.append(f'conditions.{field} has {count} entries but carrier_names has {num_carriers}: '
                          'give one entry per carrier, in the order of carrier_names')
    for side in ('left', 'right'):
        field = f'carrier_surface_velocity_{side}_cm_s'
        if field in conditions:
            count = _values(conditions[field]).size
            if count not in (1, num_carriers):
                errors.append(f'conditions.{field} has {count} entries: give one per carrier ({num_carriers}) '
                              'or one for all')
    names = list(conditions.get('fixed_element_names', []) or [])
    if isinstance(conditions.get('fixed_element_names', None), str):
        names = [conditions.fixed_element_names]
    concs = _values(conditions.get('fixed_element_concs', None))
    if 'fixed_element_concs' in conditions and concs.size != len(names):
        errors.append(f'conditions.fixed_element_concs has {concs.size} entries but fixed_element_names has '
                      f'{len(names)}: give one total per element')
    for k, layer in enumerate(_layers(conditions)):
        totals = layer.get('fixed_element_concs', None)
        if totals is not None and _values(totals).size not in (0, len(names)):
            errors.append(f'conditions.layers({k + 1}).fixed_element_concs has {_values(totals).size} entries but '
                          f'fixed_element_names has {len(names)}: give one total per element')
    if defects is not None and 'init_mu' in conditions:
        count = _values(conditions.init_mu).size
        if count != int(defects.num_elements):
            errors.append(f'conditions.init_mu has {count} entries but the defect database has '
                          f'{int(defects.num_elements)} elements: give one chemical potential per element (NaN or '
                          '-Inf for an absent element)')


def _check_signs(conditions, rxns, report):
    errors = report.errors
    checks = (('thickness_um', 'the wafer thickness', True), ('mesh_h0_nm', 'the first mesh spacing', True),
              ('mesh_hmax_um', 'the largest mesh spacing', True), ('carrier_mu300', 'a carrier mobility', False),
              ('carrier_hop_D0', 'a hopping prefactor', False), ('num_sites', 'a site density', False),
              ('fixed_element_concs', 'an element total', False), ('surface_velocity_cm_s',
                                                                  'the surface exchange velocity', False),
              ('carrier_surface_velocity_left_cm_s', 'a left contact velocity', False),
              ('carrier_surface_velocity_right_cm_s', 'a right contact velocity', False),
              ('t_out', 'an output time', False), ('bias_times_s', 'a bias time', False),
              ('light_times_s', 'a light time', False), ('light_photon_flux_cm2_s', 'the photon flux', False),
              ('bias_dV_max', 'the largest voltage step', True), ('bias_dt_max_s', 'the largest time step', True),
              ('T_anneal', 'the temperature', True))
    for field, meaning, positive in checks:
        values = _values(conditions.get(field, None))
        values = values[~np.isnan(values)]
        bad = np.any(values <= 0) if positive else np.any(values < 0)
        if bad:
            limit = 'positive' if positive else 'zero or positive'
            errors.append(f'conditions.{field} ({meaning}) must be {limit}')
    if 'mesh_ratio' in conditions and np.any(_values(conditions.mesh_ratio) < 1):
        errors.append('conditions.mesh_ratio is below 1: the mesh grows away from the faces, so give a ratio >= 1 '
                      '(e.g. 1.1)')
    for k, layer in enumerate(_layers(conditions)):
        if float(layer.get('thickness_um', 0.0)) <= 0:
            errors.append(f'conditions.layers({k + 1}).thickness_um must be positive')
        for field in ('donor_density_cm3', 'acceptor_density_cm3', 'fixed_element_concs'):
            if np.any(_values(layer.get(field, None)) < 0):
                errors.append(f'conditions.layers({k + 1}).{field} must be zero or positive')
    if rxns is not None:
        for field, meaning in (('sigma', 'capture cross section'), ('capture_radius', 'capture radius'),
                               ('k0', 'rate prefactor')):
            values = _values(rxns.get(field, None))
            bad = np.flatnonzero(values < 0)
            if bad.size:
                names = ', '.join(str(rxns.rxn_names[r]) for r in bad[:5])
                errors.append(f'the rxns database has a negative {meaning} ({field}) in reaction(s) {names}: '
                              'give a positive value or NaN when unused')


def _check_order(conditions, report):
    errors = report.errors
    times = _values(conditions.get('t_out', None))
    if times.size > 1 and np.any(np.diff(times) <= 0):
        errors.append('the output times t_out (output_times_s of a stage) must increase')
    for field in ('bias_times_s', 'light_times_s'):
        times = _values(conditions.get(field, None))
        if times.size > 1 and np.any(np.diff(times) < 0):
            errors.append(f'conditions.{field} must not decrease (a time listed twice is a step)')
    if 'bias_times_s' in conditions and 'bias_voltages_V' in conditions:
        if _values(conditions.bias_times_s).size != _values(conditions.bias_voltages_V).size:
            errors.append('bias_times_s and bias_voltages_V need the same length (one voltage per time)')
    if 'light_times_s' in conditions and 'light_factors' in conditions:
        if _values(conditions.light_times_s).size != _values(conditions.light_factors).size:
            errors.append('light_times_s and light_factors need the same length (one factor per time)')
    h0 = _values(conditions.get('mesh_h0_nm', None))
    hmax = _values(conditions.get('mesh_hmax_um', None))
    if h0.size == 1 and hmax.size == 1 and h0[0] > 1e3 * hmax[0]:
        errors.append(f'the first mesh spacing mesh_h0_nm ({h0[0]:g} nm) is larger than the largest spacing '
                      f'mesh_hmax_um ({hmax[0]:g} um = {1e3 * hmax[0]:g} nm): make mesh_h0_nm <= 1000*mesh_hmax_um')


def _check_names(conditions, defects, report):
    if defects is None:
        return
    errors = report.errors
    carriers = _carrier_names(conditions)
    species = list(defects.cs_names) + carriers
    for name in conditions.get('frozen_species_names', []) or []:
        if name not in species:
            errors.append(f'frozen_species_names: {name} is not a species of the defect database or a carrier')
    defect_names = list(defects.defect_names) + list(defects.cs_names)
    for name in conditions.get('kinetic_defect_list', []) or []:
        if name not in defect_names:
            errors.append(f'kinetic_defect_list: {name} is not a defect of the defect database')
    fixed = conditions.get('fixed_element_names', []) or []
    if isinstance(fixed, str):
        fixed = [fixed]
    for name in fixed:
        if name not in list(defects.element_names):
            errors.append(f'fixed_element_names: {name} is not an element of the defect database '
                          f'({", ".join(defects.element_names)})')


def _band_gap_eV(conditions):
    if not _present(conditions, 'T_anneal'):
        return np.nan
    try:
        return float(kinetic_band_params(float(_values(conditions.T_anneal)[0]), conditions).Eg)
    except (AttributeError, KeyError, TypeError):
        return np.nan


def _contact_band_gap_eV(conditions, side, band_gap):
    """Band gap at the contact of side: the material gap, or with layer bands
    (conditions.layers band_gap_eV) the gap of the layer at that face, shifted
    by the temperature dependence of the material gap."""
    try:
        from .layer_bands import layer_band_inputs
        inputs = layer_band_inputs(conditions)
    except (ValueError, KeyError, AttributeError, TypeError):
        return np.nan      # the layers are wrong: the run reports why
    if inputs is None or not np.isfinite(band_gap):
        return band_gap
    face = inputs.band_gap_eV[0, 0] if side == 'left' else inputs.band_gap_eV[-1, 1]
    return float(band_gap + face - inputs.material.band_gap_eV)


def _check_contacts(conditions, report):
    material_gap = _band_gap_eV(conditions)
    for side in ('left', 'right'):
        band_gap = _contact_band_gap_eV(conditions, side, material_gap)
        if _reference(conditions, side) != 'Ec':
            continue
        barrier = _values(conditions.get(f'EFs_{side}_eV', None))
        if barrier.size != 1:
            continue
        if barrier[0] < 0 or (np.isfinite(band_gap) and barrier[0] > band_gap):
            report.errors.append(f'the Schottky barrier of the {side} contact, EFs_{side}_eV = {barrier[0]:g} eV, is '
                                 f'outside 0 .. E_g ({band_gap:.3f} eV at T_anneal): give E_c - E_F at the contact')


def _check_thermionic_contact(conditions, report):
    errors, warnings, notes = thermionic_contact_problems(conditions)
    report.errors.extend(errors)
    report.warnings.extend(warnings)
    report.notes.extend(notes)


def _check_image_potential(conditions, report):
    from .image_potential import image_potential_problems
    errors, warnings, notes = image_potential_problems(conditions)
    report.errors.extend(errors)
    report.warnings.extend(warnings)
    report.notes.extend(notes)


def _check_current_step_control(conditions, report):
    solver = conditions.get('solver', None)
    if solver is None:
        return
    for field in ('current_step_control', 'tunneling_floor_hold'):
        switch = solver.get(field, None)
        if switch is not None:
            value = np.asarray(switch).ravel()
            if value.size != 1 or not (isinstance(value[0], (bool, np.bool_)) or value[0] in (0, 1)):
                report.errors.append(f'conditions.solver.{field} must be true or false')
            elif field == 'tunneling_floor_hold' and bool(value[0]) \
                    and not bool(conditions.get('schottky_tunneling_feedback', False)):
                report.notes.append('conditions.solver.tunneling_floor_hold is on without '
                                    'schottky_tunneling_feedback: it does nothing')
    tolerance = solver.get('current_atol_A_cm2', None)
    if tolerance is not None:
        try:
            value = np.asarray(tolerance, dtype=float).ravel()
        except (TypeError, ValueError):
            value = np.array([np.nan, np.nan])
        if value.size != 1 or not np.isfinite(value[0]) or value[0] <= 0:
            report.errors.append('conditions.solver.current_atol_A_cm2 (the current below which the terminal current '
                                 'does not control the time step) must be one positive number (A/cm2)')


TUNNELING_FEEDBACK_FIELD = 'schottky_tunneling_feedback'


def _positive_number(conditions, field):
    try:
        value = np.asarray(conditions.get(field, []), dtype=float).ravel()
    except (TypeError, ValueError):
        return False
    return value.size == 1 and np.isfinite(value[0]) and value[0] > 0


def _check_named_barriers(conditions, feature, needs_richardson, report, carriers=None):
    """conditions.schottky_barriers (d3rp.barrier) for one feature: the names,
    a contact pinned to a band edge at each barrier's side (EFs_ref Ec or Ev),
    and the constants of each barrier's carrier (only the barriers of the
    given carriers when carriers is set)."""
    from .barrier import CONSTANT_FIELDS, barrier_names, barrier_problems, parse_barrier_name
    problems = barrier_problems(None, conditions)
    for problem in problems:
        if problem not in report.errors:
            report.errors.append(problem)
    if problems:
        return
    for name in barrier_names(conditions):
        side, carrier = parse_barrier_name(name)
        if carriers is not None and carrier not in carriers:
            continue
        if _reference(conditions, side) not in ('Ec', 'Ev'):
            report.errors.append(f'{feature} with the {name} barrier needs a Schottky contact at the {side} '
                                 f'(EFs_ref Ec or Ev there)')
        mass_field, richardson_field = CONSTANT_FIELDS[carrier]
        needed = [(mass_field, f'the {carrier} tunneling effective mass / m0'),
                  ('schottky_ifl_eps_r', 'the relative permittivity of the image-force lowering')]
        if needs_richardson:
            needed.append((richardson_field, f'the Richardson constant of the {carrier}s, A/cm2/K2'))
        for field, meaning in needed:
            if not _positive_number(conditions, field):
                message = f'{feature} with the {name} barrier needs conditions.{field} ({meaning}), one positive number'
                if message not in report.errors:
                    report.errors.append(message)


def _check_tunneling_exit_spread(conditions, report):
    """conditions.schottky_tunneling_exit_spread (d3rp.schottky_tunneling): tau
    of the smooth tunneling exit, 0 or absent for the deepest exit alone."""
    from .schottky_tunneling import EXIT_SPREAD_FIELD
    value = conditions.get(EXIT_SPREAD_FIELD, None)
    if value is None:
        return
    try:
        number = np.asarray(value, dtype=float).ravel()
    except (TypeError, ValueError):
        number = np.array([np.nan, np.nan])
    if isinstance(value, (bool, np.bool_)) or number.size != 1 or not (np.isfinite(number[0]) and number[0] >= 0):
        report.errors.append(f'conditions.{EXIT_SPREAD_FIELD} (the smooth tunneling exit, in units of the WKB '
                             'exponent) must be one number, 0 or more (0 for the deepest exit alone)')
    elif number[0] > 0 and not bool(conditions.get(TUNNELING_FEEDBACK_FIELD, False)):
        report.notes.append(f'conditions.{EXIT_SPREAD_FIELD} is set without {TUNNELING_FEEDBACK_FIELD}: '
                            'it does nothing')


def _check_tunneling_feedback(conditions, solver, report):
    """conditions.schottky_tunneling_feedback (d3rp.schottky_tunneling): the
    tunneled electrons fed into the solver at their exit points."""
    switch = conditions.get(TUNNELING_FEEDBACK_FIELD, None)
    if switch is None:
        return
    value = np.asarray(switch).ravel()
    if value.size != 1 or not (isinstance(value[0], (bool, np.bool_)) or value[0] in (0, 1)):
        report.errors.append(f'conditions.{TUNNELING_FEEDBACK_FIELD} must be true or false')
        return
    if not bool(value[0]):
        return
    if 'schottky_barriers' in conditions:
        _check_named_barriers(conditions, TUNNELING_FEEDBACK_FIELD, True, report)
    else:
        for field, meaning in (('schottky_tunneling_mass', 'the tunneling effective mass / m0'),
                               ('schottky_ifl_eps_r', 'the relative permittivity of the image-force lowering'),
                               ('schottky_richardson_A_cm2K2', 'the Richardson constant of the electrons, A/cm2/K2')):
            if not _positive_number(conditions, field):
                report.errors.append(f'{TUNNELING_FEEDBACK_FIELD} needs conditions.{field} ({meaning}), one positive '
                                     'number')
        if _reference(conditions, 'left') != 'Ec':
            report.errors.append(f'{TUNNELING_FEEDBACK_FIELD} needs a Schottky barrier at the left contact (EFs_ref '
                                 'Ec there): the tunneling is computed through the left contact only (name others '
                                 'in schottky_barriers)')
    if solver == 'D3RP1D' and conditions.get('symmetry_flag', 'Auto') == 'On':
        report.errors.append(f'{TUNNELING_FEEDBACK_FIELD} needs the full wafer (symmetry_flag Off or Auto): the '
                             'tunneling current enters the total current through the contact')
    if solver == 'D3RP1D_TD':
        resistance = conditions.get('bias_series_resistance_ohm', None)
        try:
            resistance = float(np.asarray(resistance, dtype=float).ravel()[0]) if resistance is not None else None
        except (TypeError, ValueError, IndexError):
            resistance = None
        if resistance == 0:
            report.warnings.append(f'{TUNNELING_FEEDBACK_FIELD} is on with no series resistance '
                                   '(bias_series_resistance_ohm = 0): nothing in the circuit limits the tunneling '
                                   'current, which can reach very large values at a high contact field; give the '
                                   "circuit's resistance")
    if not thermionic_contact_on(conditions, 'left'):
        report.notes.append(f'{TUNNELING_FEEDBACK_FIELD} adds only the tunneling below the barrier top; the current '
                            'over the barrier comes from the electron velocity at the contact, given by hand here '
                            '(schottky_thermionic_emission_contact = true derives it from thermionic emission)')


def _low_field_mobility(conditions, k, kind):
    """Low-field mobility (cm^2/Vs) of carrier k from its inputs (NaN if none)."""
    mobility = _values(conditions.get('carrier_mu300', None))
    if k < mobility.size and mobility[k] > 0:
        return float(mobility[k])
    if kind != 'localized':
        return np.nan
    hopping = _values(conditions.get('carrier_hop_D0', None))
    barrier = _values(conditions.get('carrier_hop_Em', None))
    if k < hopping.size and hopping[k] > 0 and _present(conditions, 'T_anneal'):
        kT = conditions.kB * float(_values(conditions.T_anneal)[0])
        barrier_eV = float(barrier[k]) if k < barrier.size and np.isfinite(barrier[k]) else 0.0
        return float(hopping[k]) * np.exp(-barrier_eV / kT) / kT
    return np.nan


def _check_velocity_saturation(conditions, report):
    """carrier_vsat_cm_s and carrier_vsat_beta (d3rp.velocity_saturation):
    errors for bad values, a warning where the expected field drives a carrier
    without a saturation velocity faster than SATURATION_DRIFT_WARNING_CM_S.
    A carrier whose carrier_vsat_cm_s is given as NaN has saturation turned
    off on purpose and gets no warning."""
    carriers = _carrier_names(conditions)
    kinds = list(conditions.get('carrier_kind', ['band'] * len(carriers)))
    vsat = _values(conditions.get('carrier_vsat_cm_s', None))
    beta = _values(conditions.get('carrier_vsat_beta', None))
    has_vsat = vsat.size == len(carriers)
    if has_vsat:
        finite = np.isfinite(vsat)
        if np.any(finite & (vsat <= 0)):
            report.errors.append('conditions.carrier_vsat_cm_s (a saturation velocity) must be positive; give NaN for '
                                 'a carrier without saturation')
        for k, name in enumerate(carriers):
            if finite[k] and vsat[k] > 0 and not (beta.size == len(carriers) and beta[k] >= 1):
                report.errors.append(f'{name} has a saturation velocity but no Caughey-Thomas exponent >= 1: give '
                                     'carrier_vsat_beta (e.g. 1 or 2) for it')
    if 'T_anneal' not in conditions:
        return
    field = max(expected_field_V_cm(conditions, 'left'), expected_field_V_cm(conditions, 'right'))
    fast = []
    for k, name in enumerate(carriers):
        if has_vsat and (np.isnan(vsat[k]) or vsat[k] > 0):
            continue                     # a saturation velocity, or NaN: saturation deliberately off
        kind = kinds[k] if k < len(kinds) else 'band'
        drift = _low_field_mobility(conditions, k, kind) * field
        if drift > SATURATION_DRIFT_WARNING_CM_S:
            fast.append(f'{name} ({drift:.3g} cm/s)')
    if fast:
        report.warnings.append(f'the expected field ({field:.3g} V/cm, from |V|/thickness and a depletion estimate) '
                               f'drives {", ".join(fast)} faster than {SATURATION_DRIFT_WARNING_CM_S:g} cm/s at their '
                               'low-field mobility, but they have no saturation velocity: give carrier_vsat_cm_s and '
                               'carrier_vsat_beta, or NaN to turn saturation off on purpose')


INTERFACE_FIELDS = ('name', 'location', 'kind', 'sheet_density_cm2', 'density_per_eV_cm2', 'neutral_level_below_Ec_eV',
                    'center_below_Ec_eV', 'U_eV', 'width_eV', 'bins', 'capture_carriers', 'capture_cross_section_cm2',
                    'capture_coefficient_cm3_s', 'metal_exchange_rate_s', 'interfacial_layer_nm',
                    'interfacial_layer_eps_r', 'from_interface')


def _entry_value(entry, field):
    value = entry.get(field, None) if isinstance(entry, dict) else getattr(entry, field, None)
    if value is None:
        return None
    if isinstance(value, (list, tuple, np.ndarray)) and len(value) == 0:
        return None
    return value


def _entry_number(entry, field):
    value = _entry_value(entry, field)
    if value is None:
        return np.nan
    try:
        values = np.atleast_1d(np.asarray(value, dtype=float)).ravel()
    except (TypeError, ValueError):
        return np.nan
    return float(values[0]) if values.size == 1 else np.nan


def _check_interface_defects(conditions, solver, report):
    """conditions.interface_defects (d3rp.interface_states)."""
    entries = conditions.get('interface_defects', None)
    if entries is None:
        return
    if isinstance(entries, (dict, Struct)):
        entries = [entries]
    entries = list(entries)
    if not entries:
        return
    errors = report.errors
    if solver != 'D3RP1D_TD':
        errors.append('conditions.interface_defects needs D3RP1D_TD (a problem file or a run with a bias)')
    if str(conditions.get('surface_growth_flag', 'Off')) == 'On':
        errors.append('conditions.interface_defects cannot be used with surface growth (surface_growth_flag On)')
    if _reference(conditions, 'left') == 'equilibrium':
        errors.append("conditions.interface_defects cannot be used with a free surface Fermi level (EFs_ref 'equilibrium')")
    num_layers = len(_layers(conditions))
    schottky_left = _reference(conditions, 'left') == 'Ec' and _present(conditions, 'EFs_left_eV')
    barrier = float(_values(conditions.EFs_left_eV)[0]) if schottky_left else np.nan
    schottky_right = _reference(conditions, 'right') == 'Ec' and _present(conditions, 'EFs_right_eV')
    barrier_right = float(_values(conditions.EFs_right_eV)[0]) if schottky_right else np.nan
    gap = _band_gap_eV(conditions)
    names = _carrier_names(conditions)
    kinds = conditions.get('carrier_kind', None)
    kinds = ([kinds] if isinstance(kinds, str) else list(kinds)) if kinds is not None else ['band'] * len(names)
    layer = None
    for k, entry in enumerate(entries):
        label = f'interface_defects({k + 1})'
        known = entry.keys() if isinstance(entry, dict) else entry.__dict__.keys() if hasattr(entry, '__dict__') else []
        for field in known:
            if field not in INTERFACE_FIELDS:
                report.warnings.append(f'{label}.{field} is not a field of an interface defects entry (ignored); the '
                                       f"fields are {', '.join(INTERFACE_FIELDS)}")
        location = _entry_value(entry, 'location')
        at_left = isinstance(location, str) and location.strip().lower() == 'left'
        at_right = isinstance(location, str) and location.strip().lower() == 'right'
        if not (at_left or at_right):
            boundary = _entry_number(entry, 'location')
            if not (np.isfinite(boundary) and boundary == round(boundary) and 1 <= boundary <= num_layers - 1):
                where = (f'1 to {num_layers - 1} for these layers' if num_layers >= 2
                         else 'these conditions have one layer, so no boundary')
                errors.append(f"{label}.location must be 'left' (the left contact), 'right' (the back face) or a layer "
                              f"boundary k (between "
                              f'layers k and k+1; {where})')
        kind = str(_entry_value(entry, 'kind') or 'amphoteric').strip().lower()
        if kind not in INTERFACE_KINDS:
            errors.append(f"{label}.kind must be one of {', '.join(INTERFACE_KINDS)}")
            continue
        sheet = _entry_number(entry, 'sheet_density_cm2')
        per_eV = _entry_number(entry, 'density_per_eV_cm2')
        if np.isfinite(sheet) == np.isfinite(per_eV):
            errors.append(f'{label} needs exactly one of sheet_density_cm2 (cm^-2) and density_per_eV_cm2 (cm^-2 eV^-1)')
        elif (np.isfinite(sheet) and sheet < 0) or (np.isfinite(per_eV) and per_eV < 0):
            errors.append(f'{label}: the density must be zero or positive')
        U = _entry_number(entry, 'U_eV') if _entry_value(entry, 'U_eV') is not None else 0.0
        if kind == 'amphoteric':
            neutral = _entry_number(entry, 'neutral_level_below_Ec_eV')
            if not np.isfinite(neutral):
                if at_left and schottky_left:
                    neutral = barrier
                elif at_right and schottky_right:
                    neutral = barrier_right
                else:
                    errors.append(f'{label} (amphoteric) needs neutral_level_below_Ec_eV (eV below Ec); only at a '
                                  'Schottky contact does it default to the barrier')
                    continue
            center = neutral + U / 2
            default_width = 2 * max(min(center - U, gap - center), 0.0) if np.isfinite(gap) else 0.0
            offsets = [0.0, -U]
        else:
            center = _entry_number(entry, 'center_below_Ec_eV')
            if not np.isfinite(center):
                errors.append(f'{label} ({kind}) needs center_below_Ec_eV (eV below Ec)')
                continue
            default_width = 0.0
            offsets = [0.0]
        width = _entry_number(entry, 'width_eV') if _entry_value(entry, 'width_eV') is not None else default_width
        if not (width >= 0):
            errors.append(f'{label}.width_eV must be zero or positive')
            continue
        if np.isfinite(per_eV) and not width > 0:
            errors.append(f'{label}: density_per_eV_cm2 needs a positive width_eV')
        bins = _entry_number(entry, 'bins') if _entry_value(entry, 'bins') is not None else 30.0
        if not (bins >= 1 and bins == round(bins)):
            errors.append(f'{label}.bins must be a positive whole number')
        shallowest = center - width / 2 + min(offsets)
        deepest = center + width / 2 + max(offsets)
        if np.isfinite(gap) and (shallowest < -1e-9 or deepest > gap + 1e-9):
            errors.append(f'{label}: the levels reach {shallowest:.3g} to {deepest:.3g} eV below Ec, outside the gap '
                          f'(0 to {gap:.3g} eV); narrow width_eV or move the levels')
        carriers = _entry_value(entry, 'capture_carriers') or []
        carriers = [carriers] if isinstance(carriers, str) else list(carriers)
        sigma = _entry_value(entry, 'capture_cross_section_cm2')
        coefficient = _entry_value(entry, 'capture_coefficient_cm3_s')
        sigma = np.full(len(carriers), np.nan) if sigma is None else np.atleast_1d(np.asarray(sigma, dtype=float)).ravel()
        coefficient = (np.full(len(carriers), np.nan) if coefficient is None
                       else np.atleast_1d(np.asarray(coefficient, dtype=float)).ravel())
        if sigma.size != len(carriers) or coefficient.size != len(carriers):
            errors.append(f'{label}: capture_cross_section_cm2 and capture_coefficient_cm3_s need one entry per capture '
                          f'carrier ({len(carriers)}; NaN where not used)')
        else:
            for i, carrier in enumerate(carriers):
                if carrier not in names:
                    errors.append(f'{label}: capture carrier {carrier} is not a carrier ({", ".join(names)})')
                    continue
                is_band = kinds[names.index(carrier)] == 'band'
                given = [np.isfinite(sigma[i]), np.isfinite(coefficient[i])]
                if sum(given) != 1 or (given[0] and sigma[i] < 0) or (given[1] and coefficient[i] < 0):
                    errors.append(f'{label}: give {carrier} one non-negative capture_cross_section_cm2 or '
                                  'capture_coefficient_cm3_s (NaN for the other)')
                elif given[0] and not is_band:
                    errors.append(f'{label}: {carrier} is a localized carrier (no thermal velocity): give its '
                                  'capture_coefficient_cm3_s instead of a cross section')
        metal = _entry_number(entry, 'metal_exchange_rate_s')
        if _entry_value(entry, 'metal_exchange_rate_s') is not None:
            if not (at_left or at_right):
                errors.append(f"{label}.metal_exchange_rate_s is for states at a contact ('left' or 'right') only")
            elif not (metal >= 0):
                errors.append(f'{label}.metal_exchange_rate_s must be zero or positive (s^-1)')
        thickness = _entry_value(entry, 'interfacial_layer_nm')
        eps_layer = _entry_value(entry, 'interfacial_layer_eps_r')
        if thickness is not None or eps_layer is not None:
            delta = _entry_number(entry, 'interfacial_layer_nm')
            eps_i = _entry_number(entry, 'interfacial_layer_eps_r')
            if not at_left:
                errors.append(f'{label}: an interfacial layer is for states at the left contact only')
            elif not (delta > 0 and eps_i > 0):
                errors.append(f'{label}: the interfacial layer needs a positive interfacial_layer_nm and '
                              'interfacial_layer_eps_r')
            elif not schottky_left:
                errors.append(f'{label}: an interfacial layer needs a Schottky barrier at the left contact '
                              '(EFs_ref Ec and EFs_left_eV)')
            elif layer is not None and layer != (delta, eps_i):
                errors.append('conditions.interface_defects: the left contact entries give different interfacial layers')
            else:
                layer = (delta, eps_i)


TRAP_TUNNELING_MIN_NODES = 4


def _reaction_sides(rxns, name):
    """(reactant names, product names) of the reaction called name, or None."""
    names = [str(n) for n in np.atleast_1d(np.asarray(rxns.rxn_names, dtype=object)).ravel()]
    if name not in names:
        return None
    r = names.index(name)

    def side(value):
        entries = np.atleast_1d(np.asarray(value, dtype=object)).ravel()
        return [str(entry) for entry in entries if str(entry)]

    return side(rxns.reactant_names[r]), side(rxns.product_names[r])


def _name_charge(name):
    """The charge in a species name ending in ^{+2}, ^{0}, ^{-}, ...; None when it has none."""
    import re
    match = re.search(r'\^\{([+-]?)(\d*)\}$', str(name))
    if match is None:
        return None
    sign, digits = match.groups()
    if not digits:
        return {'+': 1, '-': -1}.get(sign, None)
    return -int(digits) if sign == '-' else int(digits)


def _check_defect_generation(conditions, defects, report):
    """conditions.defect_generation (d3rp.defect_generation): known species,
    rates, profiles and time tables; not in steady-state stages; a warning
    when an entry makes net charge."""
    from .defect_generation import _entries, _text_list
    entries = _entries(conditions)
    if not entries:
        return
    errors = report.errors
    warnings = report.warnings
    if conditions.get('steady_state', False):
        errors.append('conditions.defect_generation cannot be used in a steady-state stage (steady_state true): '
                      'the element totals of a steady state are conserved')
    if 'defect_generation_dfactor_max' in conditions and \
            not _positive_number(conditions, 'defect_generation_dfactor_max'):
        errors.append('conditions.defect_generation_dfactor_max must be one positive number')
    carriers = _carrier_names(conditions)
    carrier_q = conditions.get('carrier_q', None)
    if carrier_q is None:
        carrier_q = [-1, 1] + [np.nan] * max(len(carriers) - 2, 0)
    carrier_q = list(np.atleast_1d(np.asarray(carrier_q, dtype=float)).ravel())
    charges = {name: (float(carrier_q[k]) if k < len(carrier_q) else np.nan) for k, name in enumerate(carriers)}
    if defects is not None:
        cs_q = np.asarray(defects.cs_q, dtype=float).ravel()
        for k, name in enumerate(defects.cs_names):
            charges[name] = float(cs_q[k])
    for k, entry in enumerate(entries):
        label = f'conditions.defect_generation[{k}]'
        names = _text_list(entry.get('species', None))
        if not names:
            errors.append(f'{label}.species: name the species made')
            continue
        if defects is not None:
            unknown = [name for name in names if name not in charges]
            if unknown:
                errors.append(f'{label}.species: not a species of the defect database or a carrier: '
                              + ', '.join(unknown))
                continue
        rate = np.atleast_1d(np.asarray(entry.get('rate_cm3_s', np.nan), dtype=float)).ravel()
        if rate.size == 1:
            rate = np.full(len(names), rate[0])
        if rate.size != len(names) or np.any(~np.isfinite(rate)) or np.any(rate < 0):
            errors.append(f'{label}.rate_cm3_s: one rate >= 0 (cm^-3 s^-1), or one per species')
            continue
        if 'profile_x_um' in entry:
            x_table = np.asarray(entry.profile_x_um, dtype=float).ravel()
            values = np.asarray(entry.get('profile_values', np.nan), dtype=float).ravel()
            if x_table.size < 2 or values.size != x_table.size or np.any(np.diff(x_table) <= 0) or \
                    np.any(~np.isfinite(values)) or np.any(values < 0):
                errors.append(f'{label}.profile_x_um, profile_values: two or more increasing positions (um) '
                              'and as many values >= 0')
        elif not float(entry.get('x_to_um', np.inf)) > float(entry.get('x_from_um', -np.inf)):
            errors.append(f'{label}.x_from_um, x_to_um: x_to_um must be above x_from_um')
        if 'times_s' in entry:
            times = np.asarray(entry.times_s, dtype=float).ravel()
            factors = np.asarray(entry.get('factors', np.nan), dtype=float).ravel()
            if times.size < 1 or factors.size != times.size or np.any(np.diff(times) < 0) or \
                    np.any(~np.isfinite(factors)) or np.any(factors < 0):
                errors.append(f'{label}.times_s, factors: nondecreasing times (s) and as many factors >= 0')
        net = sum(rate[i] * charges.get(name, 0.0) for i, name in enumerate(names) if np.isfinite(charges.get(name, 0.0)))
        scale = max(float(np.max(rate)), 1e-300)
        if abs(net) > 1e-12 * scale:
            warnings.append(f'{label} makes net charge ({net:.3g} e cm^-3 s^-1 at the peak): add the carriers '
                            'that balance it unless the charge is meant to come from outside')


def _check_trap_tunneling(conditions, rxns, solver, report):
    """schottky_trap_tunneling_* and trap_field_enhancement_* (d3rp.trap_tunneling)."""
    from .trap_tunneling import _names
    errors = report.errors
    electron = 'e^{-}'
    hole = 'h^{+}'
    trap_names = _names(conditions.get('schottky_trap_tunneling_reactions', None))
    enhanced_names = _names(conditions.get('trap_field_enhancement_reactions', None))
    pf_names = _names(conditions.get('trap_poole_frenkel_reactions', None))
    if pf_names and 'trap_poole_frenkel_eps_r' in conditions and not _positive_number(conditions,
                                                                                      'trap_poole_frenkel_eps_r'):
        errors.append('conditions.trap_poole_frenkel_eps_r: the relative permittivity of the Poole-Frenkel '
                      'lowering must be one positive number')
    named_barriers = 'schottky_barriers' in conditions
    trap_carriers = (electron, hole) if named_barriers else (electron,)
    used_carriers = set()
    for field, names, carriers in (('schottky_trap_tunneling_reactions', trap_names, trap_carriers),
                                   ('trap_field_enhancement_reactions', enhanced_names, (electron, hole)),
                                   ('trap_poole_frenkel_reactions', pf_names, (electron, hole))):
        for name in names:
            if rxns is None:
                continue
            sides = _reaction_sides(rxns, name)
            if sides is None:
                errors.append(f'conditions.{field}: {name} is not a reaction of the rxns database')
                continue
            reactants, products = sides
            band = [k for k in reactants if k in carriers]
            if len(reactants) != 2 or len(products) != 1 or len(band) != 1:
                kind = ('an electron capture X + e -> X- (two reactants, one of them e^{-}, one product)'
                        if field.startswith('schottky') and not named_barriers else
                        'an electron capture X + e -> X- or a hole capture X + h -> X+ (two reactants, one of them '
                        'e^{-} or h^{+}, one product)' if field.startswith('schottky') else
                        'the capture of a band carrier by a trap (two reactants, one of them e^{-} or h^{+}, '
                        'one product)')
                errors.append(f'conditions.{field}: {name} is not {kind}')
                continue
            if field.startswith('schottky'):
                used_carriers.add('electron' if band[0] == electron else 'hole')
            if field == 'trap_poole_frenkel_reactions':
                # the lowering needs a Coulomb well: the trap without the
                # carrier attracts it (charged + for an electron, - for a hole)
                other = [k for k in reactants if k != band[0]][0]
                charge = _name_charge(other)
                attractive = charge is not None and ((band[0] == electron and charge > 0) or
                                                     (band[0] == hole and charge < 0))
                if charge is not None and not attractive:
                    report.warnings.append(f'conditions.{field}: in {name} the trap {other} has charge {charge:+d}, '
                                           f'so it does not attract the emitted carrier; Poole-Frenkel lowering '
                                           f'applies to a Coulomb well (a charged trap that attracts it)')
            if field.startswith('trap_field'):
                if band[0] == electron and not (_positive_number(conditions, 'trap_field_enhancement_mass_electron')
                                                or _positive_number(conditions, 'schottky_tunneling_mass')):
                    errors.append(f'conditions.{field}: {name} captures electrons and needs '
                                  'trap_field_enhancement_mass_electron (or schottky_tunneling_mass), the tunneling '
                                  'mass / m0, one positive number')
                if band[0] == hole and not (_positive_number(conditions, 'trap_field_enhancement_mass_hole')
                                            or _positive_number(conditions, 'schottky_tunneling_mass_hole')):
                    errors.append(f'conditions.{field}: {name} captures holes and needs '
                                  'trap_field_enhancement_mass_hole (or schottky_tunneling_mass_hole), the hole '
                                  'tunneling mass / m0, one positive number')
    if not trap_names:
        return
    field = 'schottky_trap_tunneling_reactions'
    if named_barriers:
        from .barrier import barrier_names, parse_barrier_name
        covered = {parsed[1] for parsed in map(parse_barrier_name, barrier_names(conditions)) if parsed is not None}
        for carrier in sorted(used_carriers - covered):
            errors.append(f'{field}: a reaction captures {carrier}s but conditions.schottky_barriers names no '
                          f'{carrier} barrier')
        _check_named_barriers(conditions, field, False, report, carriers=used_carriers)
    else:
        for mass_field, meaning in (('schottky_tunneling_mass', 'the tunneling effective mass / m0'),
                                    ('schottky_ifl_eps_r', 'the relative permittivity of the image-force lowering')):
            if not _positive_number(conditions, mass_field):
                errors.append(f'{field} needs conditions.{mass_field} ({meaning}), one positive number')
        if _reference(conditions, 'left') != 'Ec':
            errors.append(f'{field} needs a Schottky barrier at the left contact (EFs_ref Ec there): the traps '
                          'exchange electrons with the left contact only (name others in schottky_barriers)')
    if solver == 'D3RP1D' and conditions.get('symmetry_flag', 'Auto') == 'On':
        errors.append(f'{field} needs the full wafer (symmetry_flag Off or Auto): the electrons from the metal are '
                      'part of the current through the contact')
    depth = conditions.get('schottky_trap_tunneling_depth_nm', None)
    if depth is not None and not _positive_number(conditions, 'schottky_trap_tunneling_depth_nm'):
        errors.append('conditions.schottky_trap_tunneling_depth_nm (the depth of the traps that exchange electrons '
                      'with the metal, nm) must be one positive number')
    coupling = conditions.get('schottky_trap_tunneling_coupling', None)
    if coupling is not None:
        value = _values(coupling)
        if value.size != 1 or not np.isfinite(value[0]) or value[0] < 0:
            errors.append('conditions.schottky_trap_tunneling_coupling (the multiplier of the metal-trap exchange) '
                          'must be one number >= 0')


def _check_frozen_processes(conditions, defects, rxns, report):
    """conditions.frozen_processes (kinetics.frozen_processes): the fields
    and switches, the names it gives, and a note of what is frozen."""
    if conditions.get('frozen_processes', None) is None:
        return
    problems = frozen_process_problems(conditions)
    if problems:
        report.errors.extend(problems)
        return
    settings = frozen_process_settings(conditions)
    if rxns is not None:
        for name in settings.reactions:
            if name not in list(rxns.rxn_names):
                report.errors.append(f'conditions.frozen_processes.reactions: {name} is not a reaction of the rxns database')
    if defects is not None:
        species = list(defects.cs_names) + _carrier_names(conditions)
        for name in settings.species:
            if name not in species:
                report.errors.append(f'conditions.frozen_processes.species: {name} is not a species of the defect '
                                     'database or a carrier')
    summary = frozen_process_summary(settings)
    if summary:
        report.notes.append(f'Frozen processes (conditions.frozen_processes): {summary}')


def _check_reaction_modes(rxns, report):
    if rxns is None or 'kb_mode' not in rxns:
        return
    modes = [str(mode) for mode in np.atleast_1d(np.asarray(rxns.kb_mode, dtype=object)).ravel()]
    count = len(modes)
    attempt = _values(rxns.get('kb_k0', None))
    attempt = attempt if attempt.size == count else np.full(count, np.nan)
    delta_G = _values(rxns.get('delta_G', None))
    delta_G = delta_G if delta_G.size == count else np.full(count, np.nan)
    is_open = np.ones(count, dtype=bool)
    if 'open_rxns' in rxns:
        is_open = np.atleast_1d(np.asarray(rxns.open_rxns, dtype=bool)).ravel()
    names = list(np.atleast_1d(np.asarray(rxns.get('rxn_names', [''] * count), dtype=object)).ravel())
    ignored = []
    for r, mode in enumerate(modes):
        if not is_open[r]:
            continue
        if mode == 'Eb_attempt' and not (np.isfinite(attempt[r]) and attempt[r] > 0):
            report.errors.append(f'reaction {names[r]} has kb_mode Eb_attempt but no positive attempt frequency '
                                 'kb_k0: give kb_k0 (s^-1) or use DetailedBalance')
        elif mode == 'delta_G' and not np.isfinite(delta_G[r]):
            report.errors.append(f'reaction {names[r]} has kb_mode delta_G but no delta_G: give delta_G (eV) or use '
                                 'DetailedBalance')
        elif mode == 'DetailedBalance' and np.isfinite(delta_G[r]):
            report.errors.append(f'reaction {names[r]} has kb_mode DetailedBalance and a delta_G, which '
                                 'DetailedBalance ignores: remove delta_G or use kb_mode delta_G')
        elif mode == 'DetailedBalance' and np.isfinite(attempt[r]):
            ignored.append(names[r])
    if ignored:
        report.notes.append(f'{len(ignored)} DetailedBalance reaction(s) also store an attempt frequency kb_k0, which '
                            f'DetailedBalance ignores (e.g. {ignored[0]}); rxns_generate writes it for complex '
                            'dissociation')


def _first_cell_nm(conditions, start):
    if start is not None:
        x_um = np.asarray(start.prof[-1].x_um, dtype=float).ravel()
        return 1e3 * (x_um[1] - x_um[0])
    h0 = _values(conditions.get('mesh_h0_nm', None))
    return float(h0[0]) if h0.size else np.nan


def _trap_tunneling_names(conditions):
    from .trap_tunneling import _names
    return _names(conditions.get('schottky_trap_tunneling_reactions', None))


def _check_warnings(conditions, start, report):
    warnings = report.warnings
    kT = conditions.kB * float(_values(conditions.get('T_anneal', 300.0))[0])
    # contact cells and the barrier, when the Schottky leakage is computed
    leakage = 'schottky_tunneling_mass' in conditions and _reference(conditions, 'left') == 'Ec'
    if _trap_tunneling_names(conditions):
        depth = _values(conditions.get('schottky_trap_tunneling_depth_nm', 20.0))
        depth = float(depth[0]) if depth.size else 20.0
        first_cell = _first_cell_nm(conditions, start)
        if depth > 0 and first_cell > depth / TRAP_TUNNELING_MIN_NODES:
            warnings.append(f'the first cell at the Schottky contact is {first_cell:.3g} nm, so fewer than '
                            f'{TRAP_TUNNELING_MIN_NODES} nodes lie within the {depth:g} nm where traps exchange '
                            'electrons with the metal (schottky_trap_tunneling_reactions): make mesh_h0_nm smaller')
    if leakage:
        first_cell = _first_cell_nm(conditions, start)
        if first_cell > CONTACT_CELL_MAX_NM:
            warnings.append(f'the first cell at the Schottky contact is {first_cell:.3g} nm, coarser than '
                            f'{CONTACT_CELL_MAX_NM:g} nm, so the barrier (and its tunneling leakage) is poorly '
                            'resolved: make mesh_h0_nm smaller')
        doping = _face_net_doping(conditions, 'left')
        if np.isfinite(doping) and doping > 0 and 'eps_r' in conditions:
            debye_nm = 1e7 * np.sqrt(float(conditions.eps_r) * conditions.eps0 * kT / (conditions.q * doping))
            if first_cell > CONTACT_CELL_MAX_DEBYE_FRACTION * debye_nm:
                warnings.append(f'the first cell at the Schottky contact ({first_cell:.3g} nm) is more than a tenth of '
                                f'the Debye length there ({debye_nm:.3g} nm): make mesh_h0_nm smaller')
    # fields above the material's breakdown field
    if _present(conditions, 'breakdown_field_V_cm'):
        breakdown = float(_values(conditions.breakdown_field_V_cm)[0])
        for side in ('left', 'right'):
            field = expected_field_V_cm(conditions, side)
            if field > breakdown:
                warnings.append(f'the expected field near the {side} face ({field:.3g} V/cm, from |V|/thickness and a '
                                f'depletion estimate) is above the breakdown field breakdown_field_V_cm '
                                f'({breakdown:.3g} V/cm)')
                break
    # densities near a site density
    sites = _values(conditions.get('num_sites', None))
    sites = sites[np.isfinite(sites) & (sites > 0)]
    if sites.size:
        limit = SITE_DENSITY_FRACTION * float(np.min(sites))
        for k, layer in enumerate(_layers(conditions)):
            for field in ('donor_density_cm3', 'acceptor_density_cm3'):
                value = _values(layer.get(field, None))
                if value.size and value[0] > limit:
                    warnings.append(f'conditions.layers({k + 1}).{field} ({value[0]:.3g} cm^-3) is within 10 % of a '
                                    f'site density ({float(np.min(sites)):.3g} cm^-3)')
        concs = _values(conditions.get('fixed_element_concs', None))
        if np.any(concs > limit):
            warnings.append(f'an element total in fixed_element_concs is within 10 % of a site density '
                            f'({float(np.min(sites)):.3g} cm^-3)')
    # carriers that cannot move but exchange with a contact
    carriers = _carrier_names(conditions)
    kinds = list(conditions.get('carrier_kind', ['band'] * len(carriers)))
    mobility = _values(conditions.get('carrier_mu300', None))
    hopping = _values(conditions.get('carrier_hop_D0', None))
    for side in ('left', 'right'):
        field = f'carrier_surface_velocity_{side}_cm_s'
        if field not in conditions:
            continue
        velocity = _values(conditions[field])
        if velocity.size == 1:
            velocity = np.full(len(carriers), velocity[0])
        if velocity.size != len(carriers):
            continue
        for k, name in enumerate(carriers):
            is_localized = k < len(kinds) and kinds[k] == 'localized'
            moves = hopping[k] if (is_localized and k < hopping.size) else (mobility[k] if k < mobility.size else 1)
            exchanges = np.isfinite(velocity[k]) and velocity[k] > 0
            if exchanges and moves == 0:
                warnings.append(f'{name} cannot move (zero mobility) but exchanges with the {side} contact at '
                                f'{velocity[k]:g} cm/s: set its {side} contact velocity to 0, or give it a mobility')
    # temperature outside the band-gap fit
    if _present(conditions, 'band_gap_fit_T_range_K') and _present(conditions, 'T_anneal'):
        T_range = _values(conditions.band_gap_fit_T_range_K)
        T = float(_values(conditions.T_anneal)[0])
        if T_range.size == 2 and (T < T_range[0] or T > T_range[1]):
            warnings.append(f'T_anneal = {T:g} K is outside the range of the band-gap fit band_gap_fit_T_range_K '
                            f'({T_range[0]:g} .. {T_range[1]:g} K)')


INTERFACES_FIELDS = ('name', 'location', 'reservoir', 'sites', 'sheet_species', 'reactions', 'metal_mu_eV',
                     'interfacial_layer_nm', 'interfacial_layer_eps_r', 'blocked_species', 'from_interface')
SHEET_SPECIES_FIELDS = ('name', 'charge', 'site', 'elements', 'standard_energy_eV', 'initial_cm2',
                        'dipole_separation_nm', 'dipole_charge_e', 'dipole_eps_r')
INTERFACE_REACTION_FIELDS = ('name', 'reactant_names', 'product_names', 'reactant_stoichiometry',
                             'product_stoichiometry', 'rate_type', 'k0', 'E_activation', 'kb_mode')


def _fields_of(entry):
    if isinstance(entry, dict):
        return list(entry.keys())
    return list(entry.__dict__.keys()) if hasattr(entry, '__dict__') else []


def _mapping_items(mapping):
    if mapping is None:
        return []
    if isinstance(mapping, dict):
        return list(mapping.items())
    return list(vars(mapping).items()) if hasattr(mapping, '__dict__') else []


def _check_interfaces(conditions, defects, solver, report):
    """conditions.interfaces (d3rp.interface_reactions): the faces' sheet
    species and interface reactions, with the balance of elements, charge
    and interface sites of every reaction."""
    from .interface_reactions import (CARRIER_NAMES_ELECTRON, CARRIER_NAMES_HOLE, KB_MODES, PLACES, RATE_TYPES,
                                      RESERVOIRS, interface_list)
    entries = interface_list(conditions)
    if not entries:
        return
    errors = report.errors
    warnings = report.warnings
    if solver != 'D3RP1D_TD':
        errors.append('conditions.interfaces needs D3RP1D_TD (a problem file or a run with a bias)')
    if str(conditions.get('surface_growth_flag', 'Off')) == 'On':
        errors.append('conditions.interfaces cannot be used with surface growth (surface_growth_flag On)')
    if _reference(conditions, 'left') == 'equilibrium':
        errors.append("conditions.interfaces cannot be used with a free surface Fermi level (EFs_ref 'equilibrium')")
    carriers = _carrier_names(conditions)
    carrier_q = conditions.get('carrier_q', None)
    if carrier_q is None:
        carrier_q = [-1, 1] + [np.nan] * max(len(carriers) - 2, 0)
    carrier_q = list(np.atleast_1d(np.asarray(carrier_q, dtype=float)).ravel())
    element_names = list(defects.element_names) if defects is not None else None
    species = {}
    if element_names is not None:
        for k, name in enumerate(carriers):
            species[name] = (float(carrier_q[k]) if k < len(carrier_q) else np.nan, np.zeros(len(element_names)))
        cs_dm = np.atleast_2d(np.asarray(defects.cs_dm, dtype=float))
        cs_q = np.asarray(defects.cs_q, dtype=float).ravel()
        selection = conditions.get('kinetic_defect_list', None)
        defect_names = list(defects.defect_names)
        for d, defect in enumerate(defect_names):
            if selection is not None and len(selection) > 0 and defect not in selection:
                continue
            for k in range(int(np.ravel(defects.cs_indices_lo)[d]), int(np.ravel(defects.cs_indices_hi)[d]) + 1):
                species[list(defects.cs_names)[k]] = (float(cs_q[k]), cs_dm[k].copy())
    all_sheet = set()
    num_layers = len(_layers(conditions))
    mediated = set()
    if defects is not None and str(conditions.get('mediated_diffusion_flag', 'Off')) == 'On':
        mediator_names = list(defects.get('cs_diffusion_mediator_name', []) or [])
        mediated = set(str(name) for name, mediator in zip(list(defects.cs_names), mediator_names) if mediator)
    for e_index, entry in enumerate(entries):
        label = f"interfaces({e_index + 1})"
        for field in _fields_of(entry):
            if field not in INTERFACES_FIELDS:
                warnings.append(f'{label}.{field} is not a field of an interfaces entry (ignored); the fields are '
                                f"{', '.join(INTERFACES_FIELDS)}")
        raw_location = _entry_value(entry, 'location')
        location = str(raw_location if raw_location is not None else '').strip().lower()
        between = False
        location_known = True
        if location not in ('left', 'right'):
            boundary = _entry_number(entry, 'location')
            if np.isfinite(boundary) and boundary == round(boundary) and 1 <= boundary <= num_layers - 1:
                between = True
                location = int(round(boundary))
            else:
                location_known = False
                where = (f'1 to {num_layers - 1} for these layers' if num_layers >= 2
                         else 'these conditions have one layer, so no boundary')
                errors.append(f"{label}: location must be 'left' (the left contact), 'right' (the back face) or a "
                              f"layer boundary k (between layers k and k+1; {where})")
        reservoir = str(_entry_value(entry, 'reservoir') or 'none').strip().lower()
        if reservoir not in RESERVOIRS:
            errors.append(f'{label}: reservoir must be one of {", ".join(RESERVOIRS)}')
        elif between and reservoir != 'none':
            errors.append(f'{label}: an interface between two layers has no reservoir (none)')
        blocked = _entry_value(entry, 'blocked_species') or []
        blocked = [blocked] if isinstance(blocked, str) else [str(name) for name in list(blocked)]
        if blocked and not between and location_known:
            errors.append(f'{label}: blocked_species is for an interface between two layers')
        for name in blocked:
            if element_names is not None and name not in species:
                errors.append(f'{label}: blocked_species {name} is not a species of the run')
            if name in mediated:
                errors.append(f'{label}: blocked_species {name} moves by mediated diffusion, which cannot be blocked '
                              f'at a boundary')
        layer_nm = _entry_number(entry, 'interfacial_layer_nm')
        if np.isfinite(layer_nm):
            if location != 'left':
                errors.append(f'{label}: an interfacial layer is built at the left contact only')
            if not (layer_nm > 0) or not (_entry_number(entry, 'interfacial_layer_eps_r') > 0):
                errors.append(f'{label}: an interfacial layer needs a positive interfacial_layer_nm and '
                              f'interfacial_layer_eps_r')
        sites = _entry_value(entry, 'sites') or []
        sites = [sites] if isinstance(sites, (dict, Struct)) else list(sites)
        site_names = []
        for site in sites:
            name = str(_entry_value(site, 'name'))
            if name in site_names:
                errors.append(f'{label}: the site {name} is given twice')
            site_names.append(name)
            if not (_entry_number(site, 'density_cm2') > 0):
                errors.append(f'{label}: the site {name} needs a positive density_cm2')
        sheet = _entry_value(entry, 'sheet_species') or []
        sheet = [sheet] if isinstance(sheet, (dict, Struct)) else list(sheet)
        sheet_info = {}
        for sp in sheet:
            name = str(_entry_value(sp, 'name'))
            for field in _fields_of(sp):
                if field not in SHEET_SPECIES_FIELDS:
                    warnings.append(f'{label} sheet species {name}: {field} is not a field (ignored); the fields are '
                                    f"{', '.join(SHEET_SPECIES_FIELDS)}")
            if name in sheet_info or name in all_sheet or name in species:
                errors.append(f'{label}: the sheet species name {name} is used twice')
            all_sheet.add(name)
            site = str(_entry_value(sp, 'site'))
            if site not in site_names:
                errors.append(f'{label}: sheet species {name} needs one of the sites of the interface ({site_names})')
            charge = _entry_number(sp, 'charge')
            if not np.isfinite(charge):
                charge = 0.0
            elements = np.zeros(len(element_names)) if element_names is not None else None
            for element, count in _mapping_items(_entry_value(sp, 'elements')):
                if element_names is not None:
                    if element not in element_names:
                        errors.append(f'{label} sheet species {name}: unknown element {element}')
                    else:
                        elements[element_names.index(element)] = float(count)
            d_nm = _entry_number(sp, 'dipole_separation_nm')
            if between and np.isfinite(d_nm) and d_nm != 0:
                errors.append(f'{label} sheet species {name} is a dipole; a dipole between two layers is given in the '
                              f'interface file (dipoles), which steps the electron affinity')
            if np.isfinite(d_nm) and d_nm != 0:
                eps = _entry_number(sp, 'dipole_eps_r')
                if np.isfinite(eps) and not eps > 0:
                    errors.append(f'{label} sheet species {name}: dipole_eps_r must be positive')
            sheet_info[name] = (charge, elements, site)
        metal_mu = dict(_mapping_items(_entry_value(entry, 'metal_mu_eV')))
        reactions = _entry_value(entry, 'reactions') or []
        reactions = [reactions] if isinstance(reactions, (dict, Struct)) else list(reactions)
        for r_index, reaction in enumerate(reactions):
            rname = str(_entry_value(reaction, 'name') or f'{r_index + 1}')
            rlabel = f'{label} reaction {rname}'
            for field in _fields_of(reaction):
                if field not in INTERFACE_REACTION_FIELDS:
                    warnings.append(f'{rlabel}: {field} is not a field (ignored); the fields are '
                                    f"{', '.join(INTERFACE_REACTION_FIELDS)}")
            rate_type = str(_entry_value(reaction, 'rate_type') or 'arrhenius')
            if rate_type not in RATE_TYPES:
                errors.append(f'{rlabel}: rate_type must be one of {", ".join(RATE_TYPES)}')
            kb_mode = str(_entry_value(reaction, 'kb_mode') or 'DetailedBalance')
            if kb_mode not in KB_MODES:
                errors.append(f'{rlabel}: kb_mode must be DetailedBalance or irreversible')
            elif kb_mode == 'irreversible':
                warnings.append(f'{rlabel} is irreversible (a pure sink): it has no reverse rate, so the interface '
                                f'cannot reach equilibrium with the bulk')
            if not (_entry_number(reaction, 'k0') > 0):
                errors.append(f'{rlabel}: k0 must be positive')
            balance_ok = element_names is not None
            net_elements = np.zeros(len(element_names)) if element_names is not None else None
            net_charge = 0.0
            net_sites = {name: 0.0 for name in site_names}
            bulk_reactants = 0
            band_reactants = 0
            for field, stoich_field, sign in (('reactant_names', 'reactant_stoichiometry', -1),
                                              ('product_names', 'product_stoichiometry', 1)):
                names = _entry_value(reaction, field) or []
                names = [names] if isinstance(names, str) else [n for n in list(names) if str(n).strip()]
                nu = _entry_value(reaction, stoich_field)
                nu = np.ones(len(names)) if nu is None else np.atleast_1d(np.asarray(nu, dtype=float)).ravel()
                if nu.size != len(names):
                    errors.append(f'{rlabel}: {stoich_field} needs one number per name')
                    balance_ok = False
                    continue
                for text, count in zip(names, nu):
                    text = str(text).strip()
                    if '@' not in text:
                        errors.append(f'{rlabel}: the name {text} has no place tag (@face, @front, @back, @sheet, '
                                      f'@metal, @ambient)')
                        balance_ok = False
                        continue
                    name, place = text.rsplit('@', 1)
                    place = place.strip().lower()
                    if place not in PLACES:
                        errors.append(f'{rlabel}: unknown place tag @{place}')
                        balance_ok = False
                        continue
                    if place in ('face', 'front', 'back'):
                        if not location_known:
                            pass
                        elif between and place == 'face':
                            errors.append(f'{rlabel}: {name}@face is for a face; between two layers name '
                                          f'{name}@front (the front layer) or {name}@back (the back layer)')
                        elif not between and place != 'face':
                            errors.append(f'{rlabel}: {name}@{place} is for an interface between two layers; at a face '
                                          f'name {name}@face')
                        if sign < 0:
                            bulk_reactants += count
                            if name in carriers:
                                band_reactants += 1
                        if element_names is not None:
                            if name not in species:
                                errors.append(f'{rlabel}: {name} is not a species of the run')
                                balance_ok = False
                                continue
                            charge, elements = species[name]
                            net_charge += sign * count * charge
                            net_elements += sign * count * elements
                    elif place == 'sheet':
                        if name in sheet_info:
                            charge, elements, site = sheet_info[name]
                            net_charge += sign * count * charge
                            if elements is not None:
                                net_elements += sign * count * elements
                            if site in net_sites:
                                net_sites[site] += sign * count
                        elif name in site_names:
                            net_sites[name] += sign * count
                        else:
                            errors.append(f'{rlabel}: {name}@sheet is neither a sheet species nor a site of this '
                                          f'interface')
                            balance_ok = False
                    elif place == 'metal' and (name in CARRIER_NAMES_ELECTRON or name in CARRIER_NAMES_HOLE):
                        if reservoir != 'metal':
                            errors.append(f'{rlabel}: {text} needs reservoir metal')
                        if location != 'left':
                            errors.append(f'{rlabel}: carriers at the metal are built at the left contact only')
                        net_charge += sign * count * (1.0 if name in CARRIER_NAMES_HOLE else -1.0)
                    else:
                        if element_names is None:
                            continue
                        if name not in element_names:
                            errors.append(f'{rlabel}: {name}@{place} is not an element (or a carrier at the metal)')
                            balance_ok = False
                            continue
                        if place != reservoir:
                            errors.append(f'{rlabel}: {text} but the reservoir of the interface is {reservoir}')
                        if place == 'metal' and name not in metal_mu and kb_mode == 'DetailedBalance':
                            errors.append(f'{rlabel}: {name}@metal needs metal_mu_eV.{name}')
                        net_elements[element_names.index(name)] += sign * count
            if rate_type == 'velocity' and bulk_reactants != 1:
                errors.append(f'{rlabel}: rate_type velocity needs exactly one bulk reactant (@face)')
            if rate_type == 'SRH' and band_reactants != 1:
                errors.append(f'{rlabel}: rate_type SRH needs one band carrier reactant (@face)')
            if not balance_ok:
                continue
            if abs(net_charge) > 1e-9:
                errors.append(f'{rlabel}: the charge does not balance (products minus reactants {net_charge:+g} e, '
                              f'counting carriers at the face and the metal)')
            for k in np.flatnonzero(np.abs(net_elements) > 1e-9):
                errors.append(f'{rlabel}: the element {element_names[k]} does not balance (products minus reactants '
                              f'{net_elements[k]:+g} atoms, counting the reservoirs)')
            for site, change in net_sites.items():
                if abs(change) > 1e-9:
                    errors.append(f'{rlabel}: the interface site {site} does not balance (products minus reactants '
                                  f'{change:+g}; name its empty sites as {site}@sheet)')


def check_conditions(conditions, defects=None, rxns=None, solver='D3RP1D', start=None, report=None):
    """Check the conditions of one run of D3RP1D or D3RP1D_TD (solver) before it
    starts.  defects and rxns (optional) are the databases; start (optional)
    the previous result a D3RP1D_TD run starts from.  Returns a report Struct
    with lists errors, warnings and notes (added to report if given)."""
    if report is None:
        report = new_report()
    _check_required(conditions, solver, report)
    _check_lengths(conditions, defects, report)
    _check_signs(conditions, rxns, report)
    _check_order(conditions, report)
    _check_names(conditions, defects, report)
    _check_contacts(conditions, report)
    _check_thermionic_contact(conditions, report)
    _check_image_potential(conditions, report)
    _check_current_step_control(conditions, report)
    _check_tunneling_feedback(conditions, solver, report)
    _check_tunneling_exit_spread(conditions, report)
    from .barrier import barrier_problems
    for problem in barrier_problems(None, conditions):
        if problem not in report.errors:
            report.errors.append(problem)
    _check_velocity_saturation(conditions, report)
    _check_interface_defects(conditions, solver, report)
    _check_interfaces(conditions, defects, solver, report)
    _check_trap_tunneling(conditions, rxns, solver, report)
    _check_defect_generation(conditions, defects, report)
    _check_frozen_processes(conditions, defects, rxns, report)
    _check_reaction_modes(rxns, report)
    _check_warnings(conditions, start, report)
    return report


def check_files(problem, folder, report=None, in_memory=()):
    """Checks of a problem before its databases are loaded: database files it
    names that do not exist, and per-carrier inputs whose length differs from
    carrier_names (the databases cannot be loaded then).  in_memory: the
    fields ('defects_file', 'rxns_file', 'material_files', 'interface_files') whose files are
    replaced by variables in memory (run_problem), not checked."""
    from .problem import _database_path
    if report is None:
        report = new_report()
    settings = Struct(problem.get('material', Struct()))
    settings.update(problem.get('boundary_conditions', Struct()))
    if 'carrier_names' in settings:
        _check_lengths(settings, None, report)
    for field in ('defects_file', 'rxns_file'):
        if field in in_memory:
            continue
        file = problem.get(field, '')
        if not file:
            report.errors.append(f'the problem names no {field}: give the database file')
            continue
        path = _database_path(file, folder)
        if not os.path.exists(path):
            report.errors.append(f'{field} {file} does not exist (looked for {path})')
    if 'defects_file' not in in_memory:
        # the databases that layers name (d3rp.layer_databases)
        for k, layer in enumerate(problem.get('layers', None) or []):
            for field in ('defect_database', 'reaction_database'):
                file = layer.get(field, '') if isinstance(layer, dict) else ''
                if file and not os.path.exists(_database_path(file, folder)):
                    report.errors.append(f'layer {k + 1}: {field} {file} does not exist (looked for '
                                         f'{_database_path(file, folder)})')
    if 'material_files' not in in_memory:
        from .material_files import material_path
        for name, file in problem.get('material_files', Struct()).items():
            local = file if os.path.isabs(file) else os.path.join(folder, file)
            try:
                material_path(local if os.path.exists(local) else file)
            except FileNotFoundError:
                report.errors.append(f'the material file {file} of {name} does not exist (looked for {local} and in '
                                     f'the pyKROGER data folder data/materials)')
    if 'interface_files' not in in_memory:
        from .interface_files import interface_path
        for name, file in problem.get('interface_files', Struct()).items():
            local = file if os.path.isabs(file) else os.path.join(folder, file)
            try:
                interface_path(local if os.path.exists(local) else file)
            except FileNotFoundError:
                report.errors.append(f'the interface file {file} of {name} does not exist (looked for {local} and in '
                                     f'the pyKROGER data folder data/interfaces)')
    placed = problem.get('layer_interfaces', None)
    if placed is not None and len(placed) and not problem.get('interface_files') and 'interface_files' not in in_memory:
        report.errors.append('the problem places interfaces (layer_interfaces) and names no interface_files')
    return report


def check_materials(conditions, materials, report=None):
    """Warnings for layers whose materials differ from the reference
    material in fields that do not follow each layer yet (only the bands and
    the permittivity do; the carriers, lattice and sites are the reference
    material's in every layer)."""
    from .material_files import (_material_dict, layer_material_names, layers_name_materials,
                                 material_differences, reference_material_name)
    if report is None:
        report = new_report()
    if not layers_name_materials(conditions):
        return report
    table = _material_dict(materials)
    reference_name = reference_material_name(conditions)
    seen = set()
    for k, layer in enumerate(conditions.layers):
        for name in layer_material_names(layer, k):
            if name == reference_name or name in seen or name not in table:
                continue
            seen.add(name)
            differ = material_differences(table[reference_name], table[name])
            if differ:
                report.warnings.append(f'the material {name} differs from the reference material {reference_name} '
                                       f'in {", ".join(differ)}: only the bands and the permittivity follow each '
                                       f'layer\'s material yet; these are taken from {reference_name} in every layer')
    return report


def check_stages(problem, conditions, defects, rxns, report=None):
    """Checks of every stage of a problem: the conditions of each stage (as a
    D3RP1D_TD run) and its concentrations added at the start."""
    from .problem import stage_conditions
    if report is None:
        report = new_report()
    stages = problem.stages if isinstance(problem.stages, list) else [problem.stages]
    thickness = _thickness_um(conditions)
    found = {'errors': {}, 'warnings': {}, 'notes': {}}
    T_previous = None
    for k, stage in enumerate(stages):
        label = f'stage {k + 1}' + (f' ({stage.name})' if stage.get('name') else '')
        stage_report = new_report()
        try:
            run_conditions = stage_conditions(conditions, stage)
        except ValueError as error:
            stage_report.errors.append(str(error))
            run_conditions = None
        if run_conditions is not None:
            check_conditions(run_conditions, defects, rxns, 'D3RP1D_TD', None, stage_report)
        additions = stage.get('add_at_start', None)
        has_additions = additions is not None and not (isinstance(additions, (list, np.ndarray)) and len(additions) == 0)
        if has_additions:
            _check_additions(additions, conditions, defects, thickness, k, stage_report)
        if run_conditions is not None:
            _check_stage_bias(run_conditions, stage_report)
            _check_stage_solver(problem.get('solver', 'D3RP1D_TD'), run_conditions, stage_report)
        T_previous = _check_stage_temperature(stage, conditions, k, T_previous, stage_report)
        from .self_heating import self_heating_problems
        stage_report.errors.extend(self_heating_problems(stage))
        for kind in found:
            for message in stage_report[kind]:
                found[kind].setdefault(message, []).append(label)
    # a message found in several stages is listed once, with its stages
    for kind in found:
        for message, labels in found[kind].items():
            if kind == 'notes':
                text = message
            elif len(labels) == len(stages) and len(stages) > 1:
                text = f'every stage: {message}'
            else:
                text = f'{", ".join(labels)}: {message}'
            report[kind].append(text)
    return report


def _check_stage_temperature(stage, conditions, k, T_previous, report):
    """The temperature table of a stage (d3rp.temperature_ramp): errors for
    bad fields; a warning when the stage starts at another temperature than
    the one the stage before ended at (a step of the temperature).  Returns
    the temperature at the end of the stage."""
    from .temperature_ramp import has_temperature_ramp, temperature_problems
    T_material = float(conditions.get('T_anneal', np.nan))
    if not has_temperature_ramp(stage):
        T_start = T_end = T_material
    else:
        problems = temperature_problems(stage)
        report.errors.extend(problems)
        if problems:
            return None
        from .protocols import PiecewiseProtocol
        from .temperature_ramp import stage_temperature_table
        temperature = stage_temperature_table(stage)
        table = PiecewiseProtocol(Struct(), times=temperature.times, values=temperature.T)
        duration = float(np.max(np.atleast_1d(stage.output_times_s)))
        T_start, T_end = table.value_after(0.0), table.value(duration)
    if T_previous is not None and np.isfinite(T_start) and abs(T_start - T_previous) > 1e-6:
        report.warnings.append(f'the stage starts at {T_start:.2f} K and the stage before ended at {T_previous:.2f} K '
                               '(a step of the temperature; a stage without its own T_anneal runs at the material\'s T_anneal)')
    return T_end


def _check_stage_solver(solver, conditions, report):
    """With a solver name ('1D.TR' or '1D.TD', pykroger.solvers), whether the
    stage's drive is constant or changes as the name says."""
    if solver not in ('1D.TR', '1D.TD'):
        return
    from ..solvers import solver_problems
    if conditions.get('steady_state', False):
        solver = '1D.SS'
    for problem in solver_problems(solver, conditions):
        report[problem.level + 's'].append(problem.message)


def _check_stage_bias(conditions, report):
    """Warning for a stage whose output times outrun a bias table that ends in a
    ramp (the ramp would stop early and the voltage be held at its last value)."""
    if 'bias_function' in conditions:
        return
    times = _values(conditions.get('bias_times_s', None))
    voltages = _values(conditions.get('bias_voltages_V', None))
    outputs = _values(conditions.get('t_out', None))
    if times.size < 2 or voltages.size != times.size or not outputs.size:
        return
    ends_in_ramp = times[-1] > times[-2] and voltages[-1] != voltages[-2]
    if ends_in_ramp and outputs.max() > times.max():
        report.warnings.append(f'the output times run to {outputs.max():g} s but the bias table ends in a ramp at '
                               f'{times.max():g} s (the voltage is then held at {voltages[-1]:g} V): extend '
                               'bias_times_s or shorten the output times')


def _check_additions(additions, conditions, defects, thickness, k, report):
    species = additions.get('species', [])
    species = [species] if isinstance(species, str) else list(species)
    amounts = _values(additions.get('concentrations_cm3', None))
    if k == 0:
        report.errors.append('the first stage cannot add concentrations (add_at_start; it starts from the initial '
                             'state)')
    if amounts.size != len(species):
        report.errors.append('add_at_start needs one concentration per species')
    if np.any(amounts < 0):
        report.errors.append('add_at_start.concentrations_cm3 must be zero or positive')
    known = None
    if defects is not None:
        known = list(defects.cs_names) + _carrier_names(conditions)
        for name in species:
            if name not in known:
                report.errors.append(f'add_at_start species {name} is not a species of the defect database or a carrier')
    # the range, the depth profile, the averaging and the Poisson solve (d3rp.start_changes)
    from .start_changes import additions_problems, has_profile
    for text in additions_problems(Struct(additions), known if known is not None else [], thickness):
        if known is None and 'average species' in text and 'is not a species' in text:
            continue
        report.errors.append(text)
    sites = _values(conditions.get('num_sites', None))
    sites = sites[np.isfinite(sites) & (sites > 0)]
    peak = 1.0
    if has_profile(Struct(additions)):
        table = _values(additions.get('profile_values', None))
        peak = float(np.max(table)) if table.size and np.all(np.isfinite(table)) else 1.0
    if sites.size and np.any(amounts * peak > SITE_DENSITY_FRACTION * float(np.min(sites))):
        report.warnings.append(f'add_at_start adds a concentration within 10 % of a site density '
                               f'({float(np.min(sites)):.3g} cm^-3)')


def format_report(report, where):
    """The text of a report: every error, warning and note, numbered."""
    lines = []
    for kind, title in (('errors', 'Errors (the run stops)'), ('warnings', 'Warnings'), ('notes', 'Notes')):
        if report[kind]:
            lines.append(f'{where} problem check - {title}:')
            lines.extend(f'  {k + 1}. {message}' for k, message in enumerate(report[kind]))
    return '\n'.join(lines)


def decide(report, where, accept_warnings=False, ask=None):
    """Act on a checker report: raise with every error; print the warnings and
    notes; ask whether to go on after warnings (the answer must start with y),
    unless accept_warnings; stop when there is no terminal to ask.  ask
    (optional) replaces input() (tests)."""
    if report.errors:
        raise ValueError(format_report(report, where) + '\nFix the errors above and run again.')
    if report.notes or report.warnings:
        print(format_report(Struct(errors=[], warnings=report.warnings, notes=report.notes), where))
    if not report.warnings:
        return True
    if accept_warnings:
        print(f'{where}: going on despite the warnings (accept_warnings)')
        return True
    if ask is None:
        if not sys.stdin or not sys.stdin.isatty():
            raise RuntimeError(f'{where}: the problem check gave warnings and this run cannot ask whether to go on; '
                               'run with accept_warnings=True to go on anyway')
        ask = input
    answer = str(ask(f'{where}: go on despite these warnings? [y/N] ')).strip().lower()
    if not answer.startswith('y'):
        raise RuntimeError(f'{where}: stopped after the problem check warnings')
    return True
