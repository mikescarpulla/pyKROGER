"""Thermionic-emission contact of the band carriers at a Schottky contact.

MATLAB: D3RP/D3RP_thermionic_contact_on.m, D3RP_thermionic_contact_carriers.m,
D3RP_thermionic_contact_velocity.m, D3RP_thermionic_contact_problems.m,
D3RP_image_force_factor.m.

With conditions.schottky_thermionic_emission_contact = true (boundary
conditions section; default false, the contact velocities are then those of
carrier_surface_velocity_<side>_cm_s as before), every band carrier at a
Schottky contact (EFs_ref 'Ec' or 'Ev' at that side) exchanges with the metal
by thermionic emission; a pair [left, right] of true/false sets it for each
contact on its own (an interface file's contact transport writes the pair,
d3rp.interface_files) over the barrier (Crowell and Sze, Solid-State
Electron. 9, 1035 (1966), https://doi.org/10.1016/0038-1101(66)90127-4):

    flux into the metal = v * exp(dphi/kT) * (c - c_s)

    v    = A* T^2 / (q N): the Richardson velocity of the carrier, N its
           effective density of states at T (the solver's N, so that
           v * c_s = A* T^2 exp(-phi_B/kT), the thermionic current of the
           over-the-barrier term of the WKB leakage, d3rp.schottky);
           A* = conditions.schottky_richardson_A_cm2K2 for band electrons and
           schottky_richardson_hole_A_cm2K2 for band holes when given, else
           A0 * carrier_mstar_th (A0 = 4 pi q m0 kB^2 / h^3 = 120.17
           A/cm2/K2) (d3rp.barrier.richardson_constant, shared with the
           tunneling through the barriers)
    c_s  = the density at the pinned surface Fermi level (no current at
           equilibrium, whatever the lowering)
    dphi = sqrt(q F / (4 pi eps_r eps0)): the image-force lowering of the
           barrier at the field F (V/cm) of the first cell, eps_r =
           conditions.schottky_ifl_eps_r, the lowering of the WKB leakage.
           F counts only when it points so that the carrier sees a barrier
           maximum at the metal (electrons: E_c falling away from the
           metal), smoothly cut off below IMAGE_FORCE_FIELD_FLOOR_V_CM.
           The lowering raises the emission over the lowered barrier top
           (A* T^2 exp(-(phi_B - dphi)/kT)) and keeps the net current zero
           at equilibrium, since the band edge at the contact node stays at
           phi_B.

Localized carriers (e.g. self-trapped holes) cannot emit into the metal and
keep their explicit carrier_surface_velocity_<side>_cm_s entry; a band carrier
entry there must be NaN (an error of the pre-run checker otherwise).
Ohmic contacts ('bulk') are unchanged.
"""

import numpy as np

from ..carriers import carrier_list
from ..struct import Struct

from ..constants import ELEMENTARY_CHARGE_C, FREE_ELECTRON_RICHARDSON_A_CM2K2  # noqa: F401 (re-exported)
from .barrier import image_force_coefficient_eV as _image_force_coefficient_eV
from .barrier import richardson_constant
IMAGE_FORCE_FIELD_FLOOR_V_CM = 1.0      # smooth cut-off of the lowering field (V/cm)
RICHARDSON_MISMATCH_WARNING = 0.1       # given A* vs A0*m* of the electrons
SWITCH_FIELD = 'schottky_thermionic_emission_contact'


def thermionic_contact_sides(conditions):
    """(left, right): whether conditions.schottky_thermionic_emission_contact
    is on at each contact (one true/false for both, or a [left, right] pair)."""
    value = conditions.get(SWITCH_FIELD, False)
    if value is None:
        return False, False
    value = np.asarray(value).ravel()
    if value.size == 1:
        return bool(value[0]), bool(value[0])
    if value.size == 2:
        return bool(value[0]), bool(value[1])
    return False, False


def thermionic_contact_on(conditions, side=None):
    """True when conditions.schottky_thermionic_emission_contact is on at side
    ('left' or 'right'), or at either contact when side is None."""
    left, right = thermionic_contact_sides(conditions)
    if side is None:
        return left or right
    return left if side == 'left' else right


def is_schottky_side(conditions, side):
    """True when the contact at side is pinned to a band edge (EFs_ref Ec or Ev)."""
    from .geometry import surface_EF_reference
    try:
        reference = surface_EF_reference(conditions, side)
    except (ValueError, KeyError, AttributeError):
        return False
    return reference in ('Ec', 'Ev')


def thermionic_contact_carriers(conditions, side):
    """Boolean mask over the carriers (carrier_list order): the band carriers whose
    contact velocity at side is derived from thermionic emission."""
    carriers = carrier_list(0.0, 0.0, 1.0, 1.0, conditions)
    if not (thermionic_contact_on(conditions, side) and is_schottky_side(conditions, side)):
        return np.zeros(carriers.K, dtype=bool)
    return np.asarray(carriers.is_band, dtype=bool).copy()


def _thermal_masses(conditions, num_carriers):
    masses = np.full(num_carriers, np.nan)
    if 'carrier_mstar_th' in conditions:
        given = np.asarray(conditions.carrier_mstar_th, dtype=float).ravel()
        masses[:min(given.size, num_carriers)] = given[:num_carriers]
    return masses


def richardson_constants(conditions, carriers):
    """Richardson constant A* (A/cm2/K2) of every carrier of carriers (a
    carrier_list Struct): d3rp.barrier.richardson_constant of the band
    carriers (the given schottky_richardson_A_cm2K2 or
    schottky_richardson_hole_A_cm2K2 when present, else A0 *
    carrier_mstar_th); NaN for localized carriers."""
    masses = _thermal_masses(conditions, carriers.K)
    constants = np.full(carriers.K, np.nan)
    for k in range(carriers.K):
        if bool(carriers.is_band[k]):
            constants[k] = richardson_constant(conditions, 'electron' if bool(carriers.is_electron[k]) else 'hole',
                                               masses[k])
    return constants


def thermionic_contact_velocity(conditions, carriers):
    """Richardson velocity A* T^2 / (q N) (cm/s) of every carrier of carriers (a
    carrier_list Struct at T_anneal, carriers.N its effective densities of
    states); NaN for localized carriers."""
    T = float(conditions.T_anneal)
    return richardson_constants(conditions, carriers) * T ** 2 / (ELEMENTARY_CHARGE_C * np.asarray(carriers.N, dtype=float))


def image_force_coefficient_eV(conditions):
    """sqrt(q * 100 / (4 pi eps_r eps0)): the image-force lowering (eV) is this
    times sqrt(F) with F in V/cm (eps_r = conditions.schottky_ifl_eps_r)."""
    return _image_force_coefficient_eV(float(np.asarray(conditions.schottky_ifl_eps_r, dtype=float).ravel()[0]))


def image_force_factor(bc, phi_surface, phi_inner, h_cm, kT):
    """Image-force lowering of the Robin velocities of one contact.

    bc.image_force_charge (one entry per species, the carrier charge of the
    species with a thermionic contact, 0 for the others) and
    bc.image_force_coefficient_eV; phi = psi/kT at the contact node and the
    next node, h_cm the first cell.  Returns (factor, dln_factor_dphi_inner,
    dln_factor_dphi_surface), arrays over the species: factor =
    exp(dphi/kT), 1 where the charge is 0."""
    charge = np.asarray(bc.image_force_charge, dtype=float)
    field = -charge * kT * (phi_inner - phi_surface) / h_cm               # V/cm, > 0: a barrier maximum at the metal
    root = np.sqrt(field ** 2 + IMAGE_FORCE_FIELD_FLOOR_V_CM ** 2)
    # F+ = (F + root)/2, written for F < 0 as F0^2/(2 (root - F)): the sum
    # cancels to 0 in floating point once |F| is above ~1e8 F0 (a field
    # that pushes the carrier into the metal), and dF+/dF / sqrt(F+) was
    # then 0/0
    positive_field = np.where(field >= 0, 0.5 * (field + root),
                              0.5 * IMAGE_FORCE_FIELD_FLOOR_V_CM ** 2 / (root - np.minimum(field, 0.0)))
    scale = bc.image_force_coefficient_eV / kT
    ln_factor = scale * np.sqrt(positive_field)
    # d ln(factor)/dF = scale (1 + F/root)/(4 sqrt(F+)) = scale sqrt(F+)/(2 root)
    dln_dfield = scale * 0.5 * np.sqrt(positive_field) / root
    active = charge != 0
    ln_factor = np.where(active, ln_factor, 0.0)
    dln_dfield = np.where(active, dln_dfield, 0.0)
    dfield_dphi_inner = -charge * kT / h_cm
    return np.exp(ln_factor), dln_dfield * dfield_dphi_inner, -dln_dfield * dfield_dphi_inner


def contact_setup(conditions, side, carriers, model):
    """Velocities (cm/s, one per carrier; NaN where not derived) and the
    image-force fields of the bc of one contact: (velocity, image_force_charge
    (one per species), coefficient_eV)."""
    derived = thermionic_contact_carriers(conditions, side)
    velocity = np.full(carriers.K, np.nan)
    charge = np.zeros(model.Ns)
    if not np.any(derived):
        return velocity, charge, 0.0
    velocity[derived] = thermionic_contact_velocity(conditions, carriers)[derived]
    for i in range(model.Ns):
        k = int(model.carrier[i])
        if k >= 0 and derived[k]:
            charge[i] = float(carriers.q[k])
    return velocity, charge, image_force_coefficient_eV(conditions)


def thermionic_contact_problems(conditions):
    """Pre-run checks of the thermionic contact: (errors, warnings, notes),
    lists of messages."""
    errors = []
    warnings = []
    notes = []
    switch = conditions.get(SWITCH_FIELD, None)
    try:
        carriers = carrier_list(0.0, 0.0, 1.0, 1.0, conditions)
    except (ValueError, KeyError, AttributeError, TypeError, IndexError):
        return errors, warnings, notes
    names = list(carriers.names)
    is_band = np.asarray(carriers.is_band, dtype=bool)
    schottky_sides = [side for side in ('left', 'right') if is_schottky_side(conditions, side)]
    if switch is not None:
        value = np.asarray(switch).ravel()
        if value.size not in (1, 2) or not all(isinstance(v, (bool, np.bool_)) or v in (0, 1) for v in value):
            errors.append(f'conditions.{SWITCH_FIELD} must be true or false, or a [left, right] pair of them')
            return errors, warnings, notes
    for side in schottky_sides:
        if not thermionic_contact_on(conditions, side):
            field = f'carrier_surface_velocity_{side}_cm_s'
            if field not in conditions:
                continue
            velocity = np.asarray(conditions[field], dtype=float).ravel()
            given = [names[k] for k in range(min(velocity.size, len(names))) if is_band[k]
                     and np.isfinite(velocity[k if velocity.size > 1 else 0])]
            if given:
                notes.append(f'the band carrier velocities at the Schottky contact ({side}) are given by hand in '
                             f'conditions.{field} ({", ".join(given)}); {SWITCH_FIELD} = true derives them from '
                             'thermionic emission over the image-force lowered barrier')
    if not thermionic_contact_on(conditions):
        return errors, warnings, notes
    if not schottky_sides:
        warnings.append(f'conditions.{SWITCH_FIELD} is on but neither contact is a Schottky contact (EFs_ref Ec or '
                        'Ev): it has no effect')
        return errors, warnings, notes
    for side in ('left', 'right'):
        if np.asarray(switch).size == 2 and thermionic_contact_on(conditions, side) and side not in schottky_sides:
            warnings.append(f'conditions.{SWITCH_FIELD} is on at the {side} contact, which is not a Schottky contact '
                            '(EFs_ref Ec or Ev): it has no effect there')
    sides = [side for side in schottky_sides if thermionic_contact_on(conditions, side)]
    if not sides:
        return errors, warnings, notes
    eps_r = np.asarray(conditions.get('schottky_ifl_eps_r', []), dtype=float).ravel()
    if eps_r.size != 1 or not np.isfinite(eps_r[0]) or eps_r[0] <= 0:
        errors.append(f'{SWITCH_FIELD} needs conditions.schottky_ifl_eps_r (the relative permittivity of the '
                      'image-force lowering), one positive number')
    has_richardson = 'schottky_richardson_A_cm2K2' in conditions
    if has_richardson:
        richardson = np.asarray(conditions.schottky_richardson_A_cm2K2, dtype=float).ravel()
        if richardson.size != 1 or not np.isfinite(richardson[0]) or richardson[0] <= 0:
            errors.append('conditions.schottky_richardson_A_cm2K2 (the Richardson constant of the electrons) must '
                          'be one positive number')
            has_richardson = False
    has_hole_richardson = 'schottky_richardson_hole_A_cm2K2' in conditions
    if has_hole_richardson:
        hole_richardson = np.asarray(conditions.schottky_richardson_hole_A_cm2K2, dtype=float).ravel()
        if hole_richardson.size != 1 or not np.isfinite(hole_richardson[0]) or hole_richardson[0] <= 0:
            errors.append('conditions.schottky_richardson_hole_A_cm2K2 (the Richardson constant of the holes) must '
                          'be one positive number')
            has_hole_richardson = False
    masses = _thermal_masses(conditions, carriers.K)
    is_electron = np.asarray(carriers.is_electron, dtype=bool)
    for k in range(carriers.K):
        if not is_band[k]:
            continue
        uses_mass = not (has_richardson if is_electron[k] else has_hole_richardson)
        if uses_mass and not (np.isfinite(masses[k]) and masses[k] > 0):
            errors.append(f'{SWITCH_FIELD} needs the thermal mass carrier_mstar_th of the band carrier {names[k]} '
                          '(one positive number) for its Richardson velocity')
        if is_electron[k] and has_richardson and np.isfinite(masses[k]) and masses[k] > 0:
            from_mass = FREE_ELECTRON_RICHARDSON_A_CM2K2 * masses[k]
            mismatch = abs(richardson[0] / from_mass - 1)
            if mismatch > RICHARDSON_MISMATCH_WARNING:
                warnings.append(f'the Richardson constant schottky_richardson_A_cm2K2 = {richardson[0]:g} A/cm2/K2 '
                                f'differs by {100 * mismatch:.0f} % from 120.17 * carrier_mstar_th = {from_mass:.3g} '
                                f'of {names[k]}; the thermionic contact uses the given value')
    for side in sides:
        field = f'carrier_surface_velocity_{side}_cm_s'
        velocity = np.full(carriers.K, np.nan)
        if field in conditions:
            given = np.asarray(conditions[field], dtype=float).ravel()
            if given.size == 1:
                velocity[:] = given[0]
            elif given.size == carriers.K:
                velocity = given
            else:
                continue                     # the length check reports it
        for k in range(carriers.K):
            if is_band[k] and not np.isnan(velocity[k]):
                errors.append(f'conditions.{field} gives the band carrier {names[k]} a velocity at the Schottky '
                              f'contact ({side}), where {SWITCH_FIELD} derives it from thermionic emission: set '
                              'that entry to NaN')
            if not is_band[k] and np.isnan(velocity[k]):
                errors.append(f'conditions.{field} must give the localized carrier {names[k]} an explicit velocity '
                              f'at the Schottky contact ({side}) (0 if it cannot cross the contact)')
    return errors, warnings, notes
