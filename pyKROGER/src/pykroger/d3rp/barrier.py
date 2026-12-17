"""Reusable barrier package: one description of a Schottky barrier for a band
carrier at either contact, shared by every barrier mechanism.

A barrier is a band carrier (electrons or holes) facing a metal contact
(left, x = 0, or right, x = L).  The mechanisms work in the barrier's own
frame, so one code serves every combination:

  - positions run from the contact into the semiconductor (nm); at the right
    contact the nodes are taken in reverse order;
  - energies run in the carrier's own direction from the metal Fermi level,

        energy in the frame = s (E - E_F(metal)),   s = +1 electrons, -1 holes

    (s is the carrier's model.car_sgn), so the barrier b = s (E_band -
    kT phi - E_F(metal)) is positive for both carriers and the carrier's
    quasi-Fermi level in the frame is s (E_F,carrier - E_F(metal)).

Holes are electrons with the energies mirrored, and the right contact is the
left contact with x mirrored.  The mechanisms (pykroger.d3rp.schottky_tunneling
field and thermionic-field emission with feedback, pykroger.d3rp.trap_tunneling
trap-assisted tunneling, pykroger.d3rp.schottky post-processed leakage) take the
frame quantities and the carrier's constants and return carrier fluxes from
the metal; this module maps them back to device nodes and to charge currents
along +x.  The thermionic contact (pykroger.d3rp.thermionic_contact) already
serves both carriers at both contacts through the boundary conditions.

conditions.schottky_barriers (optional) lists the barriers, as text 'left
electron', 'left hole', 'right electron' or 'right hole'; without it the one
barrier is 'left electron', as before.  The carrier's constants:

    electrons  schottky_tunneling_mass, schottky_richardson_A_cm2K2
    holes      schottky_tunneling_mass_hole, schottky_richardson_hole_A_cm2K2

and schottky_ifl_eps_r (image force) for both.  The metal Fermi level of the
left contact is E_F,s(left) - kT phi_s(left) (the surface values of the
boundary conditions); at the right contact it is E_F,s(right) - kT phi_s(right)
+ kT vR, so it follows the bias.

MATLAB twins: D3RP/D3RP_barrier_*.m
"""

import numpy as np

from ..constants import ELEMENTARY_CHARGE_C, FREE_ELECTRON_RICHARDSON_A_CM2K2, VACUUM_PERMITTIVITY_F_M
from ..struct import Struct
from .layer_bands import image_level_shift, node_carrier_energies, node_lnN

SIDES = ('left', 'right')
CARRIERS = ('electron', 'hole')
DEFAULT_BARRIERS = ('left electron',)
BARRIERS_FIELD = 'schottky_barriers'
CONSTANT_FIELDS = {
    'electron': ('schottky_tunneling_mass', 'schottky_richardson_A_cm2K2'),
    'hole': ('schottky_tunneling_mass_hole', 'schottky_richardson_hole_A_cm2K2'),
}


def barrier_names(conditions):
    """The barriers of conditions.schottky_barriers as 'side carrier' text
    (default: 'left electron')."""
    value = conditions.get(BARRIERS_FIELD, None)
    if value is None:
        return list(DEFAULT_BARRIERS)
    if isinstance(value, str):
        value = [value]
    names = [' '.join(str(v).split()).lower() for v in np.atleast_1d(np.asarray(value, dtype=object)).ravel()]
    return [name for name in names if name]


def parse_barrier_name(name):
    """(side, carrier) of a barrier name, or None when it is not one."""
    parts = name.split()
    if len(parts) != 2 or parts[0] not in SIDES or parts[1] not in CARRIERS:
        return None
    return parts[0], parts[1]


def _first_number(conditions, field):
    value = conditions.get(field, None)
    if value is None:
        return np.nan
    array = np.atleast_1d(np.asarray(value, dtype=float)).ravel()
    return float(array[0]) if array.size else np.nan


def carrier_constants(conditions, carrier):
    """mass (m0), eps_r and Richardson constant (A/cm2/K2) of one carrier
    (NaN where conditions does not give them)."""
    mass_field, richardson_field = CONSTANT_FIELDS[carrier]
    return Struct(mass=_first_number(conditions, mass_field),
                  eps_r=_first_number(conditions, 'schottky_ifl_eps_r'),
                  richardson=richardson_constant(conditions, carrier, _thermal_mass(conditions, carrier)))


def _thermal_mass(conditions, carrier):
    """conditions.carrier_mstar_th of the first band carrier of this kind
    (carrier_list order); NaN when not given."""
    from ..carriers import carrier_list
    if 'carrier_mstar_th' not in conditions:
        return np.nan
    carriers = carrier_list(0.0, 0.0, 1.0, 1.0, conditions)
    masses = np.atleast_1d(np.asarray(conditions.carrier_mstar_th, dtype=float)).ravel()
    for k in range(carriers.K):
        if bool(carriers.is_band[k]) and bool(carriers.is_electron[k]) == (carrier == 'electron'):
            return float(masses[k]) if k < masses.size else np.nan
    return np.nan


def richardson_constant(conditions, carrier, thermal_mass):
    """Richardson constant A* (A/cm2/K2) of the band electrons or holes: the
    given schottky_richardson_A_cm2K2 (electrons) or
    schottky_richardson_hole_A_cm2K2 (holes) when present, else A0 times the
    thermal mass / m0 (NaN when that is not given).  Used by the thermionic
    contact and by every barrier."""
    field = CONSTANT_FIELDS[carrier][1]
    if field in conditions:
        return _first_number(conditions, field)
    return FREE_ELECTRON_RICHARDSON_A_CM2K2 * thermal_mass


def image_force_coefficient_eV(eps_r):
    """sqrt(q * 100 / (4 pi eps_r eps0)): the image-force lowering (eV) is this
    times sqrt(F) with F in V/cm."""
    return np.sqrt(ELEMENTARY_CHARGE_C * 100.0 / (4 * np.pi * eps_r * VACUUM_PERMITTIVITY_F_M))


def tunneling_mass(conditions, carrier, field=None):
    """Tunneling mass / m0 of the band electrons or holes: conditions.field
    when given (e.g. trap_field_enhancement_mass_electron), else the barrier's
    schottky_tunneling_mass or schottky_tunneling_mass_hole (NaN when none)."""
    if field is not None and field in conditions:
        return _first_number(conditions, field)
    return _first_number(conditions, CONSTANT_FIELDS[carrier][0])


def make_barrier(model, conditions, name):
    """The description of one barrier ('side carrier')."""
    parsed = parse_barrier_name(name)
    if parsed is None:
        raise ValueError(f'conditions.{BARRIERS_FIELD}: {name!r} is not one of left electron, left hole, '
                         'right electron, right hole')
    side, carrier = parsed
    species = int(model.ie) if carrier == 'electron' else int(model.ih)
    carrier_index = int(np.flatnonzero(np.asarray(model.icar) == species)[0])
    return Struct(name=f'{side} {carrier}', side=side, carrier=carrier, species=species,
                  carrier_index=carrier_index, sign=float(model.car_sgn[carrier_index]),
                  charge=float(model.q[species]), direction=1.0 if side == 'left' else -1.0,
                  constants=carrier_constants(conditions, carrier))


def schottky_barriers(model, conditions):
    """Descriptions of every barrier of conditions.schottky_barriers."""
    return [make_barrier(model, conditions, name) for name in barrier_names(conditions)]


def frame_nodes(barrier, num_nodes):
    """Device node of every frame node (frame node 0 is at the contact)."""
    nodes = np.arange(num_nodes)
    return nodes if barrier.side == 'left' else nodes[::-1]


def frame_positions_nm(barrier, x_cm):
    """Node positions from the contact (nm), in frame order."""
    x_cm = np.asarray(x_cm, dtype=float)
    if barrier.side == 'left':
        return (x_cm - x_cm[0]) * 1e7
    return (x_cm[-1] - x_cm[::-1]) * 1e7


def contact_metal_fermi_level(barrier, bc, kT):
    """The metal Fermi level of the barrier's contact without bias (eV): the
    surface Fermi level of the boundary conditions at the contact potential;
    at the right contact add kT vR (frame_energies)."""
    return bc.EFs - kT * bc.phi


def frame_energies(barrier, model, phi, metal_EF_eV, kT, vR=0.0, lnc=None, delta=None):
    """The barrier b = s (E_band - kT phi - E_F(metal)) at the nodes in frame
    order and, with lnc and delta (the carrier's ln c and degeneracy term at
    every node), the carrier's quasi-Fermi level s (E_F,carrier -
    E_F(metal)).  vR enters at the right contact only."""
    k = barrier.carrier_index
    s = barrier.species
    sign = barrier.sign
    metal = metal_EF_eV if barrier.side == 'left' else metal_EF_eV + kT * vR
    order = frame_nodes(barrier, np.asarray(phi).size)
    # the carrier's level at every node (position-dependent bands, d3rp.layer_bands);
    # the barrier leaves out the image potential (d3rp.image_potential), which
    # the WKB integrals hold as their own exact image term
    level = node_carrier_energies(model)[k]
    image = image_level_shift(model)
    band = sign * (level - metal - kT * phi) if image is None else sign * (level - image[k] - metal - kT * phi)
    if lnc is None:
        return band[order], None
    quasi_fermi = sign * (level - kT * phi + model.car_sgn[k] * kT * (lnc[s] - node_lnN(model, [s])[0] + delta[s])
                          - metal)
    return band[order], quasi_fermi[order]


def device_faces(barrier, frame_values, num_faces):
    """Values at the frame faces 0, 1, ... (frame face 0 next to the contact)
    placed at their device faces (num_faces values, 0 where the frame does
    not reach)."""
    values = np.asarray(frame_values, dtype=float)
    device = np.zeros(num_faces)
    count = values.size
    if barrier.side == 'left':
        device[:count] = values
    else:
        device[num_faces - count:] = values[::-1]
    return device


def device_face_current(barrier, face_flux, num_faces, e):
    """Charge current along +x (A/cm2) at every device face of the carriers
    that cross the frame faces 0, 1, ... going away from the contact
    (face_flux, 1/(cm2 s)); e the elementary charge (C)."""
    return device_faces(barrier, barrier.charge * barrier.direction * e * np.asarray(face_flux, dtype=float),
                        num_faces)


def device_face_flux(barrier, face_flux, num_faces):
    """Carrier particle flux along +x (1/(cm2 s)) at every device face, from the
    flux across the frame faces going away from the contact."""
    return device_faces(barrier, barrier.direction * np.asarray(face_flux, dtype=float), num_faces)


def charge_current(barrier, carrier_current_A_cm2):
    """Charge current along +x (A/cm2) of a carrier current from the metal into
    the semiconductor, given as e times the carrier flux (A/cm2)."""
    return barrier.charge * barrier.direction * carrier_current_A_cm2


def profile_frame(barrier, profile, conditions, E_ref):
    """Positions (um, from the contact) and band (eV, frame) of one stored
    profile (D3RP postprocess: x_um, EC, EV on the bands' scale) for
    post-processing; None where the contact's surface Fermi level is not pinned
    to a band edge (conditions.EFs_ref 'Ec' or 'Ev').  The metal Fermi level of
    the left contact is E_ref; at the right contact it is the pinned surface
    Fermi level of the last node (EC - EFs_right_eV or EV + EFs_right_eV)."""
    from .geometry import surface_EF_reference
    reference = surface_EF_reference(conditions, barrier.side)
    if reference not in ('Ec', 'Ev'):
        return None
    EC = np.asarray(profile.EC, dtype=float)
    EV = np.asarray(profile.EV, dtype=float)
    x_um = np.asarray(profile.x_um, dtype=float)
    if barrier.side == 'left':
        metal_EF = E_ref
    else:
        pinned_value = float(conditions.EFs_right_eV)
        metal_EF = EC[-1] - pinned_value if reference == 'Ec' else EV[-1] + pinned_value
    edge = EC if barrier.carrier == 'electron' else EV
    band = barrier.sign * (edge - metal_EF)
    if barrier.side == 'left':
        return x_um, band
    return (x_um[-1] - x_um)[::-1], band[::-1]


def barrier_problems(model_or_none, conditions):
    """Errors in conditions.schottky_barriers and the carriers' constants, for
    the problem checker (the features that use the barriers check the rest)."""
    errors = []
    value = conditions.get(BARRIERS_FIELD, None)
    if value is None:
        return errors
    names = barrier_names(conditions)
    if not names:
        errors.append(f'conditions.{BARRIERS_FIELD} is empty: leave it out for the left electron barrier')
    seen = set()
    for name in names:
        parsed = parse_barrier_name(name)
        if parsed is None:
            errors.append(f'conditions.{BARRIERS_FIELD}: {name!r} is not one of left electron, left hole, '
                          'right electron, right hole')
            continue
        if name in seen:
            errors.append(f'conditions.{BARRIERS_FIELD} names {name!r} twice')
        seen.add(name)
    return errors
