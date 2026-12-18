"""Interface definition files and where a wafer places them.

MATLAB: D3RP/D3RP_interface_fields.m, D3RP_interface_load.m,
D3RP_interface_save.m, D3RP_interface_conditions.m and the files they name.

An interface file (format "KROGER interface 1", read and written by KROGER
and pyKROGER) describes one specific interface: the two materials on either
side, and what belongs to the interface itself.  The same two materials with
another orientation or termination are another interface, with a file of its
own.  Its fields:

  name, description, sources   text
  orientation, termination     text that says which interface this is (for
                               example '(001)' and 'O-terminated'); not read
                               by the solver
  materials                    [front side, back side]: material names
                               (material.name).  At a contact the outer side
                               is the metal or the ambient, any text (for
                               example 'Ni' or 'ambient')
  dipoles                      fixed interface dipoles, a list of
    name                       label
    count_cm2                  number of dipoles per area (cm^-2); one dipole
                               is one positive and one negative charge
    separation_nm              length of each dipole (nm): the distance
                               between its two charges, > 0 with the
                               positive charge toward the back side
    charge_e                   charge of each end (e, default 1)
    eps_r                      relative permittivity across the dipole
                               (default that of the back side; at a
                               contact, that of the semiconductor)
  states                       electronic states of the interface: entries
                               of conditions.interface_defects
                               (pykroger.d3rp.interface_states) without
                               their location
  sites, sheet_species,        sheet species that exist only on the
  reactions, reservoir,        interface, their reactions with the species
  metal_mu_eV,                 at the face (X@face), on either side of a
  blocked_species              boundary between layers (X@front, X@back),
                               the metal and the ambient, and the species
                               that cross a boundary only by those
                               reactions: the fields of a
                               conditions.interfaces entry
                               (pykroger.d3rp.interface_reactions) without
                               its location.  front and back are the sides
                               of the file's materials pair
  transport                    how the carriers cross the interface:
    model                      between two layers 'thermionic' (default:
                               thermionic emission of the band carriers over
                               the band step, pykroger.d3rp.assemble) or
                               'drift_diffusion'.  At a contact
                               'thermionic' (default; a Schottky contact
                               only, EFs_ref 'Ec' or 'Ev' at that side: the
                               band carriers cross by thermionic emission
                               over the image-force lowered barrier,
                               pykroger.d3rp.thermionic_contact),
                               'equilibrium' (the carriers at the contact
                               node are held at their equilibrium with the
                               metal) or 'surface_velocity' (each carrier
                               exchanges with the metal at the velocity in
                               surface_velocity_cm_s)
    surface_velocity_cm_s      at a contact, one velocity (cm/s) per carrier
                               (or one for all): for 'surface_velocity', and
                               for the localized carriers under 'thermionic'
                               (NaN for the band carriers there; 0 for a
                               carrier that cannot cross)
    richardson_A_cm2K2,        at a 'thermionic' contact, the Richardson
    richardson_hole_A_cm2K2    constants of the band electrons and holes
                               (A/cm2/K2; default 120.17 * carrier_mstar_th)
    image_force_eps_r          at a 'thermionic' contact, the relative
                               permittivity of the image-force lowering
                               (needed there, here or in the conditions)
                               A contact without transport keeps the
                               transport of the conditions.  The barrier
                               height of a contact stays in the conditions
                               (EFs_left_eV / EFs_right_eV).

There is no band offset field.  The band offset of an interface between two
layers is the difference of the electron affinities of the two materials
(pykroger.d3rp.material_files) plus the step of the interface's fixed
dipoles, (count_cm2) q (charge_e) (separation_nm) / (eps0 eps_r) for each:
electrons on the side of the positive charges are lower in energy by that
step.  Different orientations of one pair of materials differ through their
dipoles.  The running offset also moves with the charge of the interface
states, which the solver computes.

A script loads an interface into a variable (:func:`load_interface`), may
change its values in memory and runs with it; :func:`save_interface` writes
a changed interface to a new file and refuses to overwrite a file unless
asked to (overwrite=True).  The interfaces are a separate variable, a dict
{name: interface} (or a list), never stored in the conditions.

Where they go: conditions.layer_interfaces, a list of entries
  interface    the interface name (interface.name)
  location     'left' (the front contact), 'right' (the back face) or
               [front layer name, back layer name] (two neighbouring layers)
The layers must name materials.  The materials of the interface must be
those of the layers on either side (at a contact, the semiconductor side);
an interface placed the other way round (its back side in front) is used
with its dipoles reversed.

:func:`interface_conditions` builds the conditions of a run from the
conditions, the materials and the interfaces: first those of
pykroger.d3rp.material_conditions, then for each placed interface
  front contact   its states as conditions.interface_defects at 'left' and
                  its sheet species, reactions and fixed dipoles as one
                  conditions.interfaces entry at 'left' (a fixed dipole is a
                  dipole sheet species with no reactions, all of its sites
                  filled)
  back face       the same at 'right': its states as
                  conditions.interface_defects at 'right', and its sheet
                  species, reactions and fixed dipoles as one
                  conditions.interfaces entry at 'right'
  either contact  its transport: 'thermionic' turns
                  conditions.schottky_thermionic_emission_contact on at that
                  contact (a [left, right] pair) and sets the shared
                  schottky_richardson_A_cm2K2, schottky_richardson_hole_A_cm2K2
                  and schottky_ifl_eps_r it gives; surface_velocity_cm_s goes
                  to carrier_surface_velocity_<side>_cm_s; 'equilibrium'
                  leaves the contact velocities out (equilibrium at the
                  contact node).  The conditions must not give that contact's
                  transport too.
  between layers  its states as conditions.interface_defects at the
                  boundary; its sheet species, reactions and blocked species
                  as one conditions.interfaces entry at the boundary (placed
                  the other way round, X@front and X@back swap); its dipoles
                  step the electron affinity of every
                  layer on the far side of the interface from the reference
                  layer; with transport 'thermionic' the band carriers cross
                  the boundary by thermionic emission
                  (conditions.heterojunction_thermionic_boundaries).
The entries it adds carry from_interface (the interface name), and the
contact transport fields it adds are listed in
conditions.contact_transport_fields_added, so a later call removes them
before it builds the conditions again.  Without
conditions.layer_interfaces nothing changes.
"""

import copy
import os

import numpy as np

from ..io import data_path, read_kroger_json, write_kroger_json
from ..struct import Struct
from .material_files import (CONTACT_TRANSPORT_ADDED, CONTACT_TRANSPORT_SWITCH_BEFORE, layer_material_names,
                             layers_name_materials, material_conditions, strip_contact_transport)
from .thermionic_contact import SWITCH_FIELD, is_schottky_side, thermionic_contact_sides

INTERFACE_FORMAT = 'KROGER interface 1'
DESCRIPTION_FIELDS = ('format', 'name', 'description', 'sources', 'orientation', 'termination')
CONTENT_FIELDS = ('materials', 'dipoles', 'states', 'sites', 'sheet_species', 'reactions', 'reservoir',
                  'metal_mu_eV', 'blocked_species', 'transport')
INTERFACE_FIELDS = DESCRIPTION_FIELDS + CONTENT_FIELDS
DIPOLE_FIELDS = ('name', 'count_cm2', 'separation_nm', 'charge_e', 'eps_r')
REACTION_FIELDS = ('sites', 'sheet_species', 'reactions', 'reservoir', 'metal_mu_eV', 'blocked_species')
TRANSPORT_MODELS = ('thermionic', 'drift_diffusion')
CONTACT_TRANSPORT_MODELS = ('thermionic', 'equilibrium', 'surface_velocity')
TRANSPORT_FIELDS = ('model', 'surface_velocity_cm_s', 'richardson_A_cm2K2', 'richardson_hole_A_cm2K2',
                    'image_force_eps_r')
CONTACT_ONLY_TRANSPORT_FIELDS = TRANSPORT_FIELDS[1:]
# transport field of the interface file -> the shared conditions field it sets
CONTACT_GLOBAL_FIELDS = (('richardson_A_cm2K2', 'schottky_richardson_A_cm2K2'),
                         ('richardson_hole_A_cm2K2', 'schottky_richardson_hole_A_cm2K2'),
                         ('image_force_eps_r', 'schottky_ifl_eps_r'))
LEFT = 'left'
RIGHT = 'right'
RESOLVED = 'layer_interfaces_resolved'


def _empty(value):
    return value is None or (isinstance(value, (list, tuple, np.ndarray)) and np.size(value) == 0)


def _get(item, name, default=None):
    value = item.get(name, default) if isinstance(item, dict) else getattr(item, name, default)
    return default if _empty(value) else value


def _as_list(value):
    if _empty(value):
        return []
    if isinstance(value, dict):
        return [value]
    return list(value)


def interface_path(path):
    """The file of an interface: the path itself, or a bare name (with or
    without .json) in the pyKROGER data folder data/interfaces."""
    path = str(path)
    if os.path.exists(path):
        return path
    for candidate in (data_path('interfaces', path), data_path('interfaces', path + '.json')):
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(f'interface file {path} not found (nor in the pyKROGER data folder data/interfaces)')


def _check_fields(interface, where):
    unknown = [field for field in interface if field not in INTERFACE_FIELDS]
    if unknown:
        raise ValueError(f'{where}: {", ".join(unknown)} '
                         f'{"is not a field" if len(unknown) == 1 else "are not fields"} of an interface '
                         f'(the fields are {", ".join(INTERFACE_FIELDS)}; there is no band offset field: the '
                         f'offset comes from the electron affinities of the materials and the dipoles)')
    if _empty(_get(interface, 'name')):
        raise ValueError(f'{where}: an interface needs a name')
    materials = _get(interface, 'materials')
    names = [materials] if isinstance(materials, str) else list(materials or [])
    if len(names) != 2 or any(not str(name) for name in names):
        raise ValueError(f'{where}: materials must be a pair [front side, back side] of names')
    for m, dipole in enumerate(_as_list(_get(interface, 'dipoles'))):
        bad = [field for field in dipole if field not in DIPOLE_FIELDS]
        if bad:
            raise ValueError(f'{where}: dipoles[{m}]: {", ".join(bad)} is not a dipole field (the fields are '
                             f'{", ".join(DIPOLE_FIELDS)}; the number of dipoles and their length are separate '
                             f'inputs)')
        for field in ('count_cm2', 'separation_nm'):
            if _get(dipole, field) is None:
                raise ValueError(f'{where}: dipoles[{m}] needs {field}')
        if float(_get(dipole, 'count_cm2')) < 0:
            raise ValueError(f'{where}: dipoles[{m}].count_cm2 must not be negative (the sign of the dipole is '
                             f'that of separation_nm)')
    transport = _get(interface, 'transport')
    if transport is not None:
        bad = [field for field in transport if field not in TRANSPORT_FIELDS]
        if bad:
            raise ValueError(f'{where}: transport.{", transport.".join(bad)} '
                             f'{"is not a field" if len(bad) == 1 else "are not fields"} of the transport (the '
                             f'fields are {", ".join(TRANSPORT_FIELDS)})')
        model = str(_get(transport, 'model', 'thermionic'))
        models = TRANSPORT_MODELS + CONTACT_TRANSPORT_MODELS[1:]
        if model not in models:
            raise ValueError(f"{where}: transport.model must be {', '.join(models[:-1])} or {models[-1]}")
        for field in ('richardson_A_cm2K2', 'richardson_hole_A_cm2K2', 'image_force_eps_r'):
            value = _get(transport, field)
            if value is not None:
                value = np.asarray(value, dtype=float).ravel()
                if value.size != 1 or not np.isfinite(value[0]) or value[0] <= 0:
                    raise ValueError(f'{where}: transport.{field} must be one positive number')


def load_interface(path):
    """Load an interface file into a Struct."""
    path = interface_path(path)
    interface = read_kroger_json(path)
    if not str(interface.get('format', '')).startswith('KROGER interface'):
        raise ValueError(f'{path} is not an interface file (format "{INTERFACE_FORMAT}")')
    _check_fields(interface, path)
    interface.materials = [str(name) for name in interface.materials]
    return interface


def save_interface(path, interface, overwrite=False):
    """Save an interface (a Struct of :func:`load_interface` or one made in
    memory) as an interface file.  An existing file is not overwritten
    unless overwrite=True."""
    path = str(path)
    if os.path.exists(path) and not overwrite:
        raise FileExistsError(f'save_interface: {path} already exists; save under a new name, or pass '
                              f'overwrite=True to replace it')
    _check_fields({key: value for key, value in dict(interface).items() if key != 'format'}, 'save_interface')
    out = Struct(format=INTERFACE_FORMAT)
    for field in INTERFACE_FIELDS[1:]:
        value = _get(interface, field)
        if value is not None:
            out[field] = copy.deepcopy(value)
    write_kroger_json(path, out)


def _interface_dict(interfaces):
    """{name: interface} of a dict or a list of interfaces."""
    if interfaces is None:
        return {}
    if isinstance(interfaces, dict) and not ('name' in interfaces and 'materials' in interfaces):
        out = {}
        for key, interface in interfaces.items():
            name = str(_get(interface, 'name', key))
            if name != str(key):
                raise ValueError(f'interfaces: the entry {key} holds the interface named {name}; the key must be '
                                 f'the interface name')
            out[name] = interface
        return out
    items = [interfaces] if isinstance(interfaces, dict) else list(interfaces)
    out = {}
    for interface in items:
        name = str(_get(interface, 'name', ''))
        if not name:
            raise ValueError('interfaces: every interface needs a name (interface.name)')
        if name in out:
            raise ValueError(f'interfaces: two interfaces are named {name}')
        out[name] = interface
    return out


def layers_place_interfaces(conditions):
    """True when the conditions place interfaces (conditions.layer_interfaces)."""
    value = conditions.get('layer_interfaces') if isinstance(conditions, dict) else \
        getattr(conditions, 'layer_interfaces', None)
    return not _empty(value)


def interface_placements(conditions):
    """The placed interfaces: a list of Structs with interface (name) and
    boundary b (the number of layers in front of it: 0 the front contact,
    n the back face)."""
    source = conditions.layers
    layer_names = [str(_get(layer, 'name', f'layer {k + 1}')) for k, layer in enumerate(source)]
    count = len(source)
    out = []
    taken = {}
    for m, entry in enumerate(_as_list(conditions.get('layer_interfaces'))):
        name = _get(entry, 'interface')
        if name is None:
            raise ValueError(f'conditions.layer_interfaces[{m}] needs interface (the interface name)')
        location = _get(entry, 'location')
        if isinstance(location, str) and location.strip().lower() in (LEFT, RIGHT):
            boundary = 0 if location.strip().lower() == LEFT else count
        else:
            pair = [str(value) for value in _as_list(location)] if not isinstance(location, str) else []
            if len(pair) != 2:
                raise ValueError(f"conditions.layer_interfaces[{m}].location must be 'left', 'right' or a pair "
                                 f"[front layer name, back layer name]")
            if pair[0] not in layer_names or pair[1] not in layer_names:
                missing = pair[0] if pair[0] not in layer_names else pair[1]
                raise ValueError(f'conditions.layer_interfaces[{m}]: there is no layer named {missing} (the '
                                 f'layers are {", ".join(layer_names)})')
            front = layer_names.index(pair[0])
            if layer_names.index(pair[1]) != front + 1:
                raise ValueError(f'conditions.layer_interfaces[{m}]: the layers {pair[0]} and {pair[1]} are not '
                                 f'neighbours in that order')
            boundary = front + 1
        if boundary in taken:
            raise ValueError(f'conditions.layer_interfaces[{m}]: that boundary already has the interface '
                             f'{taken[boundary]}')
        taken[boundary] = str(name)
        out.append(Struct(interface=str(name), boundary=boundary))
    return out


def _side_materials(conditions, boundary):
    """[front side, back side] material names at a boundary (None outside the wafer)."""
    source = conditions.layers
    front = layer_material_names(source[boundary - 1], boundary - 1)[-1] if boundary > 0 else None
    back = layer_material_names(source[boundary], boundary)[0] if boundary < len(source) else None
    return front, back


def _orientation(interface, front, back, boundary, count):
    """+1 when the interface is placed as its file reads, -1 when reversed;
    an error when its materials are not those of the layers."""
    pair = [str(name) for name in interface.materials]
    label = f'the interface {_get(interface, "name")}'
    if boundary == 0:
        if pair[1] == back:
            return 1
        if pair[0] == back:
            return -1
        raise ValueError(f'{label} is placed at the front contact on {back}, and its materials are '
                         f'{pair[0]} and {pair[1]}')
    if boundary == count:
        if pair[0] == front:
            return 1
        if pair[1] == front:
            return -1
        raise ValueError(f'{label} is placed at the back face on {front}, and its materials are '
                         f'{pair[0]} and {pair[1]}')
    if pair == [front, back]:
        return 1
    if pair == [back, front]:
        return -1
    raise ValueError(f'{label} ({pair[0]} / {pair[1]}) is placed between layers of {front} and {back}')


def check_interface_materials(conditions, interfaces):
    """The messages (list of text) of placed interfaces whose materials are
    not those of the layers, or that are not among the interfaces given."""
    messages = []
    if not layers_place_interfaces(conditions):
        return messages
    if not layers_name_materials(conditions):
        return ['conditions.layer_interfaces places interfaces, and the layers name no materials: an interface '
                'is checked against the materials of the layers on either side (layers[].material)']
    table = _interface_dict(interfaces)
    count = len(conditions.layers)
    for placed in interface_placements(conditions):
        if placed.interface not in table:
            messages.append(f'the interface {placed.interface} is not among the interfaces given '
                            f'({", ".join(table) or "none"})')
            continue
        front, back = _side_materials(conditions, placed.boundary)
        try:
            _orientation(table[placed.interface], front, back, placed.boundary, count)
        except ValueError as error:
            messages.append(str(error))
    return messages


def _strip(conditions):
    """Remove what an earlier interface_conditions added (in place)."""
    for field in ('interface_defects', 'interfaces'):
        entries = _as_list(conditions.get(field))
        kept = [entry for entry in entries if _get(entry, 'from_interface') is None]
        if kept:
            conditions[field] = kept
        elif field in conditions:
            del conditions[field]
    conditions.pop('heterojunction_thermionic_boundaries', None)
    conditions.pop(RESOLVED, None)
    strip_contact_transport(conditions)


def _same_value(a, b):
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    return a.shape == b.shape and bool(np.all((a == b) | (np.isnan(a) & np.isnan(b))))


def _contact_transport(conditions, side, transport, label):
    """Write the transport of an interface file at a contact into the
    conditions (in place) and record what it added (strip_contact_transport
    undoes it).  Each value has one place: a side whose transport the
    conditions already give is an error."""
    model = str(_get(transport, 'model', 'thermionic'))
    if model not in CONTACT_TRANSPORT_MODELS:
        raise ValueError(f"{label} is a contact: its transport.model must be "
                         f"{', '.join(CONTACT_TRANSPORT_MODELS[:-1])} or {CONTACT_TRANSPORT_MODELS[-1]}")
    added = list(_as_list(conditions.get(CONTACT_TRANSPORT_ADDED)))
    velocity_field = f'carrier_surface_velocity_{side}_cm_s'
    left_on, right_on = thermionic_contact_sides(conditions)
    side_on = left_on if side == LEFT else right_on
    if velocity_field in conditions or side_on:
        given = velocity_field if velocity_field in conditions else f'{SWITCH_FIELD} (on at the {side} contact)'
        raise ValueError(f'{label} gives the transport of the {side} contact, which the conditions also give '
                         f'(conditions.{given}): give it in one place')
    velocity = _get(transport, 'surface_velocity_cm_s')
    if model == 'thermionic':
        if not is_schottky_side(conditions, side):
            raise ValueError(f"{label}: transport 'thermionic' needs a Schottky contact (EFs_ref 'Ec' or 'Ev' at "
                             f'the {side} side)')
    else:
        for field in ('richardson_A_cm2K2', 'richardson_hole_A_cm2K2', 'image_force_eps_r'):
            if _get(transport, field) is not None:
                raise ValueError(f"{label}: transport.{field} belongs to the 'thermionic' transport, not to "
                                 f"'{model}'")
    if model == 'surface_velocity' and velocity is None:
        raise ValueError(f"{label}: transport 'surface_velocity' needs surface_velocity_cm_s (one velocity per "
                         f'carrier, or one for all)')
    if model == 'equilibrium' and velocity is not None:
        raise ValueError(f"{label}: transport 'equilibrium' takes no surface_velocity_cm_s")
    if velocity is not None:
        values = np.asarray(velocity, dtype=float).ravel()
        conditions[velocity_field] = float(values[0]) if values.size == 1 else values.tolist()
        added.append(velocity_field)
    if model == 'thermionic':
        if SWITCH_FIELD in conditions and CONTACT_TRANSPORT_SWITCH_BEFORE not in conditions \
                and SWITCH_FIELD not in added:
            conditions[CONTACT_TRANSPORT_SWITCH_BEFORE] = copy.deepcopy(conditions[SWITCH_FIELD])
        elif SWITCH_FIELD not in conditions:
            added.append(SWITCH_FIELD)
        conditions[SWITCH_FIELD] = [True, right_on] if side == LEFT else [left_on, True]
        for own, field in CONTACT_GLOBAL_FIELDS:
            value = _get(transport, own)
            if value is None:
                continue
            value = float(np.asarray(value, dtype=float).ravel()[0])
            if field in conditions:
                if not _same_value(conditions[field], value):
                    raise ValueError(f'{label}: transport.{own} = {value:g} differs from conditions.{field} = '
                                     f'{np.asarray(conditions[field], dtype=float).ravel()[0]:g} (one value for '
                                     f'both contacts): give it in one place')
                continue
            conditions[field] = value
            added.append(field)
    if added:
        conditions[CONTACT_TRANSPORT_ADDED] = added


def _layer_eps_r(conditions, k):
    value = _get(conditions.layers[k], 'eps_r')
    if value is None:
        return float(conditions.eps_r)
    return float(np.atleast_1d(value)[0])


def _dipole_step_eV(dipoles, sign, eps_r_default, conditions):
    """Electron energy on the front side minus that on the back side (eV)
    from fixed dipoles (positive charges toward the back lower the back side)."""
    step = 0.0
    for dipole in dipoles:
        eps_r = float(_get(dipole, 'eps_r', eps_r_default))
        step += (float(_get(dipole, 'count_cm2')) * float(_get(dipole, 'charge_e', 1.0))
                 * float(conditions.q) * float(_get(dipole, 'separation_nm')) * 1e-7 / (float(conditions.eps0) * eps_r))
    return sign * step


def interface_conditions(conditions, materials, interfaces):
    """The conditions of a run whose layers place interfaces (see the module
    text): those of material_conditions with what the interfaces add.  The
    conditions of material_conditions when none is placed."""
    if not layers_place_interfaces(conditions):
        return material_conditions(conditions, materials)
    messages = check_interface_materials(conditions, interfaces)
    if messages:
        raise ValueError(messages[0])
    out = material_conditions(conditions, materials)
    if out is conditions:
        out = Struct(copy.deepcopy(dict(conditions)))
    _strip(out)
    table = _interface_dict(interfaces)
    source = out.layers
    count = len(source)
    defects_added = []
    faces_added = []
    thermionic = []
    contact_transport = []
    steps = np.zeros(count + 1)        # electron energy step (front - back) at each boundary, eV
    for placed in interface_placements(out):
        interface = table[placed.interface]
        _check_fields({key: value for key, value in dict(interface).items() if key != 'format'},
                      f'the interface {placed.interface}')
        b = placed.boundary
        front, back = _side_materials(out, b)
        sign = _orientation(interface, front, back, b, count)
        label = f'the interface {placed.interface}'
        states = _as_list(_get(interface, 'states'))
        dipoles = _as_list(_get(interface, 'dipoles'))
        reaction_parts = {field: _get(interface, field) for field in REACTION_FIELDS if _get(interface, field) is not None}
        transport = _get(interface, 'transport')
        model = str(_get(transport, 'model', 'thermionic')) if transport is not None else 'thermionic'
        if 0 < b < count and transport is not None:
            given = [field for field in CONTACT_ONLY_TRANSPORT_FIELDS if _get(transport, field) is not None]
            if model not in TRANSPORT_MODELS or given:
                raise ValueError(f"{label} is between two layers: its transport is 'thermionic' or "
                                 f"'drift_diffusion' with no other field"
                                 + (f' ({", ".join(given)} are contact fields)' if given else ''))
        if b in (0, count) and transport is not None:
            contact_transport.append((LEFT if b == 0 else RIGHT, transport, label))
        for m, state in enumerate(states):
            if _get(state, 'location') is not None:
                raise ValueError(f'{label}: states[{m}] gives a location; the placement says where it is')
        if b in (0, count) and _get(interface, 'blocked_species') is not None:
            raise ValueError(f'{label}: blocked_species is for an interface between two layers')
        location = LEFT if b == 0 else (RIGHT if b == count else b)
        for state in states:
            entry = Struct(copy.deepcopy(dict(state)))
            entry.location = location
            entry.from_interface = placed.interface
            defects_added.append(entry)
        if b in (0, count):
            sheet = [Struct(copy.deepcopy(dict(sp))) for sp in _as_list(reaction_parts.get('sheet_species'))]
            sites = [Struct(copy.deepcopy(dict(site))) for site in _as_list(reaction_parts.get('sites'))]
            for m, dipole in enumerate(dipoles):
                dipole_name = str(_get(dipole, 'name', f'dipole {m + 1}'))
                count_cm2 = float(_get(dipole, 'count_cm2'))
                site_name = f'{placed.interface} {dipole_name} sites'
                sites.append(Struct(name=site_name, density_cm2=count_cm2))
                species = Struct(name=f'{placed.interface} {dipole_name}', charge=0.0, site=site_name,
                                 initial_cm2=count_cm2, dipole_separation_nm=sign * float(_get(dipole, 'separation_nm')),
                                 dipole_charge_e=float(_get(dipole, 'charge_e', 1.0)))
                if _get(dipole, 'eps_r') is not None:
                    species.dipole_eps_r = float(_get(dipole, 'eps_r'))
                else:
                    species.dipole_eps_r = _layer_eps_r(out, 0 if b == 0 else count - 1)
                sheet.append(species)
            if sheet or sites or reaction_parts.get('reactions') is not None:
                entry = Struct(name=placed.interface, location=location, from_interface=placed.interface)
                if sites:
                    entry.sites = sites
                if sheet:
                    entry.sheet_species = sheet
                for field in ('reactions', 'reservoir', 'metal_mu_eV'):
                    if reaction_parts.get(field) is not None:
                        entry[field] = copy.deepcopy(reaction_parts[field])
                faces_added.append(entry)
        else:
            if any(reaction_parts.get(field) is not None
                   for field in ('sites', 'sheet_species', 'reactions', 'blocked_species')):
                entry = Struct(name=placed.interface, location=location, from_interface=placed.interface)
                for field in REACTION_FIELDS:
                    if reaction_parts.get(field) is not None:
                        entry[field] = copy.deepcopy(reaction_parts[field])
                if sign < 0 and entry.get('reactions') is not None:
                    entry.reactions = [_swap_sides(reaction) for reaction in _as_list(entry.reactions)]
                faces_added.append(entry)
            back_eps_r = _layer_eps_r(out, b) if sign > 0 else _layer_eps_r(out, b - 1)
            steps[b] = _dipole_step_eV(dipoles, sign, back_eps_r, out)
            if model == 'thermionic':
                thermionic.append(b)
    if defects_added:
        out.interface_defects = _as_list(out.get('interface_defects')) + defects_added
    if faces_added:
        out.interfaces = _as_list(out.get('interfaces')) + faces_added
    if thermionic:
        out.heterojunction_thermionic_boundaries = sorted(thermionic)
    for side, transport, label in contact_transport:
        _contact_transport(out, side, transport, label)
    if np.any(steps != 0):
        # electron energy of each layer relative to layer 0 from the dipole
        # steps in front of it, then relative to the reference layer; a layer
        # whose electrons sit higher by s has its electron affinity lower by s
        U = np.concatenate([[0.0], -np.cumsum(steps[1:count])])
        reference_index = _reference_index(out)
        shifts = U - U[reference_index]
        layers = []
        base = float(out.electron_affinity_eV)
        for k, layer in enumerate(source):
            layer = Struct(layer)
            if shifts[k] != 0:
                chi = _get(layer, 'electron_affinity_eV')
                values = np.atleast_1d(np.asarray(base if chi is None else chi, dtype=float)) - shifts[k]
                layer.electron_affinity_eV = float(values[0]) if values.size == 1 else values.tolist()
            layers.append(layer)
        out.layers = layers
    out[RESOLVED] = True
    return out


def _swap_sides(reaction):
    """A reaction of an interface placed the other way round: X@front and
    X@back swap."""
    reaction = Struct(copy.deepcopy(dict(reaction)))
    for field in ('reactant_names', 'product_names'):
        names = _get(reaction, field)
        if names is None:
            continue
        swapped = []
        for text in ([names] if isinstance(names, str) else list(names)):
            name, _, place = str(text).rpartition('@')
            tag = place.strip().lower()
            swapped.append(f'{name}@back' if tag == 'front' else f'{name}@front' if tag == 'back' else str(text))
        reaction[field] = swapped
    return reaction


def _reference_index(conditions):
    source = conditions.layers
    for k in range(len(source) - 1, -1, -1):
        if str(_get(source[k], 'insulator_flag', 'Off')) != 'On':
            return k
    raise ValueError('conditions.layers: every layer is an insulator; one needs to be a semiconductor')


def check_interfaces_resolved(conditions):
    """Refuse conditions that place interfaces and were not built by
    interface_conditions."""
    if layers_place_interfaces(conditions) and not conditions.get(RESOLVED, False):
        raise ValueError('the layers place interfaces (conditions.layer_interfaces): build the conditions of the '
                         'run with interface_conditions(conditions, materials, interfaces) '
                         '(pykroger.d3rp.interface_files)')


def interfaces_used(conditions, interfaces):
    """{name: interface} of the interfaces the conditions place (copies)."""
    if not layers_place_interfaces(conditions):
        return {}
    table = _interface_dict(interfaces)
    return {placed.interface: copy.deepcopy(table[placed.interface])
            for placed in interface_placements(conditions) if placed.interface in table}
