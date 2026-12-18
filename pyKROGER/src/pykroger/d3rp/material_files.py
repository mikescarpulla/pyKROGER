"""Material definition files and layers that name materials.

MATLAB: D3RP/D3RP_material_fields.m, D3RP_material_load.m,
D3RP_material_save.m, D3RP_material_from_conditions.m,
D3RP_material_conditions.m and the files they name.

A material file (format "KROGER material 1", read and written by KROGER and
pyKROGER) holds one material: its name, a description, its sources, and the
material properties with their conditions names (MATERIAL_FIELDS: the band
edges and their temperature dependence, the electron affinity, the
permittivity, the lattice and its sites, the carriers).  Index fields
(carrier_site_index, site_exclusion_site_types) are 1-based in the file, as
in MATLAB, and 0-based in pyKROGER.  It may also name the defect and
reaction databases of the material (defect_database, reaction_database:
file names only); a layer that names the material uses them unless it names
its own (pykroger.d3rp.layer_databases).

A script loads a material into a variable (:func:`load_material`), may
change any of its values in memory (a sweep of the band gap, Nc, ...) and
runs with it; the run never reads the file again.  :func:`save_material`
writes a changed material to a new file and refuses to overwrite a file
unless asked to (overwrite=True).

Layers name materials: conditions.layers[k].material is the name of a
material (material.name), or a pair [front, back] of names for a graded
layer (grading 'linear', the default and for now the only profile: the
electron affinity, band gap and permittivity linear in depth, Nc and Nv
linear in their logarithm).  A layer that names a material gives none of
the band fields of pykroger.d3rp.layer_bands (each value has one place: the
material); every layer names one, or none does.  The materials themselves
are a separate variable, a dict {name: material} (or a list of materials),
never stored in the conditions.

:func:`material_conditions` builds the conditions of a run from the
conditions and the materials: the reference material (the one at the back
face of the last layer that is not an insulator, the layer whose bulk Fermi
level is the reference of the energies) fills the material fields of the
conditions, and every layer of another material gets the band fields that
give its band offsets against the reference exactly at the run temperature
T_anneal (vacuum level continuous, electron affinity chi(T) = chi +
E_c(TRef) - E_c(T) of each material).  A wafer whose layers all name the
reference material runs exactly as one without materials.  The conditions
of a run record the temperature of the layer bands in
layer_materials_T_K; a solver refuses layers that name materials without it,
or with another temperature than T_anneal (a temperature table or
self-heating builds the conditions of every piece again).
"""

import copy
import os

import numpy as np

from ..io import data_path, read_kroger_json, write_kroger_json
from ..kinetics.diffusion import kinetic_band_params
from ..struct import Struct

MATERIAL_FORMAT = 'KROGER material 1'

MATERIAL_FIELDS = ('TRef', 'EgRef', 'EvRef', 'NcRef', 'NvRef', 'T_dep_bands_flag', 'Eg0', 'varshini_a', 'varshini_b',
                   'EcT_fraction', 'eps_r', 'electron_affinity_eV', 'vibent_T0', 'lattice_constants_A',
                   'lattice_angles_deg', 'num_sites', 'site_exclusion_site_types', 'carrier_names', 'carrier_kind',
                   'carrier_q', 'carrier_band_ref', 'carrier_dE', 'carrier_N_ratio', 'carrier_site_index',
                   'carrier_degen', 'carrier_mstar_th', 'carrier_mu300', 'carrier_mu_Texp', 'carrier_hop_D0',
                   'carrier_hop_Em', 'carrier_vsat_cm_s', 'carrier_vsat_beta', 'band_gap_fit_T_range_K',
                   'breakdown_field_V_cm')
# the fields of a material file that are not material properties
DESCRIPTION_FIELDS = ('format', 'name', 'description', 'sources', 'defect_database', 'reaction_database')
# fields that follow each layer's own material (the bands and permittivity);
# the others are taken from the reference material in every layer
BAND_MATERIAL_FIELDS = ('TRef', 'EgRef', 'EvRef', 'NcRef', 'NvRef', 'T_dep_bands_flag', 'Eg0', 'varshini_a',
                        'varshini_b', 'EcT_fraction', 'eps_r', 'electron_affinity_eV', 'band_gap_fit_T_range_K',
                        'breakdown_field_V_cm')
INDEX_FIELDS = ('carrier_site_index', 'site_exclusion_site_types')
TEXT_LIST_FIELDS = ('carrier_names', 'carrier_kind', 'carrier_band_ref')
LAYER_BAND_FIELDS = ('electron_affinity_eV', 'band_gap_eV', 'Nc_cm3', 'Nv_cm3', 'eps_r')
GRADINGS = ('linear',)


def _empty(value):
    return value is None or (isinstance(value, (list, tuple, np.ndarray)) and np.size(value) == 0)


def _get(item, name, default=None):
    value = item.get(name, default) if isinstance(item, dict) else getattr(item, name, default)
    return default if _empty(value) else value


def _shift(value, shift):
    return np.atleast_1d(np.asarray(value, dtype=float)) + shift


def material_path(path):
    """The file of a material: the path itself, or a bare name (with or
    without .json) in the pyKROGER data folder data/materials."""
    path = str(path)
    if os.path.exists(path):
        return path
    for candidate in (data_path('materials', path), data_path('materials', path + '.json')):
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(f'material file {path} not found (nor in the pyKROGER data folder data/materials)')


def load_material(path):
    """Load a material file into a Struct (index fields 0-based)."""
    path = material_path(path)
    material = read_kroger_json(path)
    if not str(material.get('format', '')).startswith('KROGER material'):
        raise ValueError(f'{path} is not a material file (format "{MATERIAL_FORMAT}")')
    if _empty(material.get('name')):
        raise ValueError(f'{path}: a material file needs a name')
    unknown = [field for field in material if field not in MATERIAL_FIELDS + DESCRIPTION_FIELDS]
    if unknown:
        raise ValueError(f'{path}: {", ".join(unknown)} '
                         f'{"is not a field" if len(unknown) == 1 else "are not fields"} of a material file '
                         f'(the material properties are {", ".join(MATERIAL_FIELDS)})')
    for field in TEXT_LIST_FIELDS:
        if field in material:
            value = material[field]
            material[field] = [value] if isinstance(value, str) else list(value)
    for field in INDEX_FIELDS:
        if field in material:
            material[field] = _shift(material[field], -1)
    return material


def save_material(path, material, overwrite=False):
    """Save a material (a Struct of :func:`load_material` or
    :func:`material_from_conditions`) as a material file.  An existing file
    is not overwritten unless overwrite=True."""
    path = str(path)
    if os.path.exists(path) and not overwrite:
        raise FileExistsError(f'save_material: {path} already exists; save under a new name, or pass '
                              f'overwrite=True to replace it')
    if _empty(_get(material, 'name')):
        raise ValueError('save_material: the material needs a name (material.name)')
    out = Struct(format=MATERIAL_FORMAT)
    for field in DESCRIPTION_FIELDS[1:] + MATERIAL_FIELDS:
        value = _get(material, field)
        if value is None:
            continue
        out[field] = _shift(value, 1) if field in INDEX_FIELDS else copy.deepcopy(value)
    unknown = [field for field in material if field not in MATERIAL_FIELDS + DESCRIPTION_FIELDS]
    if unknown:
        raise ValueError(f'save_material: {", ".join(unknown)} '
                         f'{"is not a field" if len(unknown) == 1 else "are not fields"} of a material')
    write_kroger_json(path, out)


def material_from_conditions(conditions, name, description='', sources=''):
    """A material (Struct) holding the material fields of a conditions
    Struct (copies), e.g. to write a material file from an existing set-up."""
    material = Struct(format=MATERIAL_FORMAT, name=name, description=description, sources=sources)
    for field in MATERIAL_FIELDS:
        value = conditions.get(field) if isinstance(conditions, dict) else getattr(conditions, field, None)
        if not _empty(value):
            material[field] = copy.deepcopy(value)
    return material


def _material_dict(materials):
    """{name: material} of a dict or a list of materials."""
    if materials is None:
        return {}
    if isinstance(materials, dict) and not ('name' in materials and 'format' in materials):
        out = {}
        for key, material in materials.items():
            name = str(_get(material, 'name', key))
            if name != str(key):
                raise ValueError(f'materials: the entry {key} holds the material named {name}; the key must be '
                                 f'the material name')
            out[name] = material
        return out
    items = [materials] if isinstance(materials, dict) else list(materials)
    out = {}
    for material in items:
        name = str(_get(material, 'name', ''))
        if not name:
            raise ValueError('materials: every material needs a name (material.name)')
        if name in out:
            raise ValueError(f'materials: two materials are named {name}')
        out[name] = material
    return out


def layer_material_names(layer, k):
    """The material names of a layer: [] (no material), [name] or [front, back] (graded)."""
    value = _get(layer, 'material')
    if value is None:
        return []
    names = [value] if isinstance(value, str) else [str(v) for v in value]
    if len(names) not in (1, 2) or any(not name for name in names):
        raise ValueError(f'conditions.layers[{k}].material must be a material name or a pair [front, back] of '
                         f'names (graded layer)')
    grading = _get(layer, 'grading')
    if grading is not None:
        if len(names) == 1:
            raise ValueError(f'conditions.layers[{k}].grading needs two materials (material [front, back])')
        if str(grading) not in GRADINGS:
            raise ValueError(f"conditions.layers[{k}].grading must be {' or '.join(GRADINGS)}")
    return names


def material_database_names(layers, table):
    """The databases the materials of the layers name, one [defect database,
    reaction database] pair of names per layer ('' where the material names
    none or the layer names its own; pykroger.d3rp.layer_databases reads the
    layer's own name first).  The two materials of a graded layer must name
    the same database, or the layer names its own."""
    out = []
    for k, layer in enumerate(layers):
        names = [name for name in layer_material_names(layer, k) if name in table]
        pair = []
        for field in ('defect_database', 'reaction_database'):
            given = [str(_get(table[name], field) or '') for name in names]
            if _get(layer, field) is not None or not given:
                pair.append('')
                continue
            if len(set(given)) > 1:
                raise ValueError(f'conditions.layers[{k}]: the materials {" and ".join(names)} name different '
                                 f'{field} files; name the {field} of the graded layer on the layer itself')
            pair.append(given[0])
        out.append(pair)
    return out


def layers_name_materials(conditions):
    """True when the layers of the conditions name materials."""
    source = conditions.get('layers') if isinstance(conditions, dict) else getattr(conditions, 'layers', None)
    if _empty(source):
        return False
    return any(_get(layer, 'material') is not None for layer in source)


def reference_material_name(conditions):
    """The name of the reference material: the material at the back face of
    the last layer that is not an insulator."""
    source = conditions.layers
    for k in range(len(source) - 1, -1, -1):
        if str(_get(source[k], 'insulator_flag', 'Off')) != 'On':
            return layer_material_names(source[k], k)[-1]
    raise ValueError('conditions.layers: every layer is an insulator; one needs to be a semiconductor')


def material_bands(material, T, kB):
    """Band values of a material at T: electron_affinity_eV, band_gap_eV,
    Nc_cm3, Nv_cm3, eps_r (None where the material leaves the inputs out)."""
    out = dict.fromkeys(LAYER_BAND_FIELDS)
    flag = _get(material, 'T_dep_bands_flag', 'Off')
    if flag == 'On':
        band_inputs = ('Eg0', 'varshini_a', 'varshini_b', 'EcT_fraction', 'TRef', 'NcRef', 'NvRef')
    else:
        band_inputs = ('EgRef', 'EvRef', 'NcRef', 'NvRef')
    if all(_get(material, field) is not None for field in band_inputs):
        inputs = Struct({field: float(_get(material, field)) for field in band_inputs})
        inputs.T_dep_bands_flag = flag
        inputs.kB = kB
        if flag == 'On':
            bands = kinetic_band_params(T, inputs)
            bands_ref = kinetic_band_params(inputs.TRef, inputs)
        else:
            bands = bands_ref = kinetic_band_params(T, inputs)
        out['band_gap_eV'] = float(bands.Eg)
        out['Nc_cm3'] = float(bands.Nc)
        out['Nv_cm3'] = float(bands.Nv)
        chi = _get(material, 'electron_affinity_eV')
        if chi is not None:
            # vacuum level fixed: the affinity follows the conduction band edge
            out['electron_affinity_eV'] = float(chi) + float(bands_ref.Ec) - float(bands.Ec)
    elif _get(material, 'electron_affinity_eV') is not None:
        out['electron_affinity_eV'] = float(_get(material, 'electron_affinity_eV'))
    if _get(material, 'eps_r') is not None:
        out['eps_r'] = float(_get(material, 'eps_r'))
    return out


def material_differences(reference, other):
    """The material fields (other than the bands and permittivity) in which
    a material differs from the reference material."""
    differ = []
    for field in MATERIAL_FIELDS:
        if field in BAND_MATERIAL_FIELDS:
            continue
        a, b = _get(reference, field), _get(other, field)
        if a is None and b is None:
            continue
        if a is None or b is None:
            differ.append(field)
        elif isinstance(a, (list, tuple)) and a and isinstance(a[0], str) or isinstance(a, str):
            if list(np.atleast_1d(a)) != list(np.atleast_1d(b)):
                differ.append(field)
        elif not np.array_equal(np.asarray(a, dtype=float), np.asarray(b, dtype=float), equal_nan=True):
            differ.append(field)
    return differ


def _strip_resolution(conditions):
    """Undo an earlier material_conditions: drop the reference material fields
    and the layer band fields it wrote."""
    for field in MATERIAL_FIELDS:
        if field in conditions:
            del conditions[field]
    layers = []
    for layer in conditions.layers:
        layer = Struct(layer)
        for field in LAYER_BAND_FIELDS:
            layer.pop(field, None)
        layers.append(layer)
    conditions.layers = layers
    del conditions['layer_materials_T_K']
    conditions.pop('layer_material_databases', None)
    # and what pykroger.d3rp.interface_files added after it
    for field in ('interface_defects', 'interfaces'):
        entries = conditions.get(field)
        if entries is None:
            continue
        entries = [entries] if isinstance(entries, dict) else list(entries)
        kept = [entry for entry in entries if _get(entry, 'from_interface') is None]
        if kept:
            conditions[field] = kept
        else:
            del conditions[field]
    conditions.pop('heterojunction_thermionic_boundaries', None)
    conditions.pop('layer_interfaces_resolved', None)
    strip_contact_transport(conditions)


CONTACT_TRANSPORT_ADDED = 'contact_transport_fields_added'
CONTACT_TRANSPORT_SWITCH_BEFORE = 'contact_transport_switch_before'


def strip_contact_transport(conditions):
    """Undo (in place) the contact transport that
    pykroger.d3rp.interface_files wrote from the interface files: remove the
    fields it added and give the thermionic switch back its earlier value."""
    added = conditions.pop(CONTACT_TRANSPORT_ADDED, None)
    if added is not None:
        for field in ([added] if isinstance(added, str) else list(added)):
            conditions.pop(str(field), None)
    if CONTACT_TRANSPORT_SWITCH_BEFORE in conditions:
        conditions.schottky_thermionic_emission_contact = conditions.pop(CONTACT_TRANSPORT_SWITCH_BEFORE)


def material_conditions(conditions, materials):
    """The conditions of a run whose layers name materials: a copy of the
    conditions with the reference material's fields and every layer's band
    fields at the run temperature T_anneal (see the module text).  The
    conditions themselves when no layer names a material.  The conditions of
    an earlier call (with layer_materials_T_K) are built again for their
    T_anneal and the current materials."""
    if not layers_name_materials(conditions):
        return conditions
    table = _material_dict(materials)
    out = Struct(copy.deepcopy(dict(conditions)))
    if 'layer_materials_T_K' in out:
        _strip_resolution(out)
    source = out.layers
    names = []
    for k, layer in enumerate(source):
        layer_names = layer_material_names(layer, k)
        if not layer_names:
            raise ValueError(f'conditions.layers[{k}] names no material: when one layer names a material '
                             f'(layers[].material), every layer does')
        given = [field for field in LAYER_BAND_FIELDS if _get(layer, field) is not None]
        if given:
            raise ValueError(f'conditions.layers[{k}] names a material and gives {", ".join(given)}: the bands '
                             f'come from the material (change the value in the material in memory)')
        missing = [name for name in layer_names if name not in table]
        if missing:
            raise ValueError(f'conditions.layers[{k}] names the material {missing[0]}, which is not among the '
                             f'materials given ({", ".join(table) or "none"})')
        names.append(layer_names)
    given = [field for field in MATERIAL_FIELDS if not _empty(out.get(field))]
    if given:
        raise ValueError(f'the layers name materials and the conditions give {", ".join(given)}: a material property '
                         f'has one place, the material (change the value in the material in memory)')
    if _empty(out.get('T_anneal')):
        raise ValueError('material_conditions: the temperature conditions.T_anneal (K) is missing')
    T = float(np.atleast_1d(out.T_anneal)[0])
    kB = float(out.get('kB', 8.617333262e-5))
    reference_name = reference_material_name(out)
    reference = table[reference_name]
    for field in MATERIAL_FIELDS:
        value = _get(reference, field)
        if value is not None:
            out[field] = copy.deepcopy(value)
    reference_now = material_bands(reference, T, kB)
    reference_TRef = Struct(kinetic_band_params(float(out.get('TRef', T)), out)) \
        if all(_get(reference, f) is not None for f in ('NcRef', 'NvRef')) else None
    layers = []
    for k, layer in enumerate(source):
        layer = Struct(layer)
        layer_names = names[k]
        if layer_names != [reference_name]:
            pairs = {field: [] for field in LAYER_BAND_FIELDS}
            for name in layer_names:
                values = material_bands(table[name], T, kB)
                for field in LAYER_BAND_FIELDS:
                    pairs[field].append(values[field])
            for field in LAYER_BAND_FIELDS:
                values = pairs[field]
                if all(value is None for value in values):
                    continue
                if any(value is None for value in values) or reference_now[field] is None:
                    lacking = [n for n, v in zip(layer_names, values) if v is None]
                    lacking = lacking or [reference_name]
                    raise ValueError(f'conditions.layers[{k}]: the material {lacking[0]} gives no {field} (needed '
                                     f'for the band offsets against the reference material {reference_name})')
                # the layer value that gives the offset at T against the
                # reference, in the form pykroger.d3rp.layer_bands compares
                # with the reference values at TRef
                if field == 'electron_affinity_eV':
                    converted = [float(out.electron_affinity_eV) + v - reference_now[field] for v in values]
                elif field == 'band_gap_eV':
                    converted = [float(reference_TRef.Eg) + v - reference_now[field] for v in values]
                elif field == 'Nc_cm3':
                    converted = [float(reference_TRef.Nc) * v / reference_now[field] for v in values]
                elif field == 'Nv_cm3':
                    converted = [float(reference_TRef.Nv) * v / reference_now[field] for v in values]
                else:
                    converted = list(values)
                layer[field] = converted[0] if len(converted) == 1 else converted
        layers.append(layer)
    out.layers = layers
    # the databases the materials name, for the layers that name none themselves
    database_names = material_database_names(layers, table)
    if any(name for pair in database_names for name in pair):
        out.layer_material_databases = database_names
    out.layer_materials_T_K = T
    return out


def check_materials_resolved(conditions):
    """Refuse layers that name materials in conditions not built by
    material_conditions for this T_anneal."""
    if not layers_name_materials(conditions):
        return
    T = conditions.get('layer_materials_T_K')
    if _empty(T):
        raise ValueError('the layers name materials: build the conditions of the run with '
                         'material_conditions(conditions, materials) (pykroger.d3rp.material_files)')
    if abs(float(T) - float(np.atleast_1d(conditions.T_anneal)[0])) > 1e-12 * float(T):
        raise ValueError(f'the layer bands of these conditions were built for {float(T):g} K and T_anneal is '
                         f'{float(np.atleast_1d(conditions.T_anneal)[0]):g} K: build them again with '
                         f'material_conditions(conditions, materials)')


def materials_used(conditions, materials):
    """{name: material} of the materials that the layers name (copies)."""
    table = _material_dict(materials)
    out = {}
    if not layers_name_materials(conditions):
        return out
    for k, layer in enumerate(conditions.layers):
        for name in layer_material_names(layer, k):
            if name in table and name not in out:
                out[name] = copy.deepcopy(table[name])
    return out
