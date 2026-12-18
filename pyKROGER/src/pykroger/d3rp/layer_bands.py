"""Position-dependent bands of a layered wafer (heterostructures, graded layers).

MATLAB: D3RP/D3RP_band_profile.m, D3RP_attach_band_profile.m and the files they
name (D3RP_layer_band_*.m, D3RP_node_*.m, D3RP_species_shifts.m, ...).

Every layer of conditions.layers (pykroger.d3rp.layers) may give its own
bands; a field it leaves out keeps the material value:

- ``electron_affinity_eV``: electron affinity chi (eV); needs the material
  affinity conditions.electron_affinity_eV, which it is compared with
- ``band_gap_eV``: band gap (eV)
- ``Nc_cm3``, ``Nv_cm3``: effective densities of states of the conduction
  and valence bands (cm^-3)
- ``eps_r``: relative permittivity

Each is one number (uniform layer) or a pair [front, back]: a graded layer,
linear in depth from its front face to its back face (Nc and Nv linear in
their logarithm).  The values are those at conditions.TRef; the temperature
dependence of the material bands (T_dep_bands_flag) is carried over to every
layer unchanged, so a layer differs from the material by the offsets

  dEc = -(chi - chi_material),  dEv = dEc - (Eg - Eg_material(TRef)),
  Nc / Nc_material(TRef),  Nv / Nv_material(TRef)

(vacuum level continuous: Anderson, Solid-State Electron. 5, 341 (1962),
https://doi.org/10.1016/0038-1101(62)90115-6).

The species are shifted with the bands: a carrier on the conduction band
(band electrons and localized carriers referenced to it, conditions.
carrier_band_ref) moves with Ec, one on the valence band with Ev, and the
band carriers take the layer's density of states.  Defect levels follow the
local valence band: a chargestate of charge q has its formation energy
shifted by -q*dEv (a level stays at the same depth above Ev; its depth below
Ec changes with the gap).  In the chemical potential of species i,

  eta_i = g_i + dg_i(x) + kBT*[ln(c_i/(N_i*exp(dlnN_i(x)))) + delta_i] + q_i*psi,

so the shift s_i = dg_i/kBT - dlnN_i enters the Scharfetter-Gummel driving
force, dW = q*dphi + d(delta) + ds, and the backward (emission) rate of every
reaction, ln E_b + sum_i S_ir*s_i, which keeps detailed balance at every node.

Nodes: a node inside a layer takes the layer's values at its depth; the node
on an interface takes the values of the front layer, so the step of an abrupt
heterojunction sits inside the first face of the back layer (width
conditions.mesh_h0_nm, the refinement at every interface).  The permittivity
of a face is that of the layer it lies in.  Without any of these fields the
profile is None and the wafer has the material bands everywhere (the code
paths are those without layers).

conditions.heterojunction_thermionic_flag 'On' (default 'Off', pykroger.d3rp.
assemble): the band carriers cross every layer interface by thermionic
emission, flux v_R*[c_L*exp(-x) - c_R] when the right side is higher for the
carrier and v_R*[c_L - c_R*exp(x)] otherwise (x the driving force, v_R =
v_th/sqrt(6 pi) = sqrt(kT/(2 pi m*)); Perlman and Feucht, Solid-State
Electron. 7, 911 (1964), https://doi.org/10.1016/0038-1101(64)90070-X).
conditions.heterojunction_thermionic_boundaries (a list of boundaries, each
the number of layers in front of it; set by pykroger.d3rp.interface_files for
interfaces with thermionic transport): the same, across those boundaries only.
"""

import numpy as np

from ..carriers import carrier_list
from ..kinetics.diffusion import kinetic_band_params
from ..struct import Struct
from .layers import _get, insulator_nodes, layers
from .layers import node_layer as layer_node_index

BAND_FIELDS = ('electron_affinity_eV', 'band_gap_eV', 'Nc_cm3', 'Nv_cm3', 'eps_r')


def _pair(layer, name, k):
    """(front, back) of a layer field, or None when the layer leaves it out."""
    value = _get(layer, name)
    if value is None:
        return None
    values = np.atleast_1d(np.asarray(value, dtype=float)).ravel()
    if values.size == 1:
        return float(values[0]), float(values[0])
    if values.size == 2:
        return float(values[0]), float(values[1])
    raise ValueError(f'conditions.layers[{k}].{name} must be one number or a [front, back] pair')


def layer_band_inputs(conditions):
    """The band fields of every layer: a Struct with one (n x 2) array of
    [front, back] values per field (material values where a layer leaves the
    field out), or None when no layer gives any of them."""
    layer_info = layers(conditions)
    if layer_info is None:
        return None
    source = conditions.layers
    given = any(_get(layer, name) is not None for layer in source for name in BAND_FIELDS)
    if not given:
        return None
    T_ref = float(conditions.get('TRef', 300.0))
    reference = kinetic_band_params(T_ref, conditions)
    if any(_get(layer, 'electron_affinity_eV') is not None for layer in source) and \
            conditions.get('electron_affinity_eV') is None:
        raise ValueError('conditions.layers: a layer gives electron_affinity_eV; the material affinity '
                         'conditions.electron_affinity_eV is needed as its reference')
    material = dict(electron_affinity_eV=float(conditions.get('electron_affinity_eV', 0.0)),
                    band_gap_eV=float(reference.Eg), Nc_cm3=float(reference.Nc), Nv_cm3=float(reference.Nv),
                    eps_r=float(conditions.eps_r))
    out = Struct(material=Struct(material))
    for name in BAND_FIELDS:
        values = np.zeros((layer_info.count, 2))
        for k, layer in enumerate(source):
            pair = _pair(layer, name, k)
            values[k] = material[name] if pair is None else pair
            if name in ('Nc_cm3', 'Nv_cm3', 'eps_r', 'band_gap_eV') and np.any(values[k] <= 0):
                raise ValueError(f'conditions.layers[{k}].{name} must be positive')
        out[name] = values
    return out


def _layer_values(inputs, k, fraction):
    """Band values of layer k at the fraction 0 (front) .. 1 (back) of its thickness."""
    out = Struct()
    for name in BAND_FIELDS:
        front, back = inputs[name][k]
        if name in ('Nc_cm3', 'Nv_cm3'):
            out[name] = float(np.exp(np.log(front) + fraction * (np.log(back) - np.log(front))))
        else:
            out[name] = float(front + fraction * (back - front))
    return out


def _offsets(inputs, values):
    """dEc, dEv (eV) and ln(Nc ratio), ln(Nv ratio) of band values against the material."""
    material = inputs.material
    dEc = -(values.electron_affinity_eV - material.electron_affinity_eV)
    dEv = dEc - (values.band_gap_eV - material.band_gap_eV)
    return dEc, dEv, np.log(values.Nc_cm3 / material.Nc_cm3), np.log(values.Nv_cm3 / material.Nv_cm3)


def species_shifts(model, conditions, dEc, dEv, lnNc_ratio, lnNv_ratio):
    """Shifts of every species for band offsets (arrays of J values): dg (eV)
    and dlnN, both Ns x J."""
    dEc = np.atleast_1d(np.asarray(dEc, dtype=float))
    dEv = np.atleast_1d(np.asarray(dEv, dtype=float))
    lnNc_ratio = np.atleast_1d(np.asarray(lnNc_ratio, dtype=float))
    lnNv_ratio = np.atleast_1d(np.asarray(lnNv_ratio, dtype=float))
    J = dEc.size
    bands = model.bands
    carriers = carrier_list(bands.Ec, bands.Ev, bands.Nc, bands.Nv, conditions)
    shift_g = -model.q[:, None] * dEv[None, :]
    shift_lnN = np.zeros((model.Ns, J))
    for k in range(carriers.K):
        on_conduction_band = str(carriers.band_ref[k]).upper() == 'CB'
        dE = dEc if on_conduction_band else dEv
        shift_g[model.icar[k]] = -model.q[model.icar[k]] * dE
        if carriers.is_band[k]:
            shift_lnN[model.icar[k]] = lnNc_ratio if on_conduction_band else lnNv_ratio
    if 'precips_index' in model:
        shift_g[model.precips_index] = 0.0
    return shift_g, shift_lnN


def layer_band_model(model, conditions, k):
    """The model with the bands of layer k at its middle (for the bulk state
    of the layer, d3rp.initial.initial_bulk); the model itself when the
    layers give no bands."""
    inputs = layer_band_inputs(conditions)
    if inputs is None:
        return model
    dEc, dEv, lnNc_ratio, lnNv_ratio = _offsets(inputs, _layer_values(inputs, k, 0.5))
    return shifted_model(model, conditions, dEc, dEv, lnNc_ratio, lnNv_ratio)


def shifted_model(model, conditions, dEc, dEv, lnNc_ratio, lnNv_ratio, database_g=None, database_lnN=None):
    """A copy of the model with uniform band offsets: bands, carrier levels,
    g and lnN shifted (for the bulk state of a layer and the boundary values
    of a contact); database_g and database_lnN (Ns, optional) add the
    differences of a layer database (d3rp.layer_databases)."""
    shift_g, shift_lnN = species_shifts(model, conditions, dEc, dEv, lnNc_ratio, lnNv_ratio)
    out = Struct(model)
    out.g = model.g + shift_g[:, 0]
    out.lnN = model.lnN + shift_lnN[:, 0]
    if database_g is not None:
        out.g = out.g + database_g
        out.lnN = out.lnN + database_lnN
    bands = Struct(model.bands)
    bands.Ec = model.bands.Ec + dEc
    bands.Ev = model.bands.Ev + dEv
    bands.Eg = bands.Ec - bands.Ev
    bands.Nc = model.bands.Nc * np.exp(lnNc_ratio)
    bands.Nv = model.bands.Nv * np.exp(lnNv_ratio)
    kT = conditions.kB * conditions.T_anneal
    bands.ni = np.sqrt(bands.Nc * bands.Nv) * np.exp(-bands.Eg / (2 * kT))
    out.bands = bands
    carriers = carrier_list(bands.Ec, bands.Ev, bands.Nc, bands.Nv, conditions)
    out.car_E = carriers.E
    out.band_profile = None
    return out


def band_profile(model, conditions, mesh):
    """The band profile of the mesh (_layer_band_profile) with the
    differences of the layer databases (d3rp.layer_databases) added: then
    the profile always exists and holds species_absent (Ns x J),
    database_shift_g and database_shift_lnN (Ns x J, included in shift_g and
    shift_lnN), D_depth_node (Ns x J) and rxn_active (R x J)."""
    from .layer_databases import node_values
    profile = _layer_band_profile(model, conditions, mesh)
    if model.get('layer_species', None) is None:
        return profile
    layer_info = layers(conditions)
    x = np.asarray(mesh.x, dtype=float)
    if profile is None:
        profile = _flat_profile(model, conditions, mesh)
        profile.symmetric = bool(mesh.get('symmetric', False))
    # the layer of each node (also with the flat profile of the image potential)
    profile.node_layer = layer_node_index(layer_info, x)
    values = node_values(model, profile.node_layer)
    profile.species_absent = values.species_absent
    profile.database_shift_g = values.shift_g
    profile.database_shift_lnN = values.shift_lnN
    profile.shift_g = profile.shift_g + values.shift_g
    profile.shift_lnN = profile.shift_lnN + values.shift_lnN
    profile.D_depth_node = values.D_depth
    profile.rxn_active = values.rxn_active
    return profile


def _layer_band_profile(model, conditions, mesh):
    """Position-dependent bands at the nodes of the mesh, or None when the
    layers give no bands.

    Returns a Struct with node_layer (J), dEc, dEv, lnNc_ratio, lnNv_ratio
    (J, offsets against the material), eps_r_node (J), eps_r_face (J - 1),
    shift_g (Ns x J, eV) and shift_lnN (Ns x J).  With the image potential
    (conditions.image_potential_flag, d3rp.image_potential) the profile
    exists also without layer bands (flat bands), image_g (Ns x J, eV) holds
    the image energies and shift_g includes them.
    """
    from .image_potential import image_shift
    inputs = layer_band_inputs(conditions)
    symmetric = bool(mesh.get('symmetric', False))
    image_g = image_shift(model, conditions, mesh.x, symmetric)
    if inputs is None:
        if image_g is None:
            return None
        profile = _flat_profile(model, conditions, mesh)
        profile.symmetric = symmetric
        profile.image_g = image_g
        profile.shift_g = profile.shift_g + image_g
        return profile
    if symmetric:
        raise ValueError('position-dependent bands (conditions.layers band fields) need both faces (symmetry_flag Off)')
    layer_info = layers(conditions)
    x = np.asarray(mesh.x, dtype=float)
    J = x.size
    interfaces = layer_info.interfaces_cm
    node_layer = layer_node_index(layer_info, x)
    profile = Struct(node_layer=node_layer)
    names = ('dEc', 'dEv', 'lnNc_ratio', 'lnNv_ratio')
    values = {name: np.zeros(J) for name in names}
    profile.eps_r_node = np.zeros(J)
    for j in range(J):
        k = node_layer[j]
        fraction = (x[j] - interfaces[k]) / layer_info.thickness_cm[k]
        local = _layer_values(inputs, k, float(np.clip(fraction, 0.0, 1.0)))
        for name, value in zip(names, _offsets(inputs, local)):
            values[name][j] = value
        profile.eps_r_node[j] = local.eps_r
    for name in names:
        profile[name] = values[name]
    middle = 0.5 * (x[:-1] + x[1:])
    face_layer = np.minimum(np.searchsorted(interfaces[1:], middle, side='right'), layer_info.count - 1)
    profile.eps_r_face = np.zeros(J - 1)
    for f in range(J - 1):
        k = face_layer[f]
        fraction = (middle[f] - interfaces[k]) / layer_info.thickness_cm[k]
        profile.eps_r_face[f] = _layer_values(inputs, k, float(np.clip(fraction, 0.0, 1.0))).eps_r
    profile.shift_g, profile.shift_lnN = species_shifts(model, conditions, profile.dEc, profile.dEv,
                                                        profile.lnNc_ratio, profile.lnNv_ratio)
    # faces across a layer interface (the step of an abrupt heterojunction)
    profile.interface_faces = np.flatnonzero(node_layer[:-1] != face_layer)
    # the boundary of each such face: the number of layers in front of it
    profile.interface_face_boundaries = face_layer[profile.interface_faces]
    profile.symmetric = symmetric
    if image_g is not None:
        profile.image_g = image_g
        profile.shift_g = profile.shift_g + image_g
    return profile


def _flat_profile(model, conditions, mesh):
    """A band profile with the material bands at every node (no offsets)."""
    J = np.asarray(mesh.x).size
    profile = Struct(node_layer=np.zeros(J, dtype=int))
    for name in ('dEc', 'dEv', 'lnNc_ratio', 'lnNv_ratio'):
        profile[name] = np.zeros(J)
    profile.eps_r_node = np.full(J, float(conditions.eps_r))
    profile.eps_r_face = np.full(J - 1, float(conditions.eps_r))
    profile.shift_g = np.zeros((model.Ns, J))
    profile.shift_lnN = np.zeros((model.Ns, J))
    profile.interface_faces = np.zeros(0, dtype=int)
    profile.interface_face_boundaries = np.zeros(0, dtype=int)
    return profile


def image_level_shift(model):
    """The image part of the carrier levels (K x J, eV; d3rp.image_potential),
    or None without it: s_k dE_k = image_g of the carrier species."""
    profile = model.get('band_profile', None)
    if profile is None or profile.get('image_g', None) is None:
        return None
    return model.car_sgn[:, None] * profile.image_g[model.icar]


def contact_surface_bc(model, conditions, defects, side, E_ref, EF_bulk):
    """The surface conditions of one contact: d3rp.geometry.surface_bc with
    the bands of the contact node (contact_model) and the image potential at
    that contact (d3rp.image_potential.image_contact_bc)."""
    from .geometry import surface_bc
    from .image_potential import image_contact_bc
    bc = surface_bc(contact_model(model, conditions, side), conditions, defects, side, E_ref, EF_bulk)
    return image_contact_bc(bc, model, conditions, side)


def attach_band_profile(model, conditions, mesh):
    """Store the band profile of the mesh in model.band_profile (None without
    layer bands) and the insulator layers in model.insulator (None without
    them, pykroger.d3rp.layers), and refuse the features that do not follow
    them yet."""
    profile = band_profile(model, conditions, mesh)
    model.band_profile = profile
    model.insulator = insulator_nodes(conditions, mesh.x)
    if model.insulator is not None:
        refuse_with_insulator(model, conditions)
    if profile is None:
        return model
    what = 'the image potential (image_potential_flag) does' if layer_band_inputs(conditions) is None else \
        'position-dependent bands (conditions.layers band fields) do'
    if model.get('layer_species', None) is not None:
        what = 'layer databases (conditions.layers defect_database, reaction_database) do'
    unsupported = []
    if 'precips_index' in model:
        unsupported.append('precipitates')
    # interface states follow the bands of their node (d3rp.interface_states);
    # interface reactions (and the image potential) do not yet, but sheet
    # species without reactions (such as fixed dipoles) need no bands
    from .image_potential import image_potential_on
    bands_only = layer_band_inputs(conditions) is not None and not image_potential_on(conditions) \
        and model.get('layer_species', None) is None
    if len(conditions.get('interface_defects', []) or []) > 0 and not bands_only:
        unsupported.append('interface states (interface_defects)')
    face_entries = conditions.get('interfaces', []) or []
    if isinstance(face_entries, dict):
        face_entries = [face_entries]
    with_reactions = [entry for entry in face_entries
                      if len((entry.get('reactions', None) if isinstance(entry, dict) else None) or []) > 0]
    if (with_reactions if bands_only else face_entries):
        unsupported.append('interface reactions (interfaces)')
    if conditions.get('surface_growth_flag', 'Off') == 'On':
        unsupported.append('surface growth')
    if unsupported:
        raise NotImplementedError(what + ' not work yet with ' + ', '.join(unsupported))
    return model


def refuse_with_insulator(model, conditions):
    """Refuse the features that do not work with insulator layers yet."""
    unsupported = []
    if 'precips_index' in model:
        unsupported.append('precipitates')
    if bool(conditions.get('schottky_tunneling_feedback', False)):
        unsupported.append('Schottky tunneling (schottky_tunneling_feedback)')
    if len(conditions.get('schottky_trap_tunneling_reactions', []) or []) > 0:
        unsupported.append('trap-assisted tunneling (schottky_trap_tunneling_reactions)')
    if len(conditions.get('interface_defects', []) or []) > 0:
        unsupported.append('interface states (interface_defects)')
    if len(conditions.get('interfaces', []) or []) > 0:
        unsupported.append('interface reactions (interfaces)')
    if conditions.get('surface_growth_flag', 'Off') == 'On':
        unsupported.append('surface growth')
    from .image_potential import image_potential_on
    if image_potential_on(conditions):
        unsupported.append('the image potential (image_potential_flag)')
    from .thermionic_contact import thermionic_contact_on
    if thermionic_contact_on(conditions):
        unsupported.append('thermionic contacts (schottky_thermionic_emission_contact)')
    if unsupported:
        raise NotImplementedError('insulator layers (conditions.layers insulator_flag) do not work yet with '
                                  + ', '.join(unsupported))


def node_shift(model, kT):
    """s = dg/kBT - dlnN (Ns x J) of the band profile, or None."""
    profile = model.get('band_profile', None)
    if profile is None:
        return None
    return profile.shift_g / kT - profile.shift_lnN


def node_lnN(model, rows):
    """ln N of the species rows at every node (len(rows) x J, or x 1 without a profile)."""
    profile = model.get('band_profile', None)
    base = model.lnN[rows][:, None]
    if profile is None:
        return base
    return base + profile.shift_lnN[rows]


def node_carrier_energies(model):
    """Levels E_k of the electronic carriers at every node (K x J, or K x 1 without a profile)."""
    profile = model.get('band_profile', None)
    base = model.car_E[:, None]
    if profile is None:
        return base
    # g = -q E, so dE = -dg/q = car_sgn*dg (q = -car_sgn)
    return base + model.car_sgn[:, None] * profile.shift_g[model.icar]


def node_bands(model):
    """Ec and Ev at every node (J values, or scalars without a profile)."""
    profile = model.get('band_profile', None)
    if profile is None:
        return model.bands.Ec, model.bands.Ev
    return model.bands.Ec + profile.dEc, model.bands.Ev + profile.dEv


def face_permittivity(model, conditions, num_faces):
    """eps_r of every face (num_faces values)."""
    profile = model.get('band_profile', None)
    if profile is None:
        return np.full(num_faces, float(conditions.eps_r))
    return profile.eps_r_face


def profile_qe_concentrations(model, conditions, T, EFloc, Cfam):
    """kinetics.network.kinetic_qe_concentrations with the band profile of
    the model: each family Boltzmann-distributed at the local Fermi level
    EFloc (J) with the totals Cfam (nfam x J), the carriers at EFloc with the
    local levels and densities of states.  Returns (c, dc/dEFloc), Ns x J."""
    from ..carriers import carrier_degeneracy, carrier_lnr_from_eta
    profile = model.band_profile
    kT = conditions.kB * T
    EFloc = np.atleast_1d(np.asarray(EFloc, dtype=float))
    J = EFloc.size
    g = model.g[:, None] + profile.shift_g
    lnN = model.lnN[:, None] + profile.shift_lnN
    c = np.zeros((model.Ns, J))
    dc = np.zeros((model.Ns, J))
    for f, members in enumerate(model.fam_members):
        lw = lnN[members] - (g[members] + model.q[members][:, None] * EFloc[None, :]) / kT
        w = np.exp(lw - lw.max(axis=0))
        w = w / w.sum(axis=0)
        c[members, :] = Cfam[f, :] * w
        q_mean = (model.q[members][:, None] * w).sum(axis=0)
        dc[members, :] = -c[members, :] * (model.q[members][:, None] - q_mean) / kT
    icar = model.icar
    eta = -(g[icar] + model.q[icar][:, None] * EFloc[None, :]) / kT
    if str(conditions.Boltz_or_FD_flag).lower() == 'boltz':
        x = eta
    else:
        x = carrier_lnr_from_eta(eta, model.car_is_band, model.car_degen, conditions)
    c[icar] = np.exp(lnN[icar] + x)
    _, dd = carrier_degeneracy(x, model.car_is_band, model.car_degen, conditions)
    dc[icar] = c[icar] * model.car_sgn[:, None] / (1 + dd) / kT
    return c, dc


def contact_model(model, conditions, side):
    """The model with the bands of the contact node ('left' = first node,
    'right' = last node) for the boundary values of that face
    (d3rp.geometry.surface_bc); the model itself without a band profile."""
    profile = model.get('band_profile', None)
    if profile is None:
        return model
    j = 0 if side == 'left' else -1
    database_g = profile.database_shift_g[:, j] if 'database_shift_g' in profile else None
    database_lnN = profile.database_shift_lnN[:, j] if 'database_shift_lnN' in profile else None
    return shifted_model(model, conditions, profile.dEc[j], profile.dEv[j], profile.lnNc_ratio[j],
                         profile.lnNv_ratio[j], database_g, database_lnN)
