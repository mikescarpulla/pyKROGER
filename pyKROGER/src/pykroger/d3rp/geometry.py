"""Mesh and surface conditions of KROGER.D3RP1D.

MATLAB: D3RP/D3RP_mesh.m, D3RP_surface_bc.m.
"""

import numpy as np

from ..carriers import carrier_concentrations
from ..functions import resolve
from ..struct import Struct
from .layers import layer_nodes, layers
from .site_exclusion import site_exclusion_surface
from .thermionic_contact import contact_setup


def surface_EF_reference(conditions, side):
    """Reference of the surface Fermi level at one side: conditions.EFs_ref
    is 'Ec', 'Ev' or 'bulk' for both surfaces, or a [left, right] pair (e.g.
    ['Ev', 'bulk']: left pinned EFs_left_eV above Ev, right ohmic).
    'equilibrium' (symmetric half wafer only): the surface Fermi level is not
    pinned; it is solved at every time step from equilibrium of the surface
    with the ambient and zero field at the surface (no surface states or
    surface charge), and the initial state is uniform up to the surface."""
    reference = conditions.EFs_ref
    if isinstance(reference, str):
        return reference
    reference = list(reference)
    if len(reference) != 2:
        raise ValueError('conditions.EFs_ref must be one reference or a [left, right] pair')
    return reference[0] if side == 'left' else reference[1]


def surface_carrier_velocity(conditions, side, num_carriers):
    """Surface recombination velocity (cm/s) of every electronic carrier at one
    side: conditions.carrier_surface_velocity_left_cm_s / _right_cm_s (one
    entry per carrier; inf or missing = equilibrium with the pinned surface
    Fermi level (Dirichlet), finite = Robin exchange v*(c - c_s), 0 =
    blocking)."""
    name = f'carrier_surface_velocity_{side}_cm_s'
    if name not in conditions:
        return np.full(num_carriers, np.inf)
    velocity = np.asarray(conditions[name], dtype=float).ravel()
    if velocity.size == 1:
        velocity = np.full(num_carriers, velocity[0])
    if velocity.size != num_carriers:
        raise ValueError(f'conditions.{name} needs one entry per carrier ({num_carriers})')
    velocity = velocity.copy()
    velocity[np.isnan(velocity)] = np.inf
    return velocity


def mesh_from_nodes(mesh, x, conditions=None):
    """Mesh Struct (x, J, h, V) for node positions x (cm), keeping the other fields of mesh.

    With the conditions of a layered wafer (conditions.layers) also the layer
    content of the control volumes (mesh.layer_weights, mesh.fixed_charge).
    """
    mesh = Struct(mesh)
    x = np.asarray(x, dtype=float)
    mesh.x = x
    mesh.J = x.size
    mesh.h = np.diff(x)
    volume = np.zeros(mesh.J)
    volume[:-1] += mesh.h / 2
    volume[1:] += mesh.h / 2
    mesh.V = volume
    if conditions is not None:
        layer_info = layers(conditions)
        if layer_info is not None:
            nodes = layer_nodes(layer_info, x)
            mesh.layer_weights = nodes.weights
            mesh.fixed_charge = nodes.fixed_charge
    return mesh


def _graded_nodes(thickness, h0, ratio, h_max, symmetric):
    """Nodes 0..thickness refined at both ends (0..thickness/2 only if symmetric)."""
    half = thickness / 2
    x = [0.0]
    h = h0
    while x[-1] + h < half:
        x.append(x[-1] + h)
        h = min(h * ratio, h_max)
    gap_last = half - x[-1]
    if gap_last < 0.3 * h:
        x[-1] = half
    else:
        x.append(half)
    x = np.array(x)
    if not symmetric:
        x = np.concatenate([x, thickness - x[:-1][::-1]])
    return x


def d3rp_mesh(conditions, symmetric):
    """1D vertex-centred finite-volume mesh across the wafer thickness.

    Geometric refinement at the surface(s): first spacing mesh_h0_nm, growth
    ratio mesh_ratio, capped at mesh_hmax_um.  If symmetric, only the half
    wafer 0..L/2 is meshed and x = L/2 is a mirror (zero flux, zero field).
    Layered wafer (conditions.layers, pykroger.d3rp.layers): the thickness is
    the sum of the layer thicknesses, every layer interface gets a node and
    the same refinement as a surface, and mesh.layer_weights (n x J) and
    mesh.fixed_charge (J, N_D - N_A, cm^-3) hold the layer content of each
    control volume; a layered wafer is never symmetric.
    """
    h0 = conditions.mesh_h0_nm * 1e-7
    ratio = conditions.mesh_ratio
    h_max = conditions.mesh_hmax_um * 1e-4
    layer_info = layers(conditions)
    if layer_info is not None:
        if symmetric:
            raise ValueError('d3rp_mesh: a layered wafer (conditions.layers) needs both faces (symmetry_flag Off)')
        x = np.zeros(1)
        for k in range(layer_info.count):
            segment = layer_info.interfaces_cm[k] + _graded_nodes(layer_info.thickness_cm[k], h0, ratio, h_max, False)[1:]
            segment[-1] = layer_info.interfaces_cm[k + 1]
            x = np.concatenate([x, segment])
    else:
        thickness = conditions.thickness_um * 1e-4
        x = _graded_nodes(thickness, h0, ratio, h_max, symmetric)
    mesh = mesh_from_nodes(Struct(), x, conditions)
    mesh.symmetric = bool(symmetric)
    mesh.L0 = x[-1]   # position of the last node at t = 0 (back surface, or mirror plane)
    return mesh


def surface_bc(model, conditions, defects, side, E_ref, EF_bulk=None):
    """Boundary values at one surface ('left' = front, x = 0; 'right' = back, x = L).

    The surface is held at the anneal temperature, in equilibrium with the
    ambient at that face, and at a pinned surface Fermi level.  The element
    chemical potentials come from conditions.ambient_mu_function, called as
    mu = f(T_anneal, ambient, conditions, defects) with ambient =
    conditions.ambient_left or ambient_right; NaN for elements the ambient
    does not set.  conditions.mu_surface_extra (optional, NaN = keep)
    overrides entries.

    bc.type[i]: 0 = no flux, 1 = Dirichlet (surface equilibrium), 2 = Robin;
    mobile electronic carriers are Dirichlet unless
    conditions.carrier_surface_velocity_<side>_cm_s gives them a finite
    surface recombination velocity (Robin); with
    conditions.schottky_thermionic_emission_contact the band carriers of a
    Schottky contact are Robin with their Richardson velocity
    (d3rp.thermionic_contact), and bc.image_force_charge (their charge, 0 for
    the other species) and bc.image_force_coefficient_eV give the
    image-force lowering that the assembly applies to them;
    bc.c[i]: surface-equilibrium concentration (cm^-3); bc.v[i]: exchange
    velocity (cm/s) of Robin species; bc.phi: psi/kBT at the surface (gauge:
    the electron electrochemical potential at the surfaces is E_ref, so
    psi = 0 in the initial bulk).  A species exchanges with the ambient only
    if it is mobile and every element it contains has a finite chemical
    potential at this surface.  EF_bulk (default E_ref): the bulk Fermi level
    of the layer at this face of a layered wafer (initial_bulk); an ohmic face
    ('bulk') is held at it, so its carriers have that layer's bulk values.
    """
    kT = conditions.kB * conditions.T_anneal
    bands = model.bands
    if side == 'left':
        ambient = conditions.ambient_left
        EFs_value = conditions.EFs_left_eV
    else:
        ambient = conditions.ambient_right
        EFs_value = conditions.EFs_right_eV
    ambient_mu = resolve(conditions.ambient_mu_function)
    mu = np.array(ambient_mu(conditions.T_anneal, ambient, conditions, defects), dtype=float).reshape(int(defects.num_elements))
    if 'mu_surface_extra' in conditions:
        extra = np.asarray(conditions.mu_surface_extra, dtype=float).ravel()
        set_it = ~np.isnan(extra)
        mu[set_it] = extra[set_it]

    reference = surface_EF_reference(conditions, side)
    is_EF_free = reference == 'equilibrium'
    if reference == 'Ec':
        EFs = bands.Ec - EFs_value
    elif reference == 'Ev':
        EFs = bands.Ev + EFs_value
    elif reference == 'bulk':
        EFs = E_ref if EF_bulk is None else EF_bulk
    elif is_EF_free:
        # 'equilibrium': the surface starts at the bulk Fermi level
        EFs = E_ref
    else:
        raise ValueError('conditions.EFs_ref must be Ec, Ev, bulk or equilibrium (or a [left, right] pair of these)')

    Ns = model.Ns
    lnc_dilute = np.full(Ns, -np.inf)
    bc = Struct()
    bc.type = np.zeros(Ns, dtype=int)
    bc.c = np.zeros(Ns)
    bc.v = np.zeros(Ns)
    use_robin = conditions.surface_exchange_flag == 'Robin'
    # electronic carriers: mobile ones (band carriers, hopping polarons) are in
    # equilibrium with the pinned surface Fermi level; immobile ones get no flux
    carriers, carrier_info = carrier_concentrations(EFs, kT, bands.Ec, bands.Ev, bands.Nc, bands.Nv, conditions)
    carriers = carriers[:, 0]
    velocity = surface_carrier_velocity(conditions, side, carriers.size)
    # thermionic-emission contact (d3rp.thermionic_contact): the band carriers
    # of a Schottky contact get their Richardson velocity, raised by the
    # image-force lowering in the assembly
    thermionic_velocity, bc_image_force_charge, bc_image_force_coefficient = contact_setup(
        conditions, side, carrier_info, model)
    derived = ~np.isnan(thermionic_velocity)
    velocity[derived] = thermionic_velocity[derived]
    for i in range(Ns):
        if model.carrier[i] >= 0:
            if model.D_depth[i] > 0:
                bc.c[i] = carriers[model.carrier[i]]
                v = velocity[model.carrier[i]]
                if np.isinf(v):
                    bc.type[i] = 1
                else:
                    bc.type[i] = 2
                    bc.v[i] = v
            continue
        is_mobile = model.D_depth[i] > 0
        elements = np.flatnonzero(model.dm[i] != 0)
        can_exchange = is_mobile and bool(np.all(~np.isnan(mu[elements])))
        if can_exchange:
            with np.errstate(invalid='ignore'):
                lnc = model.lnN[i] - (model.g[i] - model.dm[i, elements] @ mu[elements] + model.q[i] * EFs) / kT
            lnc_dilute[i] = lnc
            bc.c[i] = np.exp(min(lnc, 690))
            if use_robin:
                bc.type[i] = 2
                bc.v[i] = conditions.surface_velocity_cm_s
            else:
                bc.type[i] = 1
    # site exclusion: the exchanging species fill the limited surface sites
    # with lattice-gas statistics (other species on those sites are ignored)
    site_exclusion = model.get('site_exclusion', None)
    exchanging = (bc.type > 0) & (model.carrier < 0)
    if site_exclusion is not None and np.any(exchanging):
        c_excluded = site_exclusion_surface(site_exclusion, lnc_dilute, exchanging)
        bc.c[exchanging] = c_excluded[exchanging]
    bc.image_force_charge = np.where(bc.type == 2, bc_image_force_charge, 0.0)
    bc.image_force_coefficient_eV = bc_image_force_coefficient
    bc.EFs = EFs
    bc.phi = (EFs - E_ref) / kT
    bc.mu = mu
    bc.EF_free = is_EF_free
    if is_EF_free:
        if np.any(bc.type == 2):
            raise ValueError("conditions.EFs_ref = 'equilibrium' needs Dirichlet surface exchange (no Robin "
                             'species or finite carrier surface velocities)')
        # ln c of the exchanging species at EF = 0 (eV scale of the bands)
        is_exchanging = (bc.type == 1) & (model.carrier < 0)
        lnc_at_EF0 = np.full(Ns, -np.inf)
        with np.errstate(invalid='ignore'):
            for i in np.flatnonzero(is_exchanging):
                elements = np.flatnonzero(model.dm[i] != 0)
                lnc_at_EF0[i] = model.lnN[i] - (model.g[i] - model.dm[i, elements] @ mu[elements]) / kT
        bc.lnc_at_EF0 = lnc_at_EF0
        bc.E_ref = E_ref
    return bc


def surface_concentrations(model, conditions, bc, EFs):
    """Surface values (cm^-3) of the Dirichlet species of bc at the surface
    Fermi level EFs (eV): band carriers at EFs, exchanging species in
    equilibrium with the ambient and EFs (with site exclusion if set).  Used
    when the surface Fermi level is an unknown (bc.EF_free); zero for the
    other species."""
    kT = conditions.kB * conditions.T_anneal
    bands = model.bands
    Ns = model.Ns
    c = np.zeros(Ns)
    is_dirichlet = bc.type == 1
    is_carrier = model.carrier >= 0
    carriers = carrier_concentrations(EFs, kT, bands.Ec, bands.Ev, bands.Nc, bands.Nv, conditions)[0][:, 0]
    set_carrier = is_dirichlet & is_carrier
    c[set_carrier] = carriers[model.carrier[set_carrier]]
    exchanging = is_dirichlet & ~is_carrier
    lnc_dilute = np.full(Ns, -np.inf)
    lnc_dilute[exchanging] = bc.lnc_at_EF0[exchanging] - model.q[exchanging] * EFs / kT
    c[exchanging] = np.exp(np.minimum(lnc_dilute[exchanging], 690))
    site_exclusion = model.get('site_exclusion', None)
    if site_exclusion is not None and np.any(exchanging):
        c_excluded = site_exclusion_surface(site_exclusion, lnc_dilute, exchanging)
        c[exchanging] = c_excluded[exchanging]
    return c
