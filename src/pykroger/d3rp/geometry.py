"""Mesh and surface conditions of KROGER.D3RP1D.

MATLAB: D3RP/D3RP_mesh.m, D3RP_surface_bc.m.
"""

import numpy as np

from ..carriers import carrier_concentrations
from ..functions import resolve
from ..struct import Struct


def mesh_from_nodes(mesh, x):
    """Mesh Struct (x, J, h, V) for node positions x (cm), keeping the other fields of mesh."""
    mesh = Struct(mesh)
    x = np.asarray(x, dtype=float)
    mesh.x = x
    mesh.J = x.size
    mesh.h = np.diff(x)
    volume = np.zeros(mesh.J)
    volume[:-1] += mesh.h / 2
    volume[1:] += mesh.h / 2
    mesh.V = volume
    return mesh


def d3rp_mesh(conditions, symmetric):
    """1D vertex-centred finite-volume mesh across the wafer thickness.

    Geometric refinement at the surface(s): first spacing mesh_h0_nm, growth
    ratio mesh_ratio, capped at mesh_hmax_um.  If symmetric, only the half
    wafer 0..L/2 is meshed and x = L/2 is a mirror (zero flux, zero field).
    """
    thickness = conditions.thickness_um * 1e-4
    h0 = conditions.mesh_h0_nm * 1e-7
    ratio = conditions.mesh_ratio
    h_max = conditions.mesh_hmax_um * 1e-4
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
    mesh = mesh_from_nodes(Struct(), x)
    mesh.symmetric = bool(symmetric)
    mesh.L0 = x[-1]   # position of the last node at t = 0 (back surface, or mirror plane)
    return mesh


def surface_bc(model, conditions, defects, side, E_ref):
    """Boundary values at one surface ('left' = front, x = 0; 'right' = back, x = L).

    The surface is held at the anneal temperature, in equilibrium with the
    ambient at that face, and at a pinned surface Fermi level.  The element
    chemical potentials come from conditions.ambient_mu_function, called as
    mu = f(T_anneal, ambient, conditions, defects) with ambient =
    conditions.ambient_left or ambient_right; NaN for elements the ambient
    does not set.  conditions.mu_surface_extra (optional, NaN = keep)
    overrides entries.

    bc.type[i]: 0 = no flux, 1 = Dirichlet (surface equilibrium), 2 = Robin;
    bc.c[i]: surface-equilibrium concentration (cm^-3); bc.v[i]: exchange
    velocity (cm/s) of Robin species; bc.phi: psi/kBT at the surface (gauge:
    the electron electrochemical potential at the surfaces is E_ref, so
    psi = 0 in the initial bulk).  A species exchanges with the ambient only
    if it is mobile and every element it contains has a finite chemical
    potential at this surface.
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

    if conditions.EFs_ref == 'Ec':
        EFs = bands.Ec - EFs_value
    elif conditions.EFs_ref == 'Ev':
        EFs = bands.Ev + EFs_value
    elif conditions.EFs_ref == 'bulk':
        EFs = E_ref
    else:
        raise ValueError('conditions.EFs_ref must be Ec, Ev, or bulk')

    Ns = model.Ns
    bc = Struct()
    bc.type = np.zeros(Ns, dtype=int)
    bc.c = np.zeros(Ns)
    bc.v = np.zeros(Ns)
    use_robin = conditions.surface_exchange_flag == 'Robin'
    # electronic carriers: mobile ones (band carriers, hopping polarons) are in
    # equilibrium with the pinned surface Fermi level; immobile ones get no flux
    carriers = carrier_concentrations(EFs, kT, bands.Ec, bands.Ev, bands.Nc, bands.Nv, conditions)[0][:, 0]
    for i in range(Ns):
        if model.carrier[i] >= 0:
            if model.D_depth[i] > 0:
                bc.type[i] = 1
                bc.c[i] = carriers[model.carrier[i]]
            continue
        is_mobile = model.D_depth[i] > 0
        elements = np.flatnonzero(model.dm[i] != 0)
        can_exchange = is_mobile and bool(np.all(~np.isnan(mu[elements])))
        if can_exchange:
            with np.errstate(invalid='ignore'):
                lnc = model.lnN[i] - (model.g[i] - model.dm[i, elements] @ mu[elements] + model.q[i] * EFs) / kT
            bc.c[i] = np.exp(min(lnc, 690))
            if use_robin:
                bc.type[i] = 2
                bc.v[i] = conditions.surface_velocity_cm_s
            else:
                bc.type[i] = 1
    bc.EFs = EFs
    bc.phi = (EFs - E_ref) / kT
    bc.mu = mu
    return bc
