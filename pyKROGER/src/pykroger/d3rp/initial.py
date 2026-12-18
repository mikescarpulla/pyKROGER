"""Initial state of KROGER.D3RP1D: the bulk (0D) state and the t = 0 profile.

MATLAB: D3RP/D3RP_initial_bulk.m, D3RP_initial_profile.m.
"""

import numpy as np
import scipy.sparse as sparse
import scipy.sparse.linalg as sparse_linalg

from ..functions import resolve
from ..kinetics.equilibrium import kinetic_equilibrium, kinetic_fullquench
from ..kinetics.network import kinetic_network, kinetic_qe_concentrations
from ..struct import Struct
from .interface_states import equilibrium_densities, node_charge
from .layer_bands import face_permittivity, layer_band_model, profile_qe_concentrations
from .layers import layers


def _family_totals(model, c):
    return np.array([np.sum(c[members]) for members in model.fam_members])


def _fixed_elements(conditions, defects):
    names = list(defects.element_names)
    fixed_el = [names.index(name) for name in conditions.get('fixed_element_names', [])]
    fixed_tot = np.asarray(conditions.get('fixed_element_concs', []), dtype=float).ravel()
    return fixed_el, fixed_tot


def _initial_mu(defects, conditions, T, fixed_el):
    """conditions.init_mu (num_elements, eV; -inf = absent) sets the initial
    chemical potentials directly; otherwise they come from the ambient
    function at ambient_init (elements it does not set are absent)."""
    if 'init_mu' in conditions:
        mu = np.array(conditions.init_mu, dtype=float).ravel()
        mu[fixed_el] = np.nan
        return mu
    ambient_mu = resolve(conditions.ambient_mu_function)
    mu = np.array(ambient_mu(T, conditions.ambient_init, conditions, defects), dtype=float).reshape(int(defects.num_elements))
    mu[np.isnan(mu)] = -np.inf
    mu[fixed_el] = np.nan
    return mu


def _bulk_state(model, conditions, defects, rxns, T, init_mode, fixed_el, fixed_tot, fixed_charge):
    """Bulk state with the fixed element totals fixed_tot (a total of 0 leaves
    the element out) and the fixed doping fixed_charge (cm^-3)."""
    fixed_tot = np.asarray(fixed_tot, dtype=float).ravel()
    absent = [el for el, tot in zip(fixed_el, fixed_tot) if tot == 0]
    keep = fixed_tot != 0
    fixed_el = [el for el, kept in zip(fixed_el, keep) if kept]
    fixed_tot = fixed_tot[keep]
    c_T_init = None
    if init_mode == 'equilibrium':
        mu = _initial_mu(defects, conditions, T, fixed_el)
        mu[absent] = -np.inf
        eq = kinetic_equilibrium(model, conditions, T, mu, fixed_el, fixed_tot, fixed_charge)
        return eq.c, eq.EF, c_T_init
    if init_mode == 'fullquench':
        model_init = kinetic_network(defects, conditions, conditions.T_init, rxns)
        mu = _initial_mu(defects, conditions, conditions.T_init, fixed_el)
        mu[absent] = -np.inf
        eq_init = kinetic_equilibrium(model_init, conditions, conditions.T_init, mu, fixed_el, fixed_tot, fixed_charge)
        fq = kinetic_fullquench(model, conditions, T, _family_totals(model, eq_init.c), fixed_charge)
        return fq.c, fq.EF, eq_init.c
    if init_mode == 'user':
        user = np.asarray(conditions.init_user_cbulk, dtype=float).ravel()
        fq = kinetic_fullquench(model, conditions, T, _family_totals(model, user), fixed_charge)
        return fq.c, fq.EF, c_T_init
    raise ValueError('init_mode must be equilibrium, fullquench, or user')


def _layer_database_bulk_state(model, conditions, layer_databases, k, T, init_mode, fixed_el, layer_info):
    """The bulk state of layer k computed with its own databases
    (d3rp.layer_databases), in the species order of the model."""
    from .layer_databases import _species_conditions
    name = layer_databases.defect_names[k]
    db = layer_databases.defects[name]
    own_rxns = layer_databases.own_rxns[(name, layer_databases.rxns_names[k])]
    species_conditions = _species_conditions(conditions, db)
    own_model = kinetic_network(db, species_conditions, T, own_rxns)
    # an element that no species of this database holds is absent from the layer
    totals = np.array(layer_info.fixed_element_concs[:, k], dtype=float)
    element_names = list(db.element_names)
    dm = np.asarray(db.cs_dm, dtype=float).reshape(-1, len(element_names))
    rows_used = [i for i, name in enumerate(own_model.names) if name in list(db.cs_names)]
    used = [list(db.cs_names).index(own_model.names[i]) for i in rows_used]
    for m, element in enumerate(fixed_el):
        e = element if isinstance(element, (int, np.integer)) else element_names.index(element)
        if not np.any(dm[used, e] != 0):
            totals[m] = 0.0
    c_own, EF, c_init_own = _bulk_state(layer_band_model(own_model, conditions, k), species_conditions, db, own_rxns, T,
                                        init_mode, fixed_el, totals, layer_info.net_doping[k])
    names = list(model.names)
    rows = np.array([names.index(n) for n in own_model.names], dtype=int)
    c = np.zeros(model.Ns)
    c[rows] = c_own
    c_init = None
    if c_init_own is not None:
        c_init = np.zeros(model.Ns)
        c_init[rows] = c_init_own
    return c, EF, c_init


def initial_bulk(model, conditions, defects, rxns, T, init_mode, with_layers=False, layer_databases=None):
    """Bulk (0D) state of the material at temperature T, for the model built at the same T.

    init_mode:
      'equilibrium' : full equilibrium at T with the ambient conditions.ambient_init
      'fullquench'  : full equilibrium at conditions.T_init and ambient_init,
                      defect family totals frozen, chargestates and carriers
                      re-equilibrated at T (KROGER full quench)
      'user'        : family totals from conditions.init_user_cbulk (Ns),
                      chargestates and carriers equilibrated at T
    Elements in conditions.fixed_element_names have fixed totals
    conditions.fixed_element_concs.  Returns (cbulk, E_ref, c_T_init): the
    concentrations (Ns), the Fermi level (eV) and, for 'fullquench', the
    equilibrium concentrations at T_init (else None).

    Layered wafer (conditions.layers, pykroger.d3rp.layers; 'equilibrium' or
    'fullquench'): the bulk state of every layer, with its fixed element
    totals (a total of 0 leaves the element out) and its fixed doping
    N_D - N_A in the charge balance.  The layer at the back face is the
    reference: cbulk and E_ref are its state.  with_layers=True adds a fourth
    value, layer_bulk (Struct with c (Ns x n) and EF (n) of every layer; None
    without layers).

    layer_databases (d3rp.layer_databases, when the layers name their own
    databases): each layer's bulk state is computed with its own databases
    and its species are placed in the model's list (zero for the species its
    database does not have).
    """
    fixed_el, fixed_tot = _fixed_elements(conditions, defects)
    layer_info = layers(conditions)
    if layer_info is None:
        cbulk, E_ref, c_T_init = _bulk_state(model, conditions, defects, rxns, T, init_mode, fixed_el, fixed_tot, 0.0)
        return (cbulk, E_ref, c_T_init, None) if with_layers else (cbulk, E_ref, c_T_init)
    if init_mode == 'user':
        raise ValueError('initial_bulk: a layered wafer (conditions.layers) needs init_mode equilibrium or fullquench '
                         '(or conditions.init_user_C for a user profile)')
    n = layer_info.count
    layer_bulk = Struct(c=np.zeros((model.Ns, n)), EF=np.zeros(n))
    for k in range(n):
        # the layer's own bands (d3rp.layer_bands; the material bands without them)
        if layer_databases is None:
            c, EF, c_init = _bulk_state(layer_band_model(model, conditions, k), conditions, defects, rxns, T,
                                        init_mode, fixed_el, layer_info.fixed_element_concs[:, k],
                                        layer_info.net_doping[k])
        else:
            c, EF, c_init = _layer_database_bulk_state(model, conditions, layer_databases, k, T, init_mode, fixed_el,
                                                       layer_info)
        layer_bulk.c[:, k] = c
        layer_bulk.EF[k] = EF
        if k == layer_info.reference:
            cbulk, E_ref, c_T_init = c, EF, c_init
    return (cbulk, E_ref, c_T_init, layer_bulk) if with_layers else (cbulk, E_ref, c_T_init)


def _qe_concentrations(model, conditions, T, EF_local, Cfam, profile):
    if profile is None:
        return kinetic_qe_concentrations(model, conditions, T, EF_local, Cfam)
    return profile_qe_concentrations(model, conditions, T, EF_local, Cfam)


def initial_profile(model, conditions, mesh, cbulk, E_ref, bcL, bcR, layer_bulk=None, interface=None):
    """Initial state at t = 0 for the isothermal anneal.

    Every defect family keeps its (uniform) bulk total, but its chargestates,
    the carriers and the STH are put in electronic quasi-equilibrium with a
    flat electron electrochemical potential E_ref, and Poisson's equation is
    solved for the resulting band bending (surface Fermi level pinned at the
    values in bcL/bcR).  Surface (Dirichlet) species are then set to their
    surface values.  Returns (Y0, info): Y0 (nv x J), row 0 = psi/kBT, rows
    1.. = ln(c).  With conditions.init_mode = 'user', conditions.init_user_C
    (Ns x J), if present, gives the family totals profile instead of a uniform
    bulk (without it, the uniform bulk of conditions.init_user_cbulk is used).
    Layered wafer (layer_bulk from initial_bulk, mesh.layer_weights and
    mesh.fixed_charge from d3rp_mesh): each family total is that of the layers
    in each control volume, and the fixed doping is part of the charge.
    Interface states (interface, d3rp.interface_states): their equilibrium
    sheet charge is part of the charge of their nodes.
    """
    T = conditions.T_anneal
    kT = conditions.kB * T
    J = mesh.J
    Cfam = np.repeat(_family_totals(model, cbulk)[:, None], J, axis=1)
    if layer_bulk is not None:
        for f, members in enumerate(model.fam_members):
            Cfam[f, :] = layer_bulk.c[members, :].sum(axis=0) @ mesh.layer_weights
    fixed_charge = mesh.fixed_charge if 'fixed_charge' in mesh else np.zeros(J)
    if conditions.init_mode == 'user' and 'init_user_C' in conditions:
        user = np.asarray(conditions.init_user_C, dtype=float)
        for f, members in enumerate(model.fam_members):
            Cfam[f, :] = user[members, :].sum(axis=0)

    profile = model.get('band_profile', None)
    eps_kT = face_permittivity(model, conditions, J - 1) * conditions.eps0 * kT
    h = mesh.h
    volume = mesh.V
    e = conditions.q
    phi = np.zeros(J)
    phi[0] = bcL.phi
    has_right = not mesh.symmetric
    if has_right:
        phi[J - 1] = bcR.phi
    dirichlet = np.zeros(J, dtype=bool)
    dirichlet[0] = True
    dirichlet[J - 1] = has_right
    step_max = np.inf
    for it in range(1, 401):
        EF_local = E_ref + kT * phi
        c, dc = _qe_concentrations(model, conditions, T, EF_local, Cfam, profile)
        rho = model.q @ c + fixed_charge
        drho = (model.q @ dc) * kT
        dphi = phi[1:] - phi[:-1]
        F = np.zeros(J)
        F[:-1] -= eps_kT * dphi / h
        F[1:] += eps_kT * dphi / h
        F -= e * volume * rho
        diagonal = np.zeros(J)
        diagonal[:-1] += eps_kT / h
        diagonal[1:] += eps_kT / h
        diagonal -= e * volume * drho
        if interface is not None:
            states, dstates = equilibrium_densities(interface, phi, E_ref, kT)
            F -= e * node_charge(interface, states, J)
            diagonal -= e * node_charge(interface, dstates, J)
        lower = -eps_kT / h
        upper = -eps_kT / h
        F[dirichlet] = 0
        diagonal[dirichlet] = 1
        if dirichlet[0]:
            upper[0] = 0
        if dirichlet[J - 1]:
            lower[J - 2] = 0
        A = sparse.diags([lower, diagonal, upper], [-1, 0, 1], shape=(J, J), format='csc')
        step = -sparse_linalg.spsolve(A, F)
        step_max = np.max(np.abs(step))
        damping = min(1, 5 / max(step_max, 1e-300))
        phi = phi + damping * step
        if step_max < 1e-10:
            break
    info = Struct(qe_iterations=it, qe_final_step=step_max)
    EF_local = E_ref + kT * phi
    c = _qe_concentrations(model, conditions, T, EF_local, Cfam, profile)[0]
    # a free surface Fermi level ('equilibrium'): the surface starts in the
    # initial bulk state (bcL.phi = 0 is then only the gauge of the solve)
    if not bcL.get('EF_free', False):
        dirichlet_left = bcL.type == 1
        c[dirichlet_left, 0] = bcL.c[dirichlet_left]
    if has_right:
        dirichlet_right = bcR.type == 1
        c[dirichlet_right, J - 1] = bcR.c[dirichlet_right]
    c = np.maximum(c, 1e-200)
    Y0 = np.vstack([phi, np.log(c)])
    return Y0, info
