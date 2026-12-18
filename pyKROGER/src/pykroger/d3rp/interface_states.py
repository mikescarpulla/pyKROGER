"""Electronic states on the faces and on layer interfaces (sheet densities).

MATLAB: D3RP/D3RP_interface_states.m.

Inputs: conditions.interface_defects, a list of entries (off when absent or
empty).  Each entry:
  name                        label of the states (text)
  location                    'left' (the left contact), 'right' (the back
                              face) or k, the boundary between layer k and
                              layer k+1 (conditions.layers)
  kind                        'amphoteric' (charge states +, 0, -; levels
                              E(+/0) and E(0/-) = E(+/0) + U), 'donor' (+, 0)
                              or 'acceptor' (0, -)
  sheet_density_cm2           total density of the states (cm^-2), or
  density_per_eV_cm2          density per eV over the width (cm^-2 eV^-1)
  neutral_level_below_Ec_eV   amphoteric: the Fermi level at which the states
                              are neutral overall (eV below Ec); default at
                              the left contact its barrier, so that at
                              equilibrium they are neutral and pin E_F at the
                              barrier in use (at the back face, its barrier)
  center_below_Ec_eV          donor or acceptor: centre of the levels (eV below Ec)
  U_eV                        amphoteric: E(0/-) - E(+/0) (eV, default 0)
  width_eV                    width of the uniform distribution of the levels
                              (eV; 0 = one level); default for amphoteric
                              states the widest range around the neutral level
                              with both levels inside the gap, for donor or
                              acceptor states 0
  bins                        number of equal energy bins (default 30; 1 for
                              width 0)
  capture_carriers            names of the carriers the states exchange with
                              (e.g. ["e^{-}", "h^{+}", "STH_{1}^{+1}"])
  capture_cross_section_cm2   per capture carrier: cross section (cm^2) of a
                              band carrier, times its thermal velocity
                              (carrier_mstar_th); NaN for a localized carrier
  capture_coefficient_cm3_s   per capture carrier: capture coefficient (cm^3/s)
                              of a localized carrier (no thermal velocity);
                              NaN for a band carrier (optional field when all
                              capture carriers are band carriers)
  metal_exchange_rate_s       at a face ('left' or 'right'): rate (s^-1) of
                              electron exchange between the states and the
                              metal of that contact (default 0)
  interfacial_layer_nm,       left contact only: an interfacial layer between
  interfacial_layer_eps_r     the metal and the semiconductor (thickness, nm,
                              and relative permittivity; default none)

Each bin is one state at its centre energy with the bin's share of the
density; the same cross sections apply to every transition.  The unknowns
are the sheet densities n of every charge state of every bin, stored as
z = ln(n + c0) after the node unknowns and before vR; the bin total is a
linear invariant of the rate equations, so it is conserved.  For the
transition (q/q-1) at depth d below Ec of a bin at node j, with A the density
in charge state q and B in q-1:
  electron-like carrier (charge -1):  R = c (n A - n1 B)
  hole-like carrier (charge +1):      R = c (p B - p1 A)
  the metal (left or right contact):  R_m = nu (A s - B (1 - s)),
                                      s = 1/(1 + exp((E_t - E_F,metal)/kBT))
(the metal at the right contact has its Fermi level moved by the applied
bias, E_F,metal = E_ref + kBT vR)
with c1 the carrier density whose Fermi level is at the level E_t = Ec - d
(non-degenerate value times exp(-delta), so detailed balance holds with the
degeneracy correction of the carrier), and degeneracy factors of the states
of 1.  dA/dt = -R_e + R_h - R_m, dB/dt = -dA/dt; the electron-like carrier
loses R_e and the hole-like carrier R_h at node j.  The charge sum_states
q n of the node enters its Poisson row as a sheet charge.

At the faces the potential stays fixed (the barrier as given), so the
charge of the states has no electrostatic effect there, unless an
interfacial layer is set: the Poisson row of the first node then holds
Gauss's law across the layer, (eps_i kBT/delta)(phi_0 - phi_metal), phi_0 is
solved and the barrier moves with the trapped charge (Bardeen, change of the
barrier = -q dQ delta/eps_i).  phi_metal is set at the start of the first run
so that the starting state (the given barrier) satisfies that row, and is
carried by later runs through the result; the surface densities of the
contact species then follow phi_0 (non-degenerate: c_s = c_s(start)
exp(-q (phi_0 - phi_start))).
"""

import numpy as np

from ..struct import Struct
from .interface_reactions import build_faces, dipole_step, face_terms, interface_list
from .layers import layers

KINDS = ('amphoteric', 'donor', 'acceptor')
LEFT = 'left'
RIGHT = 'right'


def _field(entry, name, default=None):
    value = entry.get(name, default) if isinstance(entry, dict) else getattr(entry, name, default)
    return default if value is None else value


def _number(entry, name, default=np.nan):
    value = _field(entry, name, None)
    if value is None:
        return float(default)
    value = np.asarray(value, dtype=float).ravel()
    return float(value[0]) if value.size else float(default)


def interface_entries(conditions):
    """The entries of conditions.interface_defects as a list ([] when off)."""
    entries = conditions.get('interface_defects', None)
    if entries is None:
        return []
    if isinstance(entries, (dict, Struct)):
        return [entries]
    return list(entries)


def is_left(entry):
    return isinstance(_field(entry, 'location', None), str) and _field(entry, 'location').strip().lower() == LEFT


def is_right(entry):
    return isinstance(_field(entry, 'location', None), str) and _field(entry, 'location').strip().lower() == RIGHT


def entry_label(entry, k):
    return str(_field(entry, 'name', f'interface defects {k + 1}'))


def has_interfacial_layer(entry):
    thickness = _number(entry, 'interfacial_layer_nm')
    return np.isfinite(thickness) and thickness > 0


def entry_levels(entry, model, barrier_eV):
    """Kind, charge states (highest first), transition depths below Ec (eV,
    bins x transitions) and the density of each bin (cm^-2)."""
    kind = str(_field(entry, 'kind', 'amphoteric')).strip().lower()
    gap = float(model.bands.Ec - model.bands.Ev)
    if kind == 'amphoteric':
        U = _number(entry, 'U_eV', 0.0)
        neutral = _number(entry, 'neutral_level_below_Ec_eV', barrier_eV)
        center = neutral + U / 2     # centre of the E(+/0) depths
        default_width = 2 * max(min(center - U, gap - center), 0.0)
        charges = np.array([1, 0, -1])
        offsets = np.array([0.0, -U])   # depth of each transition relative to the (+/0) depth
    elif kind in ('donor', 'acceptor'):
        center = _number(entry, 'center_below_Ec_eV')
        default_width = 0.0
        charges = np.array([1, 0]) if kind == 'donor' else np.array([0, -1])
        offsets = np.array([0.0])
    else:
        raise ValueError(f"interface defects: kind must be one of {', '.join(KINDS)}")
    width = _number(entry, 'width_eV', default_width)
    bins = int(round(_number(entry, 'bins', 30 if width > 0 else 1)))
    if width <= 0:
        bins = 1
    first = center - width / 2 + width / (2 * bins)
    centres = first + width / bins * np.arange(bins) if bins > 1 else np.array([center])
    depths = centres[:, None] + offsets[None, :]
    total = _number(entry, 'sheet_density_cm2')
    if not np.isfinite(total):
        total = _number(entry, 'density_per_eV_cm2') * width
    return kind, charges, depths, np.full(bins, total / bins)


def entry_node(entry, conditions, mesh):
    """Mesh node of an entry: 0 at the left contact, the last node at the back
    face, the node at the boundary between layers k and k+1 otherwise."""
    if is_left(entry):
        return 0
    if is_right(entry):
        return mesh.J - 1
    boundary = int(round(_number(entry, 'location')))
    info = layers(conditions)
    x_boundary = info.interfaces_cm[boundary]
    return int(np.argmin(np.abs(np.asarray(mesh.x) - mesh.x[0] - x_boundary)))


def build_interface(conditions, model, mesh, bcL, bcR=None, element_names=None):
    """The interface states of a run (Struct), or None when off.

    With conditions.interfaces (d3rp.interface_reactions) the sheet species
    follow the states' unknowns, in interface.faces.

    Unknown u (0-based, after the nv*J node unknowns): node, charge, entry,
    bin density.  Transition t: upper/lower unknowns (charge q and q-1),
    node, depth below Ec (eV), metal exchange rate.  Capture m: transition,
    species, coefficient (cm^3/s), sign (-1 electron-like, +1 hole-like).
    """
    entries = interface_entries(conditions)
    face_entries = interface_list(conditions)
    if not entries and not face_entries:
        return None
    kT = conditions.kB * conditions.T_anneal
    barrier = float(model.bands.Ec - bcL.EFs)
    barrier_right = float(model.bands.Ec - bcR.EFs) if bcR is not None else barrier
    names = list(model.names)
    vth = np.asarray(model.vth, dtype=float).ravel()
    u_node, u_charge, u_entry, u_bin, u_density = [], [], [], [], []
    t_upper, t_lower, t_node, t_depth, t_metal, t_entry, t_right = [], [], [], [], [], [], []
    m_transition, m_species, m_coefficient, m_sign = [], [], [], []
    layer = None
    labels = []
    entry_info = []
    for k, entry in enumerate(entries):
        labels.append(entry_label(entry, k))
        kind, charges, depths, density = entry_levels(entry, model, barrier_right if is_right(entry) else barrier)
        node = entry_node(entry, conditions, mesh)
        metal = _number(entry, 'metal_exchange_rate_s', 0.0) if (is_left(entry) or is_right(entry)) else 0.0
        carriers = _field(entry, 'capture_carriers', [])
        carriers = [carriers] if isinstance(carriers, str) else list(carriers)
        sigma = np.atleast_1d(np.asarray(_field(entry, 'capture_cross_section_cm2', np.full(len(carriers), np.nan)),
                                         dtype=float)).ravel()
        coefficient_given = np.atleast_1d(np.asarray(_field(entry, 'capture_coefficient_cm3_s',
                                                            np.full(len(carriers), np.nan)), dtype=float)).ravel()
        coefficients = []
        species = []
        for i, carrier in enumerate(carriers):
            s = names.index(carrier)
            species.append(s)
            coefficients.append(sigma[i] * vth[s] if np.isfinite(sigma[i]) else coefficient_given[i])
        first_unknown = len(u_node)
        for b in range(depths.shape[0]):
            base = len(u_node)
            for state, charge in enumerate(charges):
                u_node.append(node)
                u_charge.append(charge)
                u_entry.append(k)
                u_bin.append(b)
                u_density.append(density[b])
            for transition in range(depths.shape[1]):
                t = len(t_upper)
                t_upper.append(base + transition)
                t_lower.append(base + transition + 1)
                t_node.append(node)
                t_depth.append(depths[b, transition])
                t_metal.append(metal)
                t_entry.append(k)
                t_right.append(is_right(entry))
                for s, coefficient in zip(species, coefficients):
                    if coefficient > 0:
                        m_transition.append(t)
                        m_species.append(s)
                        m_coefficient.append(coefficient)
                        m_sign.append(-1 if model.q[s] < 0 else 1)
        entry_info.append(Struct(name=labels[-1], kind=kind, node=node, charges=charges, depths_eV=depths,
                                 bin_density_cm2=density, unknowns=np.arange(first_unknown, len(u_node))))
        if is_left(entry) and has_interfacial_layer(entry):
            delta = _number(entry, 'interfacial_layer_nm') * 1e-7
            eps_i = _number(entry, 'interfacial_layer_eps_r')
            this = Struct(thickness_cm=delta, eps_r=eps_i,
                          K=eps_i * conditions.eps0 * kT / delta)   # C/cm^2 per unit phi
            if layer is not None and (layer.thickness_cm != delta or layer.eps_r != eps_i):
                raise ValueError('interface defects: the left contact entries give different interfacial layers')
            layer = this
    # interfaces at the faces (d3rp.interface_reactions): one unknown per sheet species
    metal_EF_eV = float(bcL.EFs - kT * bcL.phi)
    faces = None
    if face_entries:
        if element_names is None:
            raise ValueError('conditions.interfaces: build_interface needs the element names of the defect database')
        faces = build_faces(conditions, model, mesh, bcL, bcR, element_names, len(u_node), metal_EF_eV)
        first_entry = len(entry_info)
        for k, face in enumerate(faces.entries):
            first = len(u_node)
            for u in face.sheet:
                u_node.append(int(faces.s_node[u]))
                u_charge.append(float(faces.s_charge[u]))
                u_entry.append(first_entry + k)
                u_bin.append(0)
                u_density.append(float(faces.site_density[faces.s_site[u]]))
            labels.append(face.name)
            entry_info.append(Struct(name=face.name, kind='interface', node=face.node, charges=face.sheet_charges,
                                     depths_eV=np.zeros((0, 0)), bin_density_cm2=np.zeros(0),
                                     unknowns=np.arange(first, len(u_node)), sheet=True))
        for entry in face_entries:
            if str(_field(entry, 'location', '')).strip().lower() == LEFT and has_interfacial_layer(entry):
                delta = _number(entry, 'interfacial_layer_nm') * 1e-7
                eps_i = _number(entry, 'interfacial_layer_eps_r')
                this = Struct(thickness_cm=delta, eps_r=eps_i, K=eps_i * conditions.eps0 * kT / delta)
                if layer is not None and (layer.thickness_cm != delta or layer.eps_r != eps_i):
                    raise ValueError('interfaces: the left contact entries give different interfacial layers')
                layer = this
    interface = Struct()
    interface.names = labels
    interface.entries = entry_info
    interface.n_unknowns = len(u_node)
    interface.u_node = np.array(u_node, dtype=int)
    interface.u_charge = np.array(u_charge, dtype=float)
    interface.u_entry = np.array(u_entry, dtype=int)
    interface.u_bin = np.array(u_bin, dtype=int)
    interface.u_density = np.array(u_density, dtype=float)
    interface.t_upper = np.array(t_upper, dtype=int)
    interface.t_lower = np.array(t_lower, dtype=int)
    interface.t_node = np.array(t_node, dtype=int)
    interface.t_depth = np.array(t_depth, dtype=float)
    interface.t_metal = np.array(t_metal, dtype=float)
    interface.t_right = np.array(t_right, dtype=bool)
    interface.t_entry = np.array(t_entry, dtype=int)
    interface.m_transition = np.array(m_transition, dtype=int)
    interface.m_species = np.array(m_species, dtype=int)
    interface.m_coefficient = np.array(m_coefficient, dtype=float)
    interface.m_sign = np.array(m_sign, dtype=float)
    # metal Fermi level of the left contact (eV, on the bands' scale)
    interface.metal_EF_eV = metal_EF_eV
    interface.faces = faces
    interface.Ec = float(model.bands.Ec)
    # the bands at every node: with position-dependent bands
    # (d3rp.layer_bands) each state's depth is measured from the conduction
    # band at its own node, and its carriers have the levels and densities of
    # states of that node
    interface.node_Ec, interface.node_lnN, interface.node_car_E = _node_band_values(model, mesh.J)
    interface.layer = layer
    interface.phi_metal = np.nan
    interface.phi_start = float(bcL.phi)
    return interface


def _node_band_values(model, J):
    """Ec (J), ln N of every species (Ns x J) and the carrier levels (K x J)
    at the nodes."""
    from .layer_bands import node_bands, node_carrier_energies, node_lnN
    Ec = np.broadcast_to(np.asarray(node_bands(model)[0], dtype=float), (J,)).copy()
    lnN = np.broadcast_to(node_lnN(model, np.arange(model.Ns)), (model.Ns, J)).copy()
    car_E = np.broadcast_to(node_carrier_energies(model), (len(model.icar), J)).copy()
    return Ec, lnN, car_E


def _expit(x):
    """1/(1 + exp(-x)) without overflow."""
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    positive = x >= 0
    out[positive] = 1 / (1 + np.exp(-x[positive]))
    ex = np.exp(x[~positive])
    out[~positive] = ex / (1 + ex)
    return out


def equilibrium_densities(interface, phi, E_ref, kT):
    """Sheet density of every state (cm^-2) in equilibrium with the electron
    electrochemical potential E_ref at its node (phi: the nodes' psi/kBT),
    and d(density)/d(phi of its node)."""
    n = np.zeros(interface.n_unknowns)
    dn = np.zeros(interface.n_unknowns)
    for info in interface.entries:
        if info.get('sheet', False):
            continue
        Ec = interface.node_Ec[info.node]
        charges = info.charges
        S = charges.size
        for b in range(info.depths_eV.shape[0]):
            index = info.unknowns[b * S:(b + 1) * S]
            # ln(B/A) of each transition: (E_F - E_t)/kBT, E_t = Ec - d - kT phi, E_F = E_ref
            step = (E_ref + kT * phi[info.node] - (Ec - info.depths_eV[b])) / kT
            log_weight = np.concatenate([[0.0], np.cumsum(step)])
            weight = np.exp(log_weight - np.max(log_weight))
            share = weight / np.sum(weight)
            electrons = np.arange(S)   # electrons added relative to the first state
            n[index] = info.bin_density_cm2[b] * share
            dn[index] = n[index] * (electrons - np.sum(share * electrons))
    faces = interface.get('faces', None)
    if faces is not None:
        n[faces.first_unknown:faces.first_unknown + faces.n_sheet] = faces.s_initial
    return n, dn


def node_charge(interface, n, J):
    """Sheet charge of the states at every node (units of e per cm^2)."""
    charge = np.zeros(J)
    np.add.at(charge, interface.u_node, interface.u_charge * n)
    return charge


def unpack(y, interface, nv, J, c0):
    """Sheet densities (cm^-2) and their derivatives d n/d z of the state unknowns in y."""
    z = np.asarray(y[nv * J:nv * J + interface.n_unknowns], dtype=float)
    dn_dz = np.exp(z)
    return np.maximum(dn_dz - c0, 0), dn_dz


def interface_terms(interface, y, nv, J, phi, c, dc_dw, delta, ddelta, dlnc_dw, model, conditions, ts,
                    need_jacobian):
    """Rates of the states at the current iterate: residual rows of the state
    unknowns, the carriers' losses (Ns x J, to add to their balances), the
    sheet charge of every node, and the Jacobian triplets (global indices)."""
    kT = conditions.kB * conditions.T_anneal
    c0 = conditions.solver.c_shift
    n, dn_dz = unpack(y, interface, nv, J, c0)
    nU = interface.n_unknowns
    Ns = model.Ns
    a = interface.t_upper
    b = interface.t_lower
    node = interface.t_node
    A = n[a]
    B = n[b]
    production = np.zeros(nU)
    gross = np.zeros(nU)
    carrier_loss = np.zeros((Ns, J))
    rows, cols, values = [], [], []
    col_z = nv * J + np.arange(nU)

    # carriers
    m = interface.m_transition
    s = interface.m_species
    j = node[m]
    sign = interface.m_sign
    coefficient = interface.m_coefficient
    icar = np.asarray(model.icar, dtype=int)
    carrier_of_species = np.full(Ns, -1)
    carrier_of_species[icar] = np.arange(icar.size)
    k = carrier_of_species[s]
    # density of the carrier with its Fermi level at the level: ln c1 =
    # ln N + sgn (Ec - d - E_k)/kBT - delta (independent of phi)
    ln_c1 = (interface.node_lnN[s, j]
             + model.car_sgn[k] * (interface.node_Ec[j] - interface.t_depth[m] - interface.node_car_E[k, j]) / kT
             - delta[s, j])
    c1 = np.exp(ln_c1)
    carrier = c[s, j]
    is_electron = sign < 0
    # electron-like: R = coef (c A - c1 B), A loses; hole-like: R = coef (c B - c1 A), A gains
    take = np.where(is_electron, A[m], B[m])
    give = np.where(is_electron, B[m], A[m])
    forward = coefficient * carrier * take
    backward = coefficient * c1 * give
    R = forward - backward
    np.add.at(production, a[m], np.where(is_electron, -R, R))
    np.add.at(production, b[m], np.where(is_electron, R, -R))
    np.add.at(gross, a[m], forward + backward)
    np.add.at(gross, b[m], forward + backward)
    np.add.at(carrier_loss, (s, j), R)

    # the metal (left or right contact; the right metal's Fermi level moves
    # with the device voltage, E_ref + kBT vR)
    has_metal = interface.t_metal > 0
    t_m = np.flatnonzero(has_metal)
    right_metal = interface.t_right[t_m] if t_m.size else np.zeros(0, dtype=bool)
    vR = float(y[-1]) if (t_m.size and np.any(right_metal)) else 0.0
    if t_m.size:
        x = (interface.metal_EF_eV + kT * vR * right_metal - (interface.node_Ec[node[t_m]] - interface.t_depth[t_m])
             + kT * phi[node[t_m]]) / kT
        share = _expit(x)       # occupied (lower state) share in equilibrium with the metal
        rate = interface.t_metal[t_m]
        R_metal = rate * (A[t_m] * share - B[t_m] * (1 - share))
        np.add.at(production, a[t_m], -R_metal)
        np.add.at(production, b[t_m], R_metal)
        np.add.at(gross, a[t_m], rate * (A[t_m] * share + B[t_m] * (1 - share)))
        np.add.at(gross, b[t_m], rate * (A[t_m] * share + B[t_m] * (1 - share)))

    # interfaces at the faces (d3rp.interface_reactions): interface reactions
    # of the sheet species, the bulk species at the face nodes and the
    # reservoirs, and the potential step of the dipole sheet species
    faces = interface.get('faces', None)
    face = None
    species_gross = np.zeros((Ns, J))
    crossing = np.zeros((Ns, J - 1))
    step = 0.0
    dstep_dz = np.zeros(0)
    step_right = 0.0
    dstep_right_dz = np.zeros(0)
    if faces is not None:
        f0 = faces.first_unknown
        sheet = slice(f0, f0 + faces.n_sheet)
        lnc = np.log(np.maximum(c, 1e-300))
        from .layer_bands import node_shift
        face = face_terms(faces, n[sheet], dn_dz[sheet], phi, c, dc_dw, lnc, dlnc_dw, delta, ddelta, kT, Ns, J, nv,
                          need_jacobian, node_shift(model, kT))
        production[sheet] += face.production
        gross[sheet] += face.gross
        carrier_loss += face.species_loss
        species_gross = face.species_gross
        crossing = face.crossing
        step, dstep_dz = dipole_step(faces, n[sheet], dn_dz[sheet])
        step_right, dstep_right_dz = dipole_step(faces, n[sheet], dn_dz[sheet], RIGHT)

    H = ts.get('H_interface', None)
    if H is None:
        H = -n
    a0 = ts.a0
    dt = ts.dt
    F = (a0 * n + H) / dt - production
    # the steady residual (d3rp.steady_state) has no time term to scale a
    # sheet species by: its row is scaled as if over steady_state_time_s, so
    # a rate far below its density over that time (e.g. capture of the
    # vanishing electrons at a reverse-biased contact) does not set the
    # scale, and the same term damps its Newton step (below)
    steady_time = ts.get('steady_scale_time_s', None)
    steady_floor = np.zeros(n.size)
    if steady_time is not None and faces is not None:
        steady_floor[sheet] = dn_dz[sheet] / steady_time
    scale = 1 / (a0 * dn_dz / dt + gross + steady_floor + 1e-300)
    out = Struct(n=n, F=F, scale=scale, carrier_loss=carrier_loss, charge=node_charge(interface, n, J),
                 rows=None, cols=None, values=None, species_gross=species_gross, crossing=crossing,
                 face_rate=face.rate if face is not None else np.zeros(0),
                 dipole_step=step, dipole_columns=np.zeros(0, dtype=np.int64), dipole_values=np.zeros(0),
                 dipole_step_right=step_right, dipole_right_values=np.zeros(0))
    if faces is not None and (faces.has_dipole or faces.has_dipole_right):
        out.dipole_columns = nv * J + faces.first_unknown + np.arange(faces.n_sheet)
    if faces is not None and faces.has_dipole:
        out.dipole_values = dstep_dz
    if faces is not None and faces.has_dipole_right:
        out.dipole_right_values = dstep_right_dz
    if not need_jacobian:
        return out

    # time derivative (in the steady residual, the sheet species' term over
    # steady_state_time_s in the Jacobian alone: it damps the Newton step of
    # a sheet species that no rate resolves and leaves the residual as it is)
    rows.append(col_z)
    cols.append(col_z)
    values.append(a0 * dn_dz / dt + steady_floor)
    # carrier captures: dR/d(carrier w), dR/d(z of take), dR/d(z of give), dR/d(carrier w via c1)
    col_carrier = nv * j + 1 + s
    dR_dw = coefficient * take * dc_dw[s, j] + backward * ddelta[s, j] * dlnc_dw[s, j]
    take_index = np.where(is_electron, a[m], b[m])
    give_index = np.where(is_electron, b[m], a[m])
    dR_dtake = coefficient * carrier * dn_dz[take_index]
    dR_dgive = -coefficient * c1 * dn_dz[give_index]
    # production of a: -R (electron-like) or +R (hole-like); of b: the opposite
    sign_a = np.where(is_electron, -1.0, 1.0)
    for unknown, sign_u in ((a[m], sign_a), (b[m], -sign_a)):
        row = nv * J + unknown
        for col, derivative in ((col_carrier, dR_dw), (nv * J + take_index, dR_dtake), (nv * J + give_index, dR_dgive)):
            rows.append(row)
            cols.append(col)
            values.append(-sign_u * derivative)
    # carrier rows: + R (the loss), rows of the carrier at node j
    row_carrier = nv * j + 1 + s
    for col, derivative in ((col_carrier, dR_dw), (nv * J + take_index, dR_dtake), (nv * J + give_index, dR_dgive)):
        rows.append(row_carrier)
        cols.append(col)
        values.append(derivative)
    # the metal: dR_m/dA, dR_m/dB, dR_m/dphi
    if t_m.size:
        dshare = share * (1 - share)
        dRm_dA = rate * share * dn_dz[a[t_m]]
        dRm_dB = -rate * (1 - share) * dn_dz[b[t_m]]
        dRm_dphi = rate * (A[t_m] + B[t_m]) * dshare
        column_vR = np.full(t_m.size, len(y) - 1)
        dRm_dvR = np.where(right_metal, dRm_dphi, 0.0)
        for unknown, sign_u in ((a[t_m], -1.0), (b[t_m], 1.0)):
            row = nv * J + unknown
            for col, derivative in ((nv * J + a[t_m], dRm_dA), (nv * J + b[t_m], dRm_dB), (nv * node[t_m], dRm_dphi)):
                rows.append(row)
                cols.append(col)
                values.append(-sign_u * derivative)
            if np.any(right_metal):
                rows.append(row[right_metal])
                cols.append(column_vR[right_metal])
                values.append(-sign_u * dRm_dvR[right_metal])
    # interface reactions
    if face is not None and face.jac:
        jac = face.jac
        f0 = faces.first_unknown
        rows.append(np.array([nv * J + f0 + ra if rk == 'sheet' else nv * ra + rb for rk, ra, rb, _, _, _, _ in jac],
                             dtype=np.int64))
        cols.append(np.array([nv * J + f0 + ca if ck == 'sheet' else nv * ca + cb for _, _, _, ck, ca, cb, _ in jac],
                             dtype=np.int64))
        values.append(np.array([v for *_, v in jac], dtype=float))
    # Poisson rows: -e * sum q n at the node
    rows.append(nv * interface.u_node)
    cols.append(col_z)
    values.append(-conditions.q * interface.u_charge * dn_dz)
    out.rows = np.concatenate([np.asarray(r, dtype=np.int64).ravel() for r in rows])
    out.cols = np.concatenate([np.asarray(r, dtype=np.int64).ravel() for r in cols])
    out.values = np.concatenate([np.asarray(v, dtype=float).ravel() for v in values])
    return out


def interfacial_surface_values(interface, bc_c, q, phi0):
    """Surface densities of the left contact species with an interfacial layer
    (non-degenerate: they follow phi_0) and their derivatives d c_s/d phi_0."""
    factor = np.exp(-np.asarray(q, dtype=float) * (phi0 - interface.phi_start))
    c_s = np.asarray(bc_c, dtype=float) * factor
    return c_s, -np.asarray(q, dtype=float) * c_s


def first_node_residual(interface, model, conditions, mesh, phi, c, n):
    """Poisson residual of the first node without the interfacial layer term
    (with the sheet charge of the states), C/cm^2."""
    kT = conditions.kB * conditions.T_anneal
    eps_kT = conditions.eps_r * conditions.eps0 * kT
    e = conditions.q
    rho0 = float(model.q @ c[:, 0])
    if 'fixed_charge' in mesh:
        rho0 += float(np.asarray(mesh.fixed_charge)[0])
    sheet = node_charge(interface, n, mesh.J)[0]
    return -eps_kT * (phi[1] - phi[0]) / mesh.h[0] - e * mesh.V[0] * rho0 - e * sheet


def set_metal_potential(interface, model, conditions, mesh, phi, c, n):
    """phi_metal such that the state (phi, c, n) satisfies the first node's row."""
    if interface.layer is None:
        return
    residual = first_node_residual(interface, model, conditions, mesh, phi, c, n)
    interface.phi_metal = float(phi[0] + residual / interface.layer.K)


def interface_outputs(interface, Yc, Xc, nv, conditions, model):
    """Result fields of the interface states at the output times."""
    kT = conditions.kB * conditions.T_anneal
    c0 = conditions.solver.c_shift
    nt = len(Yc)
    out = Struct()
    out.names = list(interface.names)
    out.node = np.array([info.node for info in interface.entries], dtype=int)
    out.x_um = np.array([Xc[0][info.node] * 1e4 for info in interface.entries])
    out.kind = [info.kind for info in interface.entries]
    out.depths_eV = [info.depths_eV for info in interface.entries]
    out.bin_density_cm2 = [info.bin_density_cm2 for info in interface.entries]
    out.charges = [info.charges for info in interface.entries]
    out.unknown_entry = interface.u_entry.copy()
    out.unknown_charge = interface.u_charge.copy()
    out.density_cm2 = np.zeros((interface.n_unknowns, nt))
    out.charge_C_cm2 = np.zeros((len(interface.entries), nt))
    out.barrier_eV = np.full(nt, np.nan)
    out.phi_metal = interface.phi_metal
    out.metal_EF_eV = interface.metal_EF_eV
    out.has_interfacial_layer = interface.layer is not None
    for k in range(nt):
        J = Xc[k].size
        n = unpack(Yc[k], interface, nv, J, c0)[0]
        out.density_cm2[:, k] = n
        for e_index in range(len(interface.entries)):
            members = interface.u_entry == e_index
            out.charge_C_cm2[e_index, k] = conditions.q * np.sum(interface.u_charge[members] * n[members])
        out.barrier_eV[k] = interface.node_Ec[0] - interface.metal_EF_eV - kT * Yc[k][0]
    # sheet species of conditions.interfaces (d3rp.interface_reactions): their
    # densities, the atoms they hold (cm^-2, per element) and the potential
    # steps of the dipole species across the left contact (V, semiconductor
    # minus metal) and across the right face (V, outside minus semiconductor)
    faces = interface.get('faces', None)
    if faces is not None:
        sheet = slice(faces.first_unknown, faces.first_unknown + faces.n_sheet)
        out.sheet_species_names = list(faces.sheet_names)
        out.sheet_species_density_cm2 = out.density_cm2[sheet, :].copy()
        elements = np.vstack([face.sheet_elements for face in faces.entries]) if faces.n_sheet else \
            np.zeros((0, 0))
        out.sheet_element_totals_cm2 = (elements.T @ out.sheet_species_density_cm2) if faces.n_sheet else \
            np.zeros((0, nt))
        out.dipole_step_V = kT * (faces.s_dipole_left @ out.sheet_species_density_cm2) if faces.n_sheet else np.zeros(nt)
        out.dipole_step_right_V = (kT * (faces.s_dipole_right @ out.sheet_species_density_cm2) if faces.n_sheet
                                   else np.zeros(nt))
    return out
