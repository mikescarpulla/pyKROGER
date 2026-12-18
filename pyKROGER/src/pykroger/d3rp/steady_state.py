"""Steady state of a wafer under constant drive: the 1D.SS solver of pyKROGER.

MATLAB: D3RP/D3RP_steady_state.m, D3RP_conservation_laws.m.

The steady state solves the residual of the time integration (d3rp.assemble)
with no time terms (a0 = 0, no history): transport, reactions, Poisson, the
contacts and the external circuit (bias V through the series resistance)
with the light's generation, all at the drive of the start of the run
(bias.voltage(0), light.cell_generation(mesh, 0)).

Without time terms the reaction rows of the immobile species (D_depth = 0)
at a node are linearly dependent whenever a combination of them is
conserved by every reaction (e.g. the occupancy of a trap: X+ + X0).  Each
such law (conservation_laws) replaces the row of one of its species (its
pivot) by sum_i l_i c_i = the same sum in the starting state, so the
steady state keeps the amounts of the start.  A species no reaction touches
(e.g. a defect frozen by conditions.frozen_processes) is its own law and
stays as it starts.

Solution path (conditions.solver.steady_state_*; steady_state_method
'continuation' or 'pseudo-transient' starts at step 2 or 3):
 1. Newton on the steady residual at the full drive from the start;
 2. if that fails, continuation: the drive goes from that of the start
    (its voltage vR0 and no generation) to the full drive in steps of a
    fraction lambda, each solved by Newton from the last one; the step
    doubles after an easy solve and halves after a failure;
 3. if the continuation stalls, pseudo-transient: the time integration
    (d3rp.transient) at the drive ramped over steady_state_ramp_s and held,
    in pieces ending at 100, 1e4, ... ramps and at steady_state_time_s, with
    Newton tried from the end of each piece (it stops at the first that
    converges: a time integration near a steady state wastes steps on
    round-off).
Interface states (conditions.interface_defects) and the sheet species of
interfaces (conditions.interfaces) are unknowns of the steady residual: the
total of each bin of states (the sum of its charge states) and each total
of sheet species that the interface reactions conserve (e.g. the occupants
of a site that the reactions only move between charge states, or a sheet
species no reaction touches, such as the fixed dipoles of an interface
file) is held at its start value in place of the row of its largest member, as the conservation laws
of the bulk species are (interface_laws).  Interface reactions that move a
bulk species held by a conservation law, a total with weights other than 1,
species blocked at a layer boundary, an immobile capture carrier of the
states, precipitates, surface growth and a free surface Fermi level use
step 3 directly, in one piece with no Newton check.  The tunneling feedback's energy floor (held
fixed during a time step) is updated from each converged state until it no
longer changes.

Returns (Y, vR, Z, info): Y (nv x J; psi/kBT, ln c), vR (units of kBT), the
interface unknowns Z (or None) and info (method, steps, Newton iterations,
residual of the steady equations relative to their gross terms).
"""

import numpy as np
import scipy.sparse as sparse

from ..struct import Struct
from .assemble import assemble, node_matrix, tunneling_floor
from .light import LightSource, pair_species
from .transient import _index_sets, _lu, transient
from .interface_reactions import FACE, SHEET
from .barrier import contact_metal_fermi_level, schottky_barriers
from .band_to_band_tunneling import band_to_band_tunneling_setup
from .trap_tunneling import field_enhancement_setup, trap_tunneling_setups

STEADY_STATE_DEFAULTS = Struct(steady_state_newton_maxit=60, steady_state_tol=1e-10, steady_state_lambda0=0.02,
                               steady_state_lambda_min=1e-6, steady_state_easy_iterations=8,
                               steady_state_ramp_s=1.0, steady_state_time_s=1e12, steady_state_floor_iterations=20,
                               steady_state_method='auto')


def _setting(conditions, name):
    return conditions.solver.get(name, STEADY_STATE_DEFAULTS[name])


def interface_laws(interface, model, law_weights=None):
    """Conserved totals of the interface unknowns in the steady state: one
    per bin of states (the unknowns of its charge states) and one per total
    of sheet species that the interface reactions conserve (sheet_laws).
    law_weights are the weights of the conservation laws of the bulk species
    (conservation_laws).  Returns a list of member index arrays (the law
    replaces the row of its largest member), or None when the
    steady residual cannot hold the interface (a capture carrier with no
    diffusion, whose node law the states would break, species blocked at a
    layer boundary, or interface reactions whose totals sheet_laws cannot
    hold)."""
    if interface is None:
        return []
    mobile = np.asarray(model.D_depth, dtype=float).ravel() > 0
    if np.size(interface.m_species) and not np.all(mobile[np.asarray(interface.m_species, dtype=int)]):
        return None
    faces = interface.get('faces', None)
    sheet_first = interface.n_unknowns
    sheet = None
    if faces is not None:
        if np.size(faces.get('blocked_species', [])):
            return None
        sheet_first = faces.first_unknown
        if np.size(faces.r_entry):
            sheet = sheet_laws(faces, law_weights)
            if sheet is None:
                return None
    laws = []
    groups = {}
    for u in range(sheet_first):
        groups.setdefault((int(interface.u_entry[u]), int(interface.u_bin[u])), []).append(u)
    for members in groups.values():
        laws.append(np.array(members, dtype=int))
    if sheet is None:
        for u in range(sheet_first, interface.n_unknowns):
            laws.append(np.array([u], dtype=int))
    else:
        for members in sheet:
            laws.append(sheet_first + members)
    return laws


def sheet_laws(faces, law_weights):
    """Totals of sheet species that every interface reaction conserves (the
    left null space of their stoichiometry, in reduced row echelon form):
    e.g. the occupants of a site that the reactions only move between charge
    states.  Returns a list of member index arrays into the sheet species,
    or None when the steady residual cannot hold
    them: no bulk law weights given, a reaction moves a bulk species that a
    conservation law of the bulk holds (that law would then span bulk and
    sheet), or a total has weights other than 1."""
    if law_weights is None:
        return None
    kind = np.asarray(faces.t_kind, dtype=int)
    index = np.asarray(faces.t_index, dtype=int)
    weights = np.asarray(law_weights, dtype=float)
    bulk = index[kind == FACE]
    if bulk.size and weights.size and np.any(weights[:, bulk] != 0):
        return None
    n_sheet = int(faces.n_sheet)
    S = np.zeros((n_sheet, np.size(faces.r_entry)))
    for t in np.flatnonzero(kind == SHEET):
        S[index[t], faces.t_reaction[t]] += faces.t_side[t] * faces.t_nu[t]
    R, pivots = rref(S.T)
    free = [c for c in range(n_sheet) if c not in pivots]
    if not free:
        return []
    basis = np.zeros((len(free), n_sheet))
    for k, f in enumerate(free):
        basis[k, f] = 1.0
        for r, p in enumerate(pivots):
            basis[k, p] = -R[r, f]
    L, law_pivots = rref(basis)
    laws = []
    for row in L[:len(law_pivots)]:
        members = np.flatnonzero(row)
        if np.any(np.abs(row[members] - 1.0) > 1e-12):
            return None
        laws.append(members.astype(int))
    return laws


def rref(A, tol=1e-10):
    """Reduced row echelon form (partial pivoting on each column in turn);
    returns (R, pivot columns).  Entries below tol times the largest entry
    are zero.  The same steps as KROGER's D3RP_conservation_laws.m."""
    R = np.array(A, dtype=float)
    rows, cols = R.shape
    scale = np.max(np.abs(R)) if R.size else 0.0
    threshold = tol * max(scale, 1.0)
    pivots = []
    r = 0
    for c in range(cols):
        if r >= rows:
            break
        k = r + int(np.argmax(np.abs(R[r:, c])))
        if abs(R[k, c]) <= threshold:
            R[r:, c] = 0.0
            continue
        R[[r, k]] = R[[k, r]]
        R[r] = R[r] / R[r, c]
        for i in range(rows):
            if i != r:
                R[i] = R[i] - R[i, c] * R[r]
        R[np.abs(R) <= threshold] = 0.0
        pivots.append(c)
        r += 1
    return R, pivots


def conservation_laws(model, mesh, bcL, bcR):
    """Combinations of species conserved by every reaction (the left null
    space of the stoichiometry S), in reduced row echelon form over the
    species ordered as: mobile species with a surface boundary condition
    (their combinations are not conserved: dropped), other mobile species
    (global laws: the amount in the wafer, sum_j V_j sum_i l_i c_ij), then
    the immobile species (laws at every node).  Returns a Struct with
    weights (laws x Ns), pivot (the species whose row each law replaces),
    is_global, node (the node whose pivot row a global law replaces: the
    largest starting amount of the pivot, set by steady_state), names and
    active (laws x J: a node law is off at a boundary node where one of its
    species has a surface boundary condition)."""
    Ns = model.Ns
    S = model.rx.S.toarray() if sparse.issparse(model.rx.S) else np.asarray(model.rx.S, dtype=float)
    S = S[:Ns]
    mobile = np.asarray(model.D_depth) > 0
    surface = np.asarray(bcL.type) != 0
    if not mesh.symmetric:
        surface = surface | (np.asarray(bcR.type) != 0)
    exchanged = np.flatnonzero(mobile & surface)
    closed = np.flatnonzero(mobile & ~surface)
    immobile = np.flatnonzero(~mobile)
    order = np.concatenate([exchanged, closed, immobile]).astype(int)
    if S.shape[1] == 0:
        basis = np.eye(Ns)
    else:
        R, pivots = rref(S[order, :].T)
        free = [c for c in range(Ns) if c not in pivots]
        basis = np.zeros((len(free), Ns))
        for k, f in enumerate(free):
            basis[k, f] = 1.0
            for r, p in enumerate(pivots):
                basis[k, p] = -R[r, f]
    weights = np.zeros((0, Ns))
    pivot = np.zeros(0, dtype=int)
    is_global = np.zeros(0, dtype=bool)
    if basis.shape[0]:
        L, law_pivots = rref(basis)
        L = L[:len(law_pivots)]
        law_pivots = np.asarray(law_pivots, dtype=int)
        keep = law_pivots >= exchanged.size
        L = L[keep]
        law_pivots = law_pivots[keep]
        weights = np.zeros((L.shape[0], Ns))
        weights[:, order] = L
        pivot = order[law_pivots]
        is_global = law_pivots < exchanged.size + closed.size
    J = mesh.J
    active = np.ones((weights.shape[0], J), dtype=bool)
    in_law = weights != 0
    active[:, 0] = ~np.any(in_law & (np.asarray(bcL.type)[None, :] != 0), axis=1)
    if not mesh.symmetric:
        active[:, J - 1] = ~np.any(in_law & (np.asarray(bcR.type)[None, :] != 0), axis=1)
    active[is_global] = False
    insulator = model.get('insulator', None)
    if insulator is not None:
        # an insulator node holds no species (its rows hold c = 0)
        active[:, insulator.nodes] = False
    profile = model.get('band_profile', None)
    if profile is not None and 'species_absent' in profile:
        # a law whose species are all absent at a node (d3rp.layer_databases)
        for k in range(weights.shape[0]):
            members = np.flatnonzero(in_law[k])
            active[k, np.all(profile.species_absent[members], axis=0)] = False
    names = []
    for k in range(weights.shape[0]):
        terms = [(f'{weights[k, i]:g} ' if weights[k, i] != 1 else '') + model.names[i]
                 for i in np.flatnonzero(weights[k])]
        names.append(' + '.join(terms) + (' (in the wafer)' if is_global[k] else ''))
    return Struct(weights=weights, pivot=pivot, is_global=is_global, node=np.zeros(weights.shape[0], dtype=int),
                  names=names, active=active)


class _Drive:
    """The drive at a fraction lam of the way from the start to the run's drive."""

    def __init__(self, conditions, model, mesh, bias, light, vR0):
        kT = conditions.kB * conditions.T_anneal
        self.kT = kT
        self.V_start = vR0 * kT
        self.V_target = bias.voltage(0.0) if bias is not None else None
        self.R_over_kT = bias.series_resistance / kT if bias is not None else None
        self.generation = light.cell_generation(mesh, 0.0) if light is not None else None
        self.generation_species = pair_species(model, conditions) if light is not None else None

    def apply(self, ts, lam):
        if self.V_target is not None:
            V = self.V_start + lam * (self.V_target - self.V_start)
            ts.bias = Struct(V_over_kT=V / self.kT, R_over_kT=self.R_over_kT)
        if self.generation is not None:
            ts.generation = lam * self.generation
            ts.generation_species = self.generation_species
        return ts


class _SteadyProblem:
    """Steady residual with the conservation rows, and its Newton solve."""

    def __init__(self, model, conditions, mesh, bcL, bcR, laws, totals, totals_global, drive, interface=None,
                 state_laws=(), state_totals=()):
        self.model = model
        self.conditions = conditions
        self.mesh = mesh
        self.bcL = bcL
        self.bcR = bcR
        self.laws = laws
        self.totals = totals
        self.drive = drive
        self.nv = model.Ns + 1
        self.sv = conditions.solver
        self.c0 = self.sv.c_shift
        floating = not mesh.symmetric
        self.tunneling_feedback = floating and bool(conditions.get('schottky_tunneling_feedback', False))
        # the barriers of the tunneling feedback and of the metal-trap exchange
        # (pykroger.d3rp.barrier), each with the Fermi level of its contact's metal
        kT = conditions.kB * conditions.T_anneal
        self.barriers = schottky_barriers(model, conditions) if self.tunneling_feedback else []
        self.trap_setups = trap_tunneling_setups(model, conditions, mesh) if floating else []
        self.field_enhancement = field_enhancement_setup(model, conditions)
        self.band_to_band_tunneling = band_to_band_tunneling_setup(model, conditions)
        self.barrier_EF_eV = [contact_metal_fermi_level(b, bcL if b.side == 'left' else bcR, kT) for b in self.barriers]
        self.trap_EF_eV = [contact_metal_fermi_level(s.barrier, bcL if s.barrier.side == 'left' else bcR, kT)
                           for s in self.trap_setups]
        self.floor_eV = None
        is_u, is_phi, _, N = _index_sets(model, mesh, bcL, bcR, interface)
        self.interface = interface
        self.state_laws = list(state_laws)
        self.state_totals = np.asarray(state_totals, dtype=float)
        self.is_u = is_u
        self.is_phi = is_phi
        self.N = N
        # rows replaced by the conservation laws (node-major: row = j*nv + 1 + pivot)
        rows = []
        law_index = []
        node_index = []
        for k, p in enumerate(laws.pivot):
            for j in np.flatnonzero(laws.active[k]):
                rows.append(j * self.nv + 1 + p)
                law_index.append(k)
                node_index.append(j)
        for k in np.flatnonzero(laws.is_global):
            rows.append(laws.node[k] * self.nv + 1 + laws.pivot[k])
        self.law_rows = np.array(rows, dtype=int)
        self.global_totals = totals_global
        self.law_index = np.array(law_index, dtype=int)
        self.law_node = np.array(node_index, dtype=int)

    def set_floor(self, y):
        if self.tunneling_feedback:
            # one floor per barrier (a right barrier's frame moves with vR, the last unknown)
            self.floor_eV = np.array([tunneling_floor(y, self.model, self.conditions, self.mesh, b, EF,
                                                      y[-1] if b.side == 'right' else 0.0)
                                      for b, EF in zip(self.barriers, self.barrier_EF_eV)])

    def time_step(self, lam):
        model = self.model
        ts = Struct(a0=0.0, dt=1.0, H=np.zeros((model.Ns, self.mesh.J)), HD=0.0)
        if self.trap_setups:
            ts.trap_tunneling = [Struct(setup=s, metal_EF_eV=EF) for s, EF in zip(self.trap_setups, self.trap_EF_eV)]
        if self.field_enhancement is not None:
            ts.field_enhancement = self.field_enhancement
        if self.band_to_band_tunneling is not None:
            ts.band_to_band_tunneling = self.band_to_band_tunneling
        if self.tunneling_feedback:
            ts.tunneling = [Struct(barrier=b, metal_EF_eV=EF, floor_eV=float(f))
                            for b, EF, f in zip(self.barriers, self.barrier_EF_eV, self.floor_eV)]
        if self.interface is not None:
            ts.interface = self.interface
            ts.H_interface = np.zeros(self.interface.n_unknowns)
            ts.steady_scale_time_s = float(_setting(self.conditions, 'steady_state_time_s'))
        return self.drive.apply(ts, lam)

    def residual(self, y, lam, need_jacobian):
        F, Jm, aux = assemble(y, self.model, self.conditions, self.mesh, self.bcL, self.bcR, self.time_step(lam),
                              need_jacobian)
        if self.law_rows.size == 0 and not self.state_laws:
            return F, Jm
        Y = node_matrix(y, self.nv, self.mesh.J)
        exp_w = np.exp(Y[1:])
        c = np.maximum(exp_w - self.c0, 0)
        weights = self.laws.weights
        atol = self.sv.atol_conc
        F = F.copy()
        entries_rows = []
        entries_cols = []
        entries_values = []
        for row, k, j in zip(self.law_rows[:self.law_index.size], self.law_index, self.law_node):
            total = self.totals[k, j]
            scale = max(abs(total), atol)
            F[row] = (weights[k] @ c[:, j] - total) / scale
            if need_jacobian:
                species = np.flatnonzero(weights[k])
                entries_rows.extend([row] * species.size)
                entries_cols.extend(list(j * self.nv + 1 + species))
                entries_values.extend(list(weights[k, species] * exp_w[species, j] / scale))
        volume = self.mesh.V
        for k in np.flatnonzero(self.laws.is_global):
            row = self.laws.node[k] * self.nv + 1 + self.laws.pivot[k]
            total = self.global_totals[k]
            scale = max(abs(total), atol * np.sum(volume))
            F[row] = (np.sum(volume * (weights[k] @ c)) - total) / scale
            if need_jacobian:
                for i in np.flatnonzero(weights[k]):
                    entries_rows.extend([row] * self.mesh.J)
                    entries_cols.extend(list(np.arange(self.mesh.J) * self.nv + 1 + i))
                    entries_values.extend(list(volume * weights[k, i] * exp_w[i] / scale))
        # interface states: the total of each bin, a sheet species no reaction touches held
        state_rows = np.zeros(0, dtype=int)
        if self.state_laws:
            first = self.nv * self.mesh.J
            exp_z = np.exp(y[first:first + self.interface.n_unknowns])
            n = np.maximum(exp_z - self.c0, 0)
            # each law replaces the row of its largest member: a member far
            # below the resolution c_shift leaves its row's balance to the
            # law, so the rows kept are those of members that are resolved
            state_rows = np.array([first + members[int(np.argmax(n[members]))] for members in self.state_laws],
                                  dtype=int)
            for row, members, total in zip(state_rows, self.state_laws, self.state_totals):
                scale = abs(total) if total != 0 else 1.0
                F[row] = (np.sum(n[members]) - total) / scale
                if need_jacobian:
                    entries_rows.extend([row] * members.size)
                    entries_cols.extend(list(first + members))
                    entries_values.extend(list(exp_z[members] / scale))
        if need_jacobian:
            keep = np.ones(Jm.shape[0])
            keep[self.law_rows] = 0.0
            keep[state_rows] = 0.0
            Jm = sparse.diags(keep) @ Jm
            Jm = Jm + sparse.csr_matrix((entries_values, (entries_rows, entries_cols)), shape=Jm.shape)
            Jm = Jm.tocsr()
        return F, Jm

    def newton(self, y_start, lam):
        """Damped Newton on the steady residual; returns (y, converged, iterations)."""
        sv = self.sv
        is_u = self.is_u
        is_phi = self.is_phi
        w_min = np.log(self.c0)
        tol = _setting(self.conditions, 'steady_state_tol')
        maxit = int(_setting(self.conditions, 'steady_state_newton_maxit'))
        y = y_start.copy()
        d_previous = np.inf
        for it in range(1, maxit + 1):
            F, Jm = self.residual(y, lam, True)
            if not np.all(np.isfinite(F)):
                return y, False, it
            row_scale = 1 / np.asarray(abs(Jm).max(axis=1).todense()).ravel()
            try:
                lu = _lu(sparse.diags(row_scale) @ Jm)
            except RuntimeError:
                return y, False, it
            dy = -lu.solve(row_scale * F)
            if not np.all(np.isfinite(dy)):
                return y, False, it
            dp = np.max(np.abs(dy[is_phi]))
            c_before = np.maximum(np.exp(y[is_u]) - self.c0, 0)
            weight_before = c_before / (c_before + sv.atol_conc)
            dy_u = dy[is_u]
            clipped = bool(np.any((np.abs(dy_u) > sv.du_limit) & (weight_before > 1e-6))) or dp > sv.dphi_limit
            dy[is_u] = np.clip(dy_u, -sv.du_limit, sv.du_limit)
            dy[is_phi] = np.clip(dy[is_phi], -sv.dphi_limit, sv.dphi_limit)
            y_old = y
            y = y + dy
            y[is_u] = np.maximum(np.minimum(y[is_u], sv.u_max), w_min)
            c_after = np.maximum(np.exp(y[is_u]) - self.c0, 0)
            weight = np.maximum(c_after / (c_after + sv.atol_conc), weight_before)
            error_u = np.max(np.abs(y[is_u] - y_old[is_u]) * weight)
            dp = np.max(np.abs(y[is_phi] - y_old[is_phi]))
            d_now = max(error_u, dp)
            if not clipped and d_now < tol:
                return y, True, it
            # round-off floor: tiny updates that stop decreasing
            if not clipped and d_now < 1e3 * tol and d_now > 0.5 * d_previous:
                return y, True, it
            d_previous = d_now
        return y, False, maxit

    def relative_residual(self, y):
        """Largest steady residual relative to the gross terms of its row (the
        scaled residual of assemble), each species row weighted by c/(c +
        atol_conc) as in the Newton test (a species far below atol_conc,
        e.g. at a contact that empties it, is resolved only to c_shift)."""
        F = self.residual(y, 1.0, False)[0]
        weight = np.ones(F.size)
        c = np.maximum(np.exp(y[self.is_u]) - self.c0, 0)
        weight[self.is_u] = c / (c + self.sv.atol_conc)
        return float(np.max(np.abs(F) * weight))

    def solve_with_floor(self, y, lam):
        """Newton at lam, with the tunneling floor updated from the converged state until it holds."""
        iterations = 0
        rounds = int(_setting(self.conditions, 'steady_state_floor_iterations'))
        for _ in range(max(rounds, 1)):
            floor_before = self.floor_eV
            y_new, converged, it = self.newton(y, lam)
            iterations += it
            if not converged:
                return y, False, iterations
            y = y_new
            if not self.tunneling_feedback:
                return y, True, iterations
            self.set_floor(y)
            if floor_before is not None and np.max(np.abs(self.floor_eV - floor_before), initial=0.0) < 1e-12:
                return y, True, iterations
        return y, True, iterations


def _pseudo_transient(model, conditions, defects, mesh, bcL, bcR, Y0, bias, vR0, light, interface, Z0, duration_s,
                      ramp):
    """Time integration for duration_s with the light as at t = 0 and the bias
    at that of t = 0, ramped linearly from the start's voltage over
    steady_state_ramp_s when ramp is true (a bias table on a copy of the
    conditions)."""
    from .time_dependent import BiasProtocol
    run_conditions = Struct(conditions)
    ramp_s = float(_setting(conditions, 'steady_state_ramp_s'))
    run_conditions.t_out = np.array([duration_s])
    steady_bias = None
    if bias is not None:
        V_target = bias.voltage(0.0)
        for field in ('bias_function', 'bias_breakpoints_s'):
            run_conditions.pop(field, None)
        if ramp:
            run_conditions.bias_times_s = np.array([0.0, ramp_s])
            run_conditions.bias_voltages_V = np.array([vR0 * conditions.kB * conditions.T_anneal, V_target])
            run_conditions.t_out = np.array([ramp_s, duration_s])
        else:
            run_conditions.bias_times_s = np.array([0.0])
            run_conditions.bias_voltages_V = np.array([V_target])
        steady_bias = BiasProtocol(run_conditions)
    steady_light = None
    if light is not None:
        for field in ('light_times_s', 'light_factors'):
            run_conditions.pop(field, None)
        if 'generation_function' not in run_conditions:
            run_conditions.light_photon_flux_cm2_s = conditions.light_photon_flux_cm2_s * light.intensity.value(0.0)
        steady_light = LightSource(run_conditions)
    return transient(model, run_conditions, defects, mesh, bcL, bcR, Y0, bias=steady_bias, vR0=vR0, light=steady_light,
                     interface=interface, Z0=Z0)


def _pseudo_transient_ends(conditions):
    """End times of the pieces of the time integration: 100 ramps, then a
    factor 100 each, to steady_state_time_s (one piece when no Newton check
    is possible)."""
    ramp_s = float(_setting(conditions, 'steady_state_ramp_s'))
    t_long = float(_setting(conditions, 'steady_state_time_s'))
    ends = []
    t = 100 * ramp_s
    while t < t_long:
        ends.append(t)
        t = 100 * t
    ends.append(t_long)
    return ends


def _unpack(y, model, mesh, interface, c0):
    nv = model.Ns + 1
    J = mesh.J
    Y = node_matrix(y, nv, J).copy()
    Y[1:] = np.log(np.maximum(np.exp(Y[1:]) - c0, 0) + np.finfo(float).tiny)
    n_nodes = nv * J
    Z = None
    if interface is not None:
        Z = y[n_nodes:n_nodes + interface.n_unknowns].copy()
    vR = float(y[-1]) if not mesh.symmetric else 0.0
    return Y, vR, Z


def steady_state(model, conditions, defects, mesh, bcL, bcR, Y0, bias=None, vR0=0.0, light=None, interface=None,
                 Z0=None):
    """Steady state at the run's drive from the start state Y0 (nv x J: psi/kBT,
    ln c), vR0 (kBT) and the interface unknowns Z0; see the module text."""
    sv = conditions.solver
    c0 = sv.c_shift
    kT = conditions.kB * conditions.T_anneal
    Ystart = np.array(Y0, dtype=float)
    c_start = np.exp(Ystart[1:])
    Ystart[1:] = np.log(c_start + c0)
    y0 = Ystart.ravel(order='F')
    floating = not mesh.symmetric
    laws = conservation_laws(model, mesh, bcL, bcR)
    state_laws = interface_laws(interface, model, laws.weights)
    states_in_residual = interface is not None and state_laws is not None
    state_totals = []
    if states_in_residual:
        z0 = np.asarray(Z0, dtype=float).ravel()
        y0 = np.append(y0, z0)
        n0 = np.maximum(np.exp(z0) - c0, 0)
        state_totals = [float(np.sum(n0[members])) for members in state_laws]
    if floating:
        y0 = np.append(y0, vR0)
    info = Struct(method='', lambda_steps=0, newton_iterations=0, failed_steps=0, laws=[], relative_residual=np.nan,
                  converged=False, pseudo_transient_steps=0)
    reasons = []
    if state_laws is None:
        faces = interface.get('faces', Struct())
        reasons.append('interface reactions' if np.size(faces.get('r_entry', []))
                       else 'species blocked at a layer boundary' if np.size(faces.get('blocked_species', []))
                       else 'interface states with a capture carrier that does not diffuse')
        state_laws = []
    if model.get('precips_index', None) is not None and np.size(model.precips_index) > 0:
        reasons.append('precipitates')
    if conditions.get('surface_growth_flag', 'Off') == 'On':
        reasons.append('surface growth')
    if bool(bcL.get('EF_free', False)):
        reasons.append('a free surface Fermi level')

    info.laws = laws.names
    totals = laws.weights @ c_start
    totals_global = np.sum(mesh.V[None, :] * totals, axis=1)
    for k in np.flatnonzero(laws.is_global):
        laws.node[k] = int(np.argmax(c_start[laws.pivot[k]]))
    drive = _Drive(conditions, model, mesh, bias, light, vR0)
    problem = _SteadyProblem(model, conditions, mesh, bcL, bcR, laws, totals, totals_global, drive,
                             interface if states_in_residual else None, state_laws, state_totals)
    if laws.names:
        print(f'Steady state: {len(laws.names)} conserved combinations held at their start values: '
              + '; '.join(laws.names))

    y = None
    method = str(_setting(conditions, 'steady_state_method'))
    if method not in ('auto', 'continuation', 'pseudo-transient'):
        raise ValueError("conditions.solver.steady_state_method must be 'auto', 'continuation' or 'pseudo-transient'")
    if method == 'pseudo-transient':
        reasons.append('conditions.solver.steady_state_method')
    if not reasons:
        # 1. Newton at the full drive
        converged = False
        if method == 'auto':
            problem.set_floor(y0)
            y_try, converged, it = problem.solve_with_floor(y0, 1.0)
            info.newton_iterations += it
        if converged:
            y = y_try
            info.method = 'Newton'
        else:
            # 2. continuation in the drive
            problem.set_floor(y0)
            lam = 0.0
            step = float(_setting(conditions, 'steady_state_lambda0'))
            step_min = float(_setting(conditions, 'steady_state_lambda_min'))
            easy = int(_setting(conditions, 'steady_state_easy_iterations'))
            y_lam = y0.copy()
            while lam < 1.0 and step >= step_min:
                lam_next = min(1.0, lam + step)
                floor_saved = problem.floor_eV
                y_try, converged, it = problem.solve_with_floor(y_lam, lam_next)
                info.newton_iterations += it
                if converged:
                    lam = lam_next
                    y_lam = y_try
                    info.lambda_steps += 1
                    if it <= easy:
                        step = 2 * step
                else:
                    problem.floor_eV = floor_saved
                    info.failed_steps += 1
                    step = step / 2
            if lam >= 1.0:
                y = y_lam
                info.method = 'continuation'
            else:
                reasons.append(f'the continuation stalled at {100 * lam:.4g}% of the drive')
    if y is None:
        # 3. pseudo-transient
        print(f'Steady state: pseudo-transient time integration ({", ".join(reasons)})')
        newton_check = (interface is None or problem.interface is not None) and not any(
            r in reasons for r in ('precipitates', 'surface growth', 'a free surface Fermi level'))
        ends = _pseudo_transient_ends(conditions) if newton_check else [float(_setting(conditions,
                                                                                      'steady_state_time_s'))]
        info.method = 'pseudo-transient'
        Y_piece, vR_piece, Z_piece = Y0, vR0, Z0
        t_done = 0.0
        y_end = None
        for end in ends:
            sol = _pseudo_transient(model, conditions, defects, mesh, bcL, bcR, Y_piece, bias, vR_piece, light,
                                    interface, Z_piece, end - t_done, t_done == 0.0)
            info.pseudo_transient_steps += sol.nsteps
            t_done = end
            y_end = sol.Yc[-1]
            if newton_check:
                # Newton from the end of this piece (same mesh: no growth)
                problem.set_floor(y_end)
                y_try, converged, it = problem.solve_with_floor(y_end, 1.0)
                info.newton_iterations += it
                if converged:
                    y = y_try
                    info.method = 'pseudo-transient + Newton'
                    print(f'Steady state: Newton converged after time integration to {end:g} s')
                    break
            Y_piece, vR_piece, Z_piece = _unpack(y_end, model, mesh, interface, c0)
        if y is None:
            y = y_end
            info.converged = False
            info.relative_residual = np.nan
            Y, vR, Z = _unpack(y, model, mesh, interface, c0)
            print(f'Steady state: end of the time integration to {t_done:g} s (no Newton check)')
            return Y, vR, Z, info
    info.converged = True
    info.relative_residual = problem.relative_residual(y)
    Y, vR, Z = _unpack(y, model, mesh, interface, c0)
    print(f'Steady state ({info.method}): {info.newton_iterations} Newton iterations'
          + (f', {info.lambda_steps} drive steps ({info.failed_steps} halved)' if info.lambda_steps else '')
          + (f', {info.pseudo_transient_steps} time steps' if info.pseudo_transient_steps else '')
          + f'; V = {vR * kT:+.4f} V; largest scaled residual {info.relative_residual:.1e}')
    return Y, vR, Z, info
