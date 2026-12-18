"""Residual and Jacobian of the coupled drift-diffusion-reaction-Poisson system.

MATLAB: D3RP/D3RP_assemble.m.

Unknowns (node-major ordering, nv = Ns + 1 per node; 0-based):
  y[nv*j]         = phi_j = psi_j/kBT
  y[nv*j + 1 + i] = w_ij  = ln(c_ij + c0), the shifted-log concentration:
                    ln(c) for c >> c0 (positivity, 40 decades of range),
                    linear for c << c0, which keeps the Jacobian well
                    conditioned for negligible species (c0 = conditions.solver.c_shift)
  y[nv*J + u]     = z_u = ln(n_u + c0), the sheet density (cm^-2) of every
                    charge state of the interface states
                    (conditions.interface_defects, d3rp.interface_states),
                    when there are any
  y[-1]           = vR (full wafer, not mesh.symmetric): offset of the
                    electron electrochemical potential at x = L relative to
                    x = 0 (in kBT)

Species i at node j (finite volume of width V_j):
  V_j*(a0*c_ij + H_ij)/dt + Flux_i(j+1/2) - Flux_i(j-1/2) - V_j*R_ij = 0
Scharfetter-Gummel flux driven by the electrochemical potential gradient:
  Flux = (D/h)*[B(dW)*c_j - B(-dW)*c_j+1],  dW = q*(phi_j+1 - phi_j) + (delta_j+1 - delta_j)
(delta: degeneracy correction of the electronic carriers, site-exclusion
excess of the species on limited site types, d3rp.site_exclusion)
with D = model.D_depth (along conditions.depth_direction), times mu(E)/mu0
for a carrier with a saturation velocity (d3rp.velocity_saturation); zero
on a face that touches a node of an insulator layer, whose species rows hold
c = 0 (d3rp.layers, insulator_flag).  Robin contacts: flux v*(c - c_s) into the contact, v raised by the
image-force lowering at a thermionic contact (d3rp.thermionic_contact).  Mediated
diffusion: D of a mediated species at face j+1/2 is D*(a_j + a_j+1)/2, a =
model.med.A @ c.  Poisson: -(eps/h)(psi_j+1 - psi_j) + (eps/h)(psi_j -
psi_j-1) - e*V_j*sum_i q_i c_ij = 0.  Floating wafer: total current through
the first face is zero, e*sum_i q_i*Flux_i(3/2) + d/dt[eps*E(3/2)] = 0.
With an applied bias (ts.bias) that row is the external circuit instead:
vR = (V - R_s*J_total)/kBT, J_total = the same total current density.
Tunneling feedback (ts.tunneling, conditions.schottky_tunneling_feedback,
d3rp.schottky_tunneling): the electrons that tunnel through the left
Schottky barrier are a generation term of the electron balance at their exit
points, computed from the barrier and E_Fn of the current iterate; their
flux across the first face adds -e*flux to the total current, and the
Jacobian holds the dense block of the nodes within the tunneling depth.
Interface states (ts.interface, d3rp.interface_states): their rate rows
(a0*n + H)/dt - production follow the node rows; their captures are losses
of the carriers at their node, and their charge is a sheet charge in the
Poisson row of their node.  With an interfacial layer at the left contact
the first Poisson row is Gauss's law across the layer,
... + (eps_i*kBT/delta)*(phi_0 - phi_metal) = 0, phi_0 is solved and the
contact species' surface densities follow phi_0.
Trap-assisted tunneling (ts.trap_tunneling, conditions.schottky_trap_tunneling_*,
d3rp.trap_tunneling): traps within the depth exchange electrons with the
metal at rate R (metal -> trap), a loss of the empty trap and a gain of the
filled one at their node; the electrons cross the faces between the contact
and the node, so -e times their flux at the first face is part of the total
current, and the Jacobian holds the dense block of the trap rows and the phi
of the nodes within the depth.  Field enhancement (ts.field_enhancement,
conditions.trap_field_enhancement_reactions): the forward and backward rates
of the chosen reactions times 1 + Gamma(F) at each node (Hurkx), with the
derivatives through the field at the node.  Poole-Frenkel lowering
(conditions.trap_poole_frenkel_reactions): the emission (backward) rate also
times exp(dE/kT), dE = sqrt(q|F|/(pi eps0 eps_r)), and Gamma at the lowered
depth when the reaction has both.
Band-to-band tunneling (ts.band_to_band_tunneling,
conditions.band_to_band_tunneling_*, d3rp.band_to_band_tunneling): the
local Hurkx rate U = A|F|^sigma exp(-F0/|F|)(np - ni^2)/((n + ni)(p + ni))
removes (or, negative, makes) band electron-hole pairs at each node, with
the derivatives through n, p and the field at the node.
"""

import numpy as np
import scipy.sparse as sparse

from ..carriers import carrier_degeneracy
from ..kinetics.network import kinetic_bernoulli, kinetic_reaction_jacobian, kinetic_reaction_rates
from ..kinetics.precipitates import precips_rates_columns, precips_sink_strength_columns
from ..struct import Struct
from .band_to_band_tunneling import band_to_band_tunneling_rate
from .barrier import device_face_current, device_face_flux, frame_energies, frame_nodes, frame_positions_nm
from .geometry import surface_concentrations
from .interface_states import interface_terms, interfacial_surface_values
from .layer_bands import face_permittivity, node_lnN, node_shift
from .layer_databases import face_diffusion
from .schottky_tunneling import floor_to_hold, tunneling_floor_eV, tunneling_source
from .site_exclusion import site_exclusion_coupling, site_exclusion_excess
from .thermionic_contact import image_force_factor
from .trap_tunneling import field_enhancement_factors, node_depths, trap_node_shifts, trap_tunneling_terms
from .velocity_saturation import face_mobility_factor, velocity_saturation_inputs

TINY = 1e-300
TUNNELING_EFN_MARGIN_KT = 40.0
TUNNELING_C_FLOOR = 1e-200


def node_matrix(y, nv, J):
    """The nv x J array of the node unknowns of y (column j = node j)."""
    return np.reshape(y[:nv * J], (nv, J), order='F')


def _robin_velocity(bc, phi_surface, phi_inner, h, kT):
    """Robin velocities of one contact (one per species) with the image-force
    lowering of a thermionic contact: (velocity, dln velocity/d phi_inner,
    dln velocity/d phi_surface, mask of the lowered species)."""
    velocity = np.asarray(bc.v, dtype=float)
    charge = bc.get('image_force_charge', None)
    if charge is None or not np.any(np.asarray(charge) != 0):
        zero = np.zeros(velocity.size)
        return velocity, zero, zero, np.zeros(velocity.size, dtype=bool)
    factor, dln_inner, dln_surface = image_force_factor(bc, phi_surface, phi_inner, h, kT)
    return velocity * factor, dln_inner, dln_surface, np.asarray(charge) != 0


def tunneling_floor(y, model, conditions, mesh, barrier, metal_EF_eV, vR=0.0, held_eV=None):
    """Energy floor of the tunneling source of one barrier (pykroger.d3rp.barrier)
    for one time step, from the accepted state y at its start (the floor_eV of
    its ts.tunneling entry); vR: the right contact's offset in y (right
    barriers).  held_eV (solver.tunneling_floor_hold): the floor of the step
    before, kept while it is still good (schottky_tunneling.floor_to_hold)."""
    nv = model.Ns + 1
    Y = node_matrix(y, nv, mesh.J)
    phi = Y[0]
    c = np.maximum(np.exp(Y[1:]) - conditions.solver.c_shift, 0)
    lnc = np.log(np.maximum(c, TINY))
    icar = np.asarray(model.icar)
    delta_carriers = carrier_degeneracy(lnc[icar] - node_lnN(model, icar), model.car_is_band, model.car_degen,
                                        conditions)[0]
    kT = conditions.kB * conditions.T_anneal
    # the carriers are the first species, so delta_carriers is indexed by species too
    band, quasi_fermi = frame_energies(barrier, model, phi, metal_EF_eV, kT, vR, lnc, delta_carriers)
    positions = frame_positions_nm(barrier, mesh.x)
    fresh = tunneling_floor_eV(positions, band, quasi_fermi, conditions.T_anneal, conditions,
                               constants=barrier.constants)
    return floor_to_hold(positions, band, conditions.T_anneal, conditions, held_eV, fresh,
                         constants=barrier.constants)


def assemble(y, model, conditions, mesh, bcL, bcR, ts, need_jacobian):
    """Residual F(y), Jacobian dF/dy (csr, or None) and auxiliary results.

    ts: time-step Struct with a0, dt, H (Ns x J history), HD (history of
    the displacement field at the first face, floating case); ts.noscale =
    True returns the unscaled residual and Jacobian.
    """
    Ns = model.Ns
    nv = Ns + 1
    J = mesh.J
    N = nv * J
    # interface states (conditions.interface_defects, d3rp.interface_states):
    # their unknowns follow the node unknowns, before vR
    interface = ts.get('interface', None)
    nU = interface.n_unknowns if interface is not None else 0
    N += nU
    interfacial = interface is not None and interface.layer is not None
    # dipole sheet species at the left contact (d3rp.interface_reactions): the
    # contact potential steps with their densities
    dipolar = interface is not None and interface.get('faces', None) is not None and interface.faces.has_dipole
    floating = not mesh.symmetric
    if floating:
        N += 1
    # free surface Fermi level (conditions.EFs_ref = 'equilibrium'): phi at the
    # first node is the unknown surface Fermi level, EFs = E_ref + kBT*phi_0
    # (gauge: the electron electrochemical potential at the surface is E_ref);
    # the Poisson row of that node keeps zero field at the outer face (no
    # surface charge), so the wafer stays neutral and, with the charge-
    # conserving species balances, no net charge crosses the surface
    EF_free = bool(bcL.get('EF_free', False))
    if EF_free and not mesh.symmetric:
        raise NotImplementedError("conditions.EFs_ref = 'equilibrium' is implemented for the symmetric half wafer only")
    c0 = conditions.solver.c_shift
    Y = node_matrix(y, nv, J)
    phi = Y[0]
    w = Y[1:]
    dc_dw = np.exp(w)
    c = np.maximum(dc_dw - c0, 0)
    lnc = np.log(np.maximum(c, TINY))
    dlnc_dw = dc_dw / np.maximum(c, TINY)
    icar = model.icar
    a0 = ts.a0
    dt = ts.dt
    h = mesh.h
    volume = mesh.V
    e = conditions.q
    kT = conditions.kB * conditions.T_anneal
    # position-dependent bands of a layered wafer (d3rp.layer_bands): the
    # permittivity of every face and the shifts s of every species and node
    band_shift = node_shift(model, kT)
    if band_shift is None:
        eps_kT = conditions.eps_r * conditions.eps0 * kT
        eps_kT_first = eps_kT
    else:
        eps_kT = face_permittivity(model, conditions, J - 1) * conditions.eps0 * kT
        eps_kT_first = eps_kT[0]
    q = model.q
    if EF_free:
        EFs_now = bcL.E_ref + kT * phi[0]
        surface_c_left = surface_concentrations(model, conditions, bcL, EFs_now)
        # d ln(c_s + c0)/d phi_0 by a finite difference (carriers: Fermi-Dirac)
        dphi_fd = 1e-6
        surface_c_shifted = surface_concentrations(model, conditions, bcL, EFs_now + kT * dphi_fd)
        dlnc_surface_dphi = (np.log(surface_c_shifted + c0) - np.log(surface_c_left + c0)) / dphi_fd
    elif interfacial or dipolar:
        # interfacial layer at the left contact: phi_0 is solved and the
        # surface densities follow it (also when dipoles step the contact potential)
        surface_c_left, dc_surface_dphi = interfacial_surface_values(interface, bcL.c, q, phi[0])
        dlnc_surface_dphi = dc_surface_dphi / (surface_c_left + c0)
    else:
        surface_c_left = bcL.c

    # degeneracy corrections of the electronic carriers (derivatives w.r.t. ln c)
    delta = np.zeros((Ns, J))
    ddelta = np.zeros((Ns, J))
    delta[icar], ddelta[icar] = carrier_degeneracy(lnc[icar] - node_lnN(model, icar), model.car_is_band,
                                                   model.car_degen, conditions)
    # site exclusion: excess chemical potential of the species on limited
    # site types (d3rp.site_exclusion); its derivatives couple the species
    # that share a site, so they are added to the Jacobian separately
    site_exclusion = model.get('site_exclusion', None)
    if site_exclusion is not None:
        gamma, free_sites = site_exclusion_excess(site_exclusion, c)
        delta[site_exclusion.species] += gamma[site_exclusion.species]

    # transport (Scharfetter-Gummel)
    dphi = phi[1:] - phi[:-1]
    xarg = q[:, None] * dphi[None, :] + delta[:, 1:] - delta[:, :-1]
    if band_shift is not None:
        xarg = xarg + band_shift[:, 1:] - band_shift[:, :-1]
    Bp, dBp = kinetic_bernoulli(xarg)
    Bm, dBm = kinetic_bernoulli(-xarg)
    inv_h = 1 / h
    # layer databases (d3rp.layer_databases): each layer's diffusion
    # coefficients, the species it does not have and the reactions it lists
    profile_now = model.get('band_profile', None)
    database = profile_now if profile_now is not None and 'species_absent' in profile_now else None
    if database is not None:
        D_face = face_diffusion(database.D_depth_node)
        Dh = D_face * inv_h[None, :]
    else:
        Dh = model.D_depth[:, None] * inv_h[None, :]
    med = model.med
    has_mediated = med.n > 0
    if has_mediated:
        activity = med.A @ c
        activity_face = 0.5 * (activity[:, :-1] + activity[:, 1:])
        D_mediated = D_face[med.sp] if database is not None else model.D_depth[med.sp][:, None]
        Dh[med.sp, :] = (D_mediated * inv_h[None, :]) * activity_face
    # velocity saturation of the carriers (d3rp.velocity_saturation): the face
    # diffusivity times mu(E)/mu0 with E the field at the face
    saturation = velocity_saturation_inputs(conditions, model)
    if saturation is not None:
        mobility_factor, dln_mobility_factor = face_mobility_factor(saturation, dphi, h, kT)
        Dh[saturation.species, :] = Dh[saturation.species, :] * mobility_factor
    # thermionic emission of the band carriers across an abrupt heterojunction
    # (conditions.heterojunction_thermionic_flag, d3rp.layer_bands): on the
    # face across a layer interface the flux is v_R*[c_L*exp(-x) - c_R] when
    # the right side is higher for the carrier and v_R*[c_L - c_R*exp(x)]
    # otherwise (x: the driving force dW, v_R the Richardson velocity), which
    # is zero at equal quasi-Fermi levels; written as Bp, Bm so that the
    # Jacobian terms below are those of the Scharfetter-Gummel flux
    # (or only across the boundaries of conditions.heterojunction_thermionic_boundaries,
    # set by d3rp.interface_files for interfaces with thermionic transport)
    thermionic_boundaries = conditions.get('heterojunction_thermionic_boundaries', None)
    if band_shift is not None and (str(conditions.get('heterojunction_thermionic_flag', 'Off')) == 'On'
                                   or thermionic_boundaries is not None):
        faces = model.band_profile.interface_faces
        if str(conditions.get('heterojunction_thermionic_flag', 'Off')) != 'On':
            chosen = np.isin(model.band_profile.interface_face_boundaries, np.atleast_1d(thermionic_boundaries))
            faces = faces[chosen]
        if faces.size:
            carriers = model.icar[model.car_is_band]
            lnN_nodes = node_lnN(model, carriers)
            for m, i in enumerate(carriers):
                x_face = xarg[i, faces]
                right_higher = x_face + (lnN_nodes[m, faces + 1] - lnN_nodes[m, faces]) >= 0
                exp_x = np.exp(np.minimum(x_face, 690.0))
                exp_minus_x = np.exp(np.minimum(-x_face, 690.0))
                velocity = model.vth[i] / np.sqrt(6 * np.pi)     # sqrt(kT/(2 pi m)) from sqrt(3 kT/m)
                Dh[i, faces] = velocity
                Bp[i, faces] = np.where(right_higher, exp_minus_x, 1.0)
                dBp[i, faces] = np.where(right_higher, -exp_minus_x, 0.0)
                Bm[i, faces] = np.where(right_higher, 1.0, exp_x)
                dBm[i, faces] = np.where(right_higher, 0.0, -exp_x)
            if saturation is not None:
                on_carrier = np.isin(saturation.species, carriers)
                dln_mobility_factor = np.array(dln_mobility_factor, dtype=float)
                dln_mobility_factor[np.ix_(on_carrier, faces)] = 0.0
    # insulator layers (conditions.layers insulator_flag, d3rp.layers): no
    # species crosses a face that touches an insulator node
    insulator = model.get('insulator', None)
    if insulator is not None:
        Dh = Dh.copy()
        Dh[:, insulator.faces] = 0.0
    if database is not None:
        # no species crosses a face that touches a node where it is absent
        absent_face = database.species_absent[:, :-1] | database.species_absent[:, 1:]
        Dh = np.where(absent_face, 0.0, Dh)
    # species blocked at a boundary between layers (conditions.interfaces
    # blocked_species, d3rp.interface_reactions): they cross the face from
    # the boundary node to the next node only by the interface's reactions
    faces_between = interface.get('faces', None) if interface is not None else None
    if faces_between is not None and faces_between.get('blocked_species', np.zeros(0)).size:
        Dh = np.array(Dh, dtype=float, copy=True)
        Dh[faces_between.blocked_species, faces_between.blocked_faces] = 0.0
    cL = c[:, :-1]
    cR = c[:, 1:]
    Flux = Dh * (Bp * cL - Bm * cR)
    G = Dh * (dBp * cL + dBm * cR)

    # reactions (mass action, shared with the 0D kinetic codes)
    rx = model.rx
    Ef, Eb, rate, Rp, gross, sR = kinetic_reaction_rates(rx, c, lnc, delta[icar])
    if band_shift is not None:
        # the backward (emission, generation) rates follow the local bands,
        # ln E_b + sum_i S_ir*s_i, so that detailed balance holds at every node
        Eb = Eb * np.exp(rx.S.T @ band_shift)
        if database is not None:
            # each reaction only where its layer's database lists it
            Ef = Ef * database.rxn_active
            Eb = Eb * database.rxn_active
        rate = Ef - Eb
        Rp = rx.S @ rate
        gross = rx.Sabs @ (Ef + Eb)
    # band-to-band tunneling (ts.band_to_band_tunneling, d3rp.band_to_band_tunneling):
    # net recombination U of the band electron and hole at each node, with ni^2
    # from the rates of their band_to_band reaction
    btbt = ts.get('band_to_band_tunneling', None)
    if btbt is not None:
        # ni^2 = E_b/k_f, k_f with its degeneracy correction
        ln_kf = rx.lkf[btbt.reaction] - rx.Cb[btbt.reaction] @ delta[icar]
        btbt_ni2 = Eb[btbt.reaction] * np.exp(-np.asarray(ln_kf).ravel())
        (btbt_U, btbt_dn, btbt_dp, btbt_left, btbt_right, btbt_dleft,
         btbt_dright) = band_to_band_tunneling_rate(btbt, phi, mesh.x, c, btbt_ni2, kT)
    # field dependence of chosen capture reactions: Hurkx (both directions
    # times 1 + Gamma(F) at the node) and Poole-Frenkel (the emission also
    # times exp(dE_PF/kT))
    enhancement = ts.get('field_enhancement', None)
    if enhancement is not None:
        (forward_factor, dforward_dleft, dforward_dright, field_left, field_right, backward_factor,
         dbackward_dleft, dbackward_dright) = field_enhancement_factors(enhancement, phi, mesh.x, conditions,
                                                                        node_depths(enhancement, model, kT))
        enhanced = enhancement.reactions
        forward_plain = Ef[enhanced].copy()            # the rates without the factors
        backward_plain = Eb[enhanced].copy()
        Ef = Ef.copy()
        Eb = Eb.copy()
        Ef[enhanced] *= forward_factor
        Eb[enhanced] *= backward_factor
        rate = Ef - Eb
        Rp = rx.S @ rate
        gross = rx.Sabs @ (Ef + Eb)
    Rp = np.array(Rp, dtype=float)
    gross = np.array(gross, dtype=float)

    # precipitates at every node (kinetics.precips_rates_columns, the
    # node-by-node precips_rates of the MATLAB code evaluated for all nodes at
    # once): nucleation, growth and dissolution with the local monomers and
    # carriers; the sink strength of the Brailsford-Bullough factor is
    # evaluated at the current state (its derivative is left out)
    precips_rows = []
    precips_cols = []
    precips_values = []
    if 'precips_index' in model:
        ip = model.precips_index
        Ns0 = model.Ns_network
        k2_other = conditions.get('precips_k2_other', 0)
        z = c[ip]
        kbb = precips_sink_strength_columns(model.precips_cells, model.precips_data, z, k2_other)
        Fc_p, Fz_p, Gc_p, Gz_p, block_rows, block_cols, block_values = precips_rates_columns(
            model.precips_cells, model.precips_data, model, lnc[:Ns0], delta[icar], ddelta[icar], z, kbb, need_jacobian)
        Rp[:Ns0] += Fc_p
        Rp[ip] += Fz_p
        gross[:Ns0] += Gc_p
        gross[ip] += Gz_p
        if need_jacobian and block_rows.size:
            # d(Rp)/d(ln c) for network species, d(Rp)/d(c) for precipitate cells
            factor = dlnc_dw[block_cols, :]
            is_cell = block_cols >= Ns0
            factor[is_cell] = dc_dw[block_cols[is_cell], :]
            node_offsets = nv * np.arange(J)
            precips_rows.append((1 + block_rows)[:, None] + node_offsets[None, :])
            precips_cols.append((1 + block_cols)[:, None] + node_offsets[None, :])
            precips_values.append(-block_values * volume[None, :] * factor)

    # species residuals
    zero_column = np.zeros((Ns, 1))
    flux_out = np.hstack([Flux, zero_column])
    flux_in = np.hstack([zero_column, Flux])
    Fs = (a0 * c + ts.H) * volume / dt + flux_out - flux_in - Rp * volume
    if btbt is not None:
        Fs[btbt.electron] += btbt_U * volume
        Fs[btbt.hole] += btbt_U * volume
    # optical generation of electron-hole pairs (d3rp.light), per control volume
    generation = ts.get('generation', None)
    if generation is not None:
        Fs[list(ts.generation_species)] -= generation[None, :]
    # defects made during the stage (d3rp.defect_generation), per control volume
    defect_source = ts.get('defect_source', None)
    if defect_source is not None:
        Fs -= defect_source
    # tunneling through Schottky barriers (pykroger.d3rp.barrier): the carriers
    # that tunnel are generated at their exit points (ts.tunneling: one entry
    # per barrier with its metal Fermi level and the step's energy floor)
    vR_now = y[-1] if floating else 0.0
    tunneling_terms = []
    for tunneling in ts.get('tunneling', []):
        barrier = tunneling.barrier
        carrier_species = barrier.species
        order = frame_nodes(barrier, J)
        band, quasi_fermi = frame_energies(barrier, model, phi, tunneling.metal_EF_eV, kT, vR_now, lnc, delta)
        # far below the energy floor the backflow is nil; the quasi-Fermi level is
        # held there so that nodes nearly empty of carriers (ln c -> -inf) give no
        # huge derivatives through the exit-point interpolation
        quasi_fermi_lowest = tunneling.floor_eV - TUNNELING_EFN_MARGIN_KT * kT
        quasi_fermi_free = (quasi_fermi > quasi_fermi_lowest) & (c[carrier_species][order] > TUNNELING_C_FLOOR)
        quasi_fermi = np.where(quasi_fermi_free, quasi_fermi, quasi_fermi_lowest)
        source = tunneling_source(frame_positions_nm(barrier, mesh.x), band, quasi_fermi, conditions.T_anneal,
                                  conditions, tunneling.floor_eV, need_jacobian, constants=barrier.constants)
        nodes = order[:source.num_nodes]
        Fs[carrier_species, nodes] -= source.generation
        tunneling_terms.append(Struct(barrier=barrier, source=source, nodes=nodes,
                                      free=quasi_fermi_free[:source.num_nodes]))
    # trap-assisted tunneling: traps near a contact exchange carriers with the metal
    trap_terms = []
    for trap_tunneling in ts.get('trap_tunneling', []):
        trap_setup = trap_tunneling.setup
        barrier = trap_setup.barrier
        nodes = frame_nodes(barrier, J)[:trap_setup.num_nodes]
        band, _ = frame_energies(barrier, model, phi, trap_tunneling.metal_EF_eV, kT, vR_now)
        trap = trap_tunneling_terms(trap_setup, frame_positions_nm(barrier, mesh.x), band,
                                    c[trap_setup.trap][:, nodes], c[trap_setup.filled][:, nodes],
                                    volume[nodes], conditions.T_anneal, conditions, need_jacobian,
                                    trap_node_shifts(trap_setup, model, band_shift, nodes))
        trap_per_area = trap.rate * volume[None, nodes]
        np.add.at(Fs, (trap_setup.trap[:, None], nodes[None, :]), trap_per_area)
        np.add.at(Fs, (trap_setup.filled[:, None], nodes[None, :]), -trap_per_area)
        trap_terms.append(Struct(setup=trap_setup, barrier=barrier, trap=trap, nodes=nodes, per_area=trap_per_area))
    # interface states: capture and emission at their nodes (sheet rates)
    if interface is not None:
        states = interface_terms(interface, y, nv, J, phi, c, dc_dw, delta, ddelta, dlnc_dw, model, conditions, ts,
                                 need_jacobian)
        Fs += states.carrier_loss
    # dipole sheet species at the right face (d3rp.interface_reactions): psi
    # there steps below the contact value by their step, and the surface
    # densities of the right face follow it (non-degenerate: c_s = c_R e^{q step})
    dipolar_right = (interface is not None and interface.get('faces', None) is not None
                     and bool(interface.faces.get('has_dipole_right', False)))
    if dipolar_right:
        surface_c_right = bcR.c * np.exp(np.asarray(q, dtype=float) * states.dipole_step_right)
        dc_surface_right_dstep = np.asarray(q, dtype=float) * surface_c_right
    elif not mesh.symmetric:
        surface_c_right = bcR.c
    aux = Struct()
    # balance residual at the surface nodes before the boundary conditions =
    # particle flux entering the crystal through that surface
    aux.Fin_L = Fs[:, 0].copy()
    aux.Fin_R = Fs[:, J - 1].copy()
    # Robin contacts: flux v*(c - c_s) into the contact; at a thermionic
    # contact (d3rp.thermionic_contact) v is raised by the image-force
    # lowering at the field of the first cell
    robin_left = bcL.type == 2
    velocity_left, dln_velocity_left_inner, dln_velocity_left_surface, image_left = _robin_velocity(
        bcL, phi[0], phi[1], h[0], kT)
    # (behind an interfacial layer the surface densities follow phi_0)
    robin_surface_left = surface_c_left if (interfacial or dipolar) else bcL.c
    robin_flux_left = velocity_left * (c[:, 0] - robin_surface_left)
    Fs[robin_left, 0] += robin_flux_left[robin_left]
    dirichlet_left = bcL.type == 1
    has_right = not mesh.symmetric
    if has_right:
        robin_right = bcR.type == 2
        velocity_right, dln_velocity_right_inner, dln_velocity_right_surface, image_right = _robin_velocity(
            bcR, phi[J - 1], phi[J - 2], h[J - 2], kT)
        robin_flux_right = velocity_right * (c[:, J - 1] - surface_c_right)
        Fs[robin_right, J - 1] += robin_flux_right[robin_right]
        dirichlet_right = bcR.type == 1
    else:
        robin_right = np.zeros(Ns, dtype=bool)
        dirichlet_right = np.zeros(Ns, dtype=bool)

    # Poisson residual (with the fixed doping of a layered wafer, d3rp_mesh)
    rho = q @ c
    if 'fixed_charge' in mesh:
        rho = rho + mesh.fixed_charge
    Fp = np.zeros(J)
    Fp[:-1] -= eps_kT * dphi / h
    Fp[1:] += eps_kT * dphi / h
    Fp -= e * volume * rho
    if interface is not None:
        Fp -= e * states.charge
        if interfacial:
            # Gauss's law across the interfacial layer (metal at phi_metal)
            Fp[0] += interface.layer.K * (phi[0] - interface.phi_metal - states.dipole_step)

    # row scaling (does not change the Newton step; improves conditioning)
    turnover_out = np.hstack([Dh * Bp, zero_column]) * dc_dw + np.hstack([zero_column, Dh * Bm]) * dc_dw
    turnover_in = np.hstack([zero_column, Dh * Bp * cL]) + np.hstack([Dh * Bm * cR, zero_column])
    scale_species = volume * (a0 * dc_dw / dt + gross) + turnover_out + turnover_in + TINY
    if interface is not None:
        scale_species += states.species_gross
    if generation is not None:
        scale_species[list(ts.generation_species)] += generation[None, :]
    if btbt is not None:
        scale_species[btbt.electron] += np.abs(btbt_U) * volume
        scale_species[btbt.hole] += np.abs(btbt_U) * volume
    if defect_source is not None:
        scale_species += defect_source
    for term in tunneling_terms:
        scale_species[term.barrier.species, term.nodes] += np.abs(term.source.generation)
    for term in trap_terms:
        np.add.at(scale_species, (term.setup.trap[:, None], term.nodes[None, :]), np.abs(term.per_area))
        np.add.at(scale_species, (term.setup.filled[:, None], term.nodes[None, :]), np.abs(term.per_area))
    # a thermionic contact row is dominated by its (lowered) emission term
    scale_species[robin_left & image_left, 0] += (velocity_left * dc_dw[:, 0])[robin_left & image_left]
    if has_right:
        scale_species[robin_right & image_right, J - 1] += (velocity_right * dc_dw[:, J - 1])[robin_right & image_right]
    scale_species = 1 / scale_species
    if band_shift is None:
        scale_poisson = 1 / (eps_kT * (np.append(inv_h, 0) + np.insert(inv_h, 0, 0)))
    else:
        scale_poisson = 1 / (np.append(eps_kT * inv_h, 0) + np.insert(eps_kT * inv_h, 0, 0))
    if interfacial:
        scale_poisson[0] = 1 / (eps_kT_first * inv_h[0] + interface.layer.K)

    # insulator nodes hold no species: c = 0 (w = ln c0), rows kept as
    # Dirichlet rows (a contact node keeps its contact values below)
    if insulator is not None:
        Fs[:, insulator.nodes] = w[:, insulator.nodes] - np.log(c0)
        scale_species[:, insulator.nodes] = 1
    # Dirichlet rows
    Fs[dirichlet_left, 0] = w[dirichlet_left, 0] - np.log(surface_c_left[dirichlet_left] + c0)
    scale_species[dirichlet_left, 0] = 1
    if not (EF_free or interfacial):
        Fp[0] = phi[0] - bcL.phi - (states.dipole_step if dipolar else 0.0)
        scale_poisson[0] = 1
    vR = y[-1] if floating else 0.0
    if has_right:
        Fs[dirichlet_right, J - 1] = w[dirichlet_right, J - 1] - np.log(surface_c_right[dirichlet_right] + c0)
        scale_species[dirichlet_right, J - 1] = 1
        Fp[J - 1] = phi[J - 1] - bcR.phi + vR + (states.dipole_step_right if dipolar_right else 0.0)
        scale_poisson[J - 1] = 1
    if database is not None:
        # a species is held at c = 0 where its layer's database does not have it
        Fs[database.species_absent] = w[database.species_absent] - np.log(c0)
        scale_species[database.species_absent] = 1
    no_scale = bool(ts.get('noscale', False))
    scale_states = states.scale if interface is not None else np.zeros(0)
    if no_scale:
        scale_poisson = np.ones(scale_poisson.shape)
        scale_species = np.ones(scale_species.shape)
        scale_states = np.ones(scale_states.shape)
    F = np.vstack([Fp * scale_poisson, Fs * scale_species]).ravel(order='F')
    if interface is not None:
        F = np.concatenate([F, states.F * scale_states])

    # floating-wafer zero-current condition, or with an applied bias
    # (ts.bias, d3rp.time_dependent) the external circuit: the device voltage vR*kBT
    # equals the source voltage minus the drop on the series resistance,
    # vR - V/kBT + (R_s/kBT)*J_total = 0
    scale_current = 1.0
    biased = floating and ('bias' in ts)
    if floating:
        displacement = -eps_kT_first * (phi[1] - phi[0]) / h[0]
        K = e * np.sum(q * Flux[:, 0]) + (a0 * displacement + ts.HD) / dt
        scale_current = 1 / (e * np.sum(np.abs(q) * (Dh[:, 0] * (Bp[:, 0] * cL[:, 0] + Bm[:, 0] * cR[:, 0])))
                             + a0 * eps_kT_first / (h[0] * dt) + TINY)
        for term in tunneling_terms + trap_terms:
            # tunneled carriers crossing the first face (the frame face of the
            # first device face: 0 at the left contact, J - 2 at the right)
            face_flux = term.source.face_flux if term.get('source', None) is not None else term.trap.face_flux
            first_face = 0 if term.barrier.side == 'left' else J - 2
            if first_face < face_flux.size:
                first_current = term.barrier.charge * term.barrier.direction * e * face_flux[first_face]
                K += first_current
                scale_current = 1 / (1 / scale_current + abs(first_current))
        if biased:
            resistance_kT = ts.bias.R_over_kT
            K = vR - ts.bias.V_over_kT + resistance_kT * K
            scale_current = 1 / (1 + resistance_kT / scale_current)
        if no_scale:
            scale_current = 1.0
        F = np.append(F, K * scale_current)

    aux.c = c
    aux.Flux = Flux
    if interface is not None and np.any(states.crossing != 0):
        # what the reactions of an interface between layers move across its
        # boundary counts as flux across the boundary face
        aux.Flux = Flux + states.crossing
    aux.rate = rate
    aux.Rp = Rp
    aux.rho = rho
    aux.delta = delta
    aux.D1 = -eps_kT_first * (phi[1] - phi[0]) / h[0]
    aux.D_faces = -eps_kT * dphi / h   # displacement field eps*E at every face (C/cm^2)
    if interface is not None:
        aux.interface_n = states.n         # sheet densities of the interface states (cm^-2)
    # one-way (drift + diffusion) charge fluxes at every face: the scale of
    # the round-off of the net currents
    aux.gross_current = e * (np.abs(q) @ (Dh * (Bp * cL + Bm * cR)))
    # tunneled carriers, per barrier: charge current along +x at every face
    # (A/cm2), carrier particle flux along +x at every face, and the barrier's
    # net current as a charge current along +x
    if tunneling_terms:
        aux.tunneling = []
        for term in tunneling_terms:
            barrier = term.barrier
            face_current = device_face_current(barrier, term.source.face_flux, J - 1, e)
            aux.tunneling.append(Struct(
                barrier=barrier, generation=term.source.generation, nodes=term.nodes, face_current=face_current,
                face_flux=device_face_flux(barrier, term.source.face_flux, J - 1),
                J_A_cm2=barrier.charge * barrier.direction * term.source.J_net_A_cm2,
                J_forward_A_cm2=barrier.charge * barrier.direction * term.source.J_forward_A_cm2,
                from_metal_A_cm2=term.source.J_net_A_cm2, forward_from_metal_A_cm2=term.source.J_forward_A_cm2,
                floor_eV=term.source.floor_eV))
            aux.gross_current = aux.gross_current + np.abs(face_current)
    if trap_terms:
        aux.trap_tunneling = []
        for term in trap_terms:
            barrier = term.barrier
            face_current = device_face_current(barrier, term.trap.face_flux, J - 1, e)
            aux.trap_tunneling.append(Struct(
                barrier=barrier, rate=term.trap.rate, nodes=term.nodes, face_current=face_current,
                face_flux=device_face_flux(barrier, term.trap.face_flux, J - 1),
                J_A_cm2=barrier.direction * term.trap.J_A_cm2, level_eV=term.trap.level_eV,
                transmission=term.trap.transmission))
            aux.gross_current = aux.gross_current + np.abs(face_current)
    if not need_jacobian:
        return F, None, aux

    # Jacobian triplets (derivatives w.r.t. w = ln(c + c0): d/dw = dc_dw*d/dc)
    offsets = nv * np.arange(J)
    species_rows = np.arange(1, nv)[:, None] + offsets[None, :]
    rows = []
    cols = []
    values = []
    # time-derivative diagonal of the species rows
    rows.append(species_rows.ravel())
    cols.append(species_rows.ravel())
    values.append((a0 * dc_dw * volume / dt).ravel())
    # reactions: derivatives w.r.t. ln c times dlnc/dw
    tri = rx.tri
    vRR, vMt0 = kinetic_reaction_jacobian(rx, Ef, Eb, rate, sR, ddelta[icar])
    rows.append(((1 + tri.i)[:, None] + offsets[None, :]).ravel())
    cols.append(((1 + tri.k)[:, None] + offsets[None, :]).ravel())
    values.append((-vRR * volume[None, :] * dlnc_dw[tri.k, :]).ravel())
    if enhancement is not None:
        # d Rp_i/d phi through the field factors:
        # S_ir * (Ef_r dforward/dphi - Eb_r dbackward/dphi), Ef, Eb without the factors
        S_enhanced = rx.S[:, enhanced].toarray() if sparse.issparse(rx.S) else np.asarray(rx.S)[:, enhanced]
        for neighbour, dforward, dbackward in ((field_left, dforward_dleft, dbackward_dleft),
                                               (field_right, dforward_dright, dbackward_dright)):
            drate = forward_plain * dforward - backward_plain * dbackward     # reactions x J
            dRp = S_enhanced @ drate                         # species x J
            rows.append(species_rows.ravel())
            cols.append(np.broadcast_to((nv * neighbour)[None, :], (Ns, J)).ravel())
            values.append((-dRp * volume[None, :]).ravel())
    if btbt is not None:
        # band-to-band tunneling: d U/d w of the electron and hole at the node,
        # d U/d phi at the two neighbours that set the field
        for carrier in (btbt.electron, btbt.hole):
            carrier_rows = 1 + carrier + offsets
            for col, value in ((1 + btbt.electron + offsets, btbt_dn * dc_dw[btbt.electron]),
                               (1 + btbt.hole + offsets, btbt_dp * dc_dw[btbt.hole]),
                               (nv * btbt_left, btbt_dleft), (nv * btbt_right, btbt_dright)):
                rows.append(carrier_rows)
                cols.append(col)
                values.append(value * volume)
    # transport: Flux[i, j] between nodes j and j+1
    ddelta_c = ddelta / np.maximum(c, TINY)
    dF_uL = (Dh * Bp - G * ddelta_c[:, :-1]) * dc_dw[:, :-1]
    dF_uR = (-Dh * Bm + G * ddelta_c[:, 1:]) * dc_dw[:, 1:]
    dF_pL = -G * q[:, None]
    dF_pR = G * q[:, None]
    if saturation is not None:
        # d Flux/d phi through the field dependence of the mobility
        dF_saturation = Flux[saturation.species, :] * dln_mobility_factor
        dF_pL[saturation.species, :] -= dF_saturation
        dF_pR[saturation.species, :] += dF_saturation
    offsets_left = nv * np.arange(J - 1)
    offsets_right = nv * np.arange(1, J)
    row_A = np.arange(1, nv)[:, None] + offsets_left[None, :]
    row_B = np.arange(1, nv)[:, None] + offsets_right[None, :]
    col_phi_left = np.broadcast_to(offsets_left[None, :], (Ns, J - 1))
    col_phi_right = np.broadcast_to(offsets_right[None, :], (Ns, J - 1))
    for row, sign in ((row_A, 1), (row_B, -1)):
        for col, value in ((row_A, dF_uL), (row_B, dF_uR), (col_phi_left, dF_pL), (col_phi_right, dF_pR)):
            rows.append(row.ravel())
            cols.append(np.asarray(col).ravel())
            values.append((sign * value).ravel())
    # site exclusion: Flux_i depends on c_k of every species k sharing a
    # limited site with i, through gamma_i at both nodes of the face
    if site_exclusion is not None and site_exclusion.pair_i.size:
        pair_i = site_exclusion.pair_i
        pair_k = site_exclusion.pair_k
        dgamma_dc = site_exclusion_coupling(site_exclusion, free_sites)
        exclusion_left = -G[pair_i] * dgamma_dc[:, :-1] * dc_dw[pair_k, :-1]
        exclusion_right = G[pair_i] * dgamma_dc[:, 1:] * dc_dw[pair_k, 1:]
        row_face_left = (1 + pair_i)[:, None] + offsets_left[None, :]
        row_face_right = (1 + pair_i)[:, None] + offsets_right[None, :]
        col_face_left = (1 + pair_k)[:, None] + offsets_left[None, :]
        col_face_right = (1 + pair_k)[:, None] + offsets_right[None, :]
        for row, sign in ((row_face_left, 1), (row_face_right, -1)):
            for col, value in ((col_face_left, exclusion_left), (col_face_right, exclusion_right)):
                rows.append(row.ravel())
                cols.append(col.ravel())
                values.append((sign * value).ravel())
    # Robin boundary terms (and the field dependence of the image-force
    # lowering of a thermionic contact through phi at the first two nodes)
    robin_index = np.flatnonzero(robin_left)
    rows.append(1 + robin_index)
    cols.append(1 + robin_index)
    values.append(velocity_left[robin_index] * dc_dw[robin_index, 0])
    if interfacial or dipolar:
        # the surface densities follow phi_0
        rows.append(1 + robin_index)
        cols.append(np.zeros(robin_index.size, dtype=np.int64))
        values.append(-velocity_left[robin_index] * dc_surface_dphi[robin_index])
    image_index = np.flatnonzero(robin_left & image_left)
    for col, dln_velocity in ((nv, dln_velocity_left_inner), (0, dln_velocity_left_surface)):
        rows.append(1 + image_index)
        cols.append(np.full(image_index.size, col))
        values.append(robin_flux_left[image_index] * dln_velocity[image_index])
    if has_right:
        robin_index = np.flatnonzero(robin_right)
        rows.append(1 + robin_index + nv * (J - 1))
        cols.append(1 + robin_index + nv * (J - 1))
        values.append(velocity_right[robin_index] * dc_dw[robin_index, J - 1])
        image_index = np.flatnonzero(robin_right & image_right)
        for col, dln_velocity in ((nv * (J - 2), dln_velocity_right_inner),
                                  (nv * (J - 1), dln_velocity_right_surface)):
            rows.append(1 + image_index + nv * (J - 1))
            cols.append(np.full(image_index.size, col))
            values.append(robin_flux_right[image_index] * dln_velocity[image_index])
        if dipolar_right:
            # the surface densities follow the dipole step
            for k_sheet, column in enumerate(states.dipole_columns):
                rows.append(1 + robin_index + nv * (J - 1))
                cols.append(np.full(robin_index.size, column))
                values.append(-velocity_right[robin_index] * dc_surface_right_dstep[robin_index]
                              * states.dipole_right_values[k_sheet])
    # Poisson rows
    poisson_diagonal = np.zeros(J)
    poisson_diagonal[:-1] += eps_kT / h
    poisson_diagonal[1:] += eps_kT / h
    rows.extend([offsets, offsets[:-1], offsets[1:]])
    cols.extend([offsets, offsets[1:], offsets[:-1]])
    if interfacial:
        poisson_diagonal[0] += interface.layer.K
    values.extend([poisson_diagonal, -eps_kT / h, -eps_kT / h])
    rows.append(np.broadcast_to(offsets[None, :], (Ns, J)).ravel())
    cols.append(species_rows.ravel())
    values.append((-e * (q[:, None] * dc_dw) * volume).ravel())
    rows.extend(precips_rows)
    cols.extend(precips_cols)
    values.extend(precips_values)

    # mediated diffusion: dependence of the face diffusivity on the mediator
    if has_mediated:
        spk = med.sp[med.pk]
        Phi = Bp[spk] * cL[spk] - Bm[spk] * cR[spk]
        Vm = (0.5 * model.D_depth[spk] * med.pw)[:, None] * Phi * inv_h[None, :]
        v_med_left = Vm * dc_dw[med.pm, :-1]
        v_med_right = Vm * dc_dw[med.pm, 1:]
        r_A = (1 + spk)[:, None] + offsets_left[None, :]
        r_B = (1 + spk)[:, None] + offsets_right[None, :]
        c_L = (1 + med.pm)[:, None] + offsets_left[None, :]
        c_R = (1 + med.pm)[:, None] + offsets_right[None, :]
        rows.extend([r_A.ravel(), r_A.ravel(), r_B.ravel(), r_B.ravel()])
        cols.extend([c_L.ravel(), c_R.ravel(), c_L.ravel(), c_R.ravel()])
        values.extend([v_med_left.ravel(), v_med_right.ravel(), -v_med_left.ravel(), -v_med_right.ravel()])
    # mediated diffusion-limited reactions: d(rate_r)/d(w_m) = rate_r*B_rm/s_r*dc_m/dw_m
    if rx.nmed > 0:
        mt = rx.mt
        rows.append(((1 + mt.i)[:, None] + offsets[None, :]).ravel())
        cols.append(((1 + mt.m)[:, None] + offsets[None, :]).ravel())
        values.append((-vMt0 * dc_dw[mt.m, :] * volume[None, :]).ravel())

    # tunneling: dense block of the carrier rows and the nodes within the depth
    # (frame energies b = s (E_band - E_F(metal) - kT phi), f = s (E_F,carrier -
    # E_F(metal)), E_F,carrier = car_E - kT phi + sgn kT (ln c - ln N + delta);
    # at the right contact E_F(metal) moves with kT vR)
    vR_rows, vR_values = [], []
    current_extra_cols, current_extra_values, current_vR = [], [], 0.0
    for term in tunneling_terms:
        barrier, source, nodes = term.barrier, term.source, term.nodes
        carrier_species = barrier.species
        count = nodes.size
        dquasi_fermi_dw = np.where(term.free, barrier.sign * model.car_sgn[barrier.carrier_index] * kT
                                   * (1 + ddelta[carrier_species, nodes]) * dlnc_dw[carrier_species, nodes], 0.0)
        generation_dphi = -barrier.sign * kT * (source.dgeneration_db + source.dgeneration_df)
        generation_dw = source.dgeneration_df * dquasi_fermi_dw[None, :]
        carrier_rows = np.broadcast_to((1 + carrier_species + nv * nodes)[:, None], (count, count))
        rows.append(carrier_rows.ravel())
        cols.append(np.broadcast_to((nv * nodes)[None, :], (count, count)).ravel())
        values.append(-generation_dphi.ravel())
        rows.append(carrier_rows.ravel())
        cols.append(np.broadcast_to((1 + carrier_species + nv * nodes)[None, :], (count, count)).ravel())
        values.append(-generation_dw.ravel())
        if barrier.side == 'right' and floating:
            vR_rows.append(1 + carrier_species + nv * nodes)
            vR_values.append(-generation_dphi.sum(axis=1))
        first_face = 0 if barrier.side == 'left' else J - 2
        if floating and first_face < source.face_flux.size:
            factor = barrier.charge * barrier.direction * e
            flux_dphi = -barrier.sign * kT * (source.dface_flux_db[first_face] + source.dface_flux_df[first_face])
            flux_dw = source.dface_flux_df[first_face] * dquasi_fermi_dw
            current_extra_cols.extend([nv * nodes, 1 + carrier_species + nv * nodes])
            current_extra_values.extend([factor * flux_dphi, factor * flux_dw])
            if barrier.side == 'right':
                current_vR += float(np.sum(factor * flux_dphi))

    # trap-assisted tunneling: trap rows at the nodes within the depth
    for term in trap_terms:
        trap_setup, trap, nodes, barrier = term.setup, term.trap, term.nodes, term.barrier
        trap_nodes = nodes.size
        R_count = trap_setup.reactions.size
        drate_dphi = -barrier.sign * kT * trap.drate_db                     # reactions x m x m
        for species, sign in ((trap_setup.trap, 1.0), (trap_setup.filled, -1.0)):
            species_row = (1 + species)[:, None, None] + nv * nodes[None, :, None]
            phi_col = np.broadcast_to((nv * nodes)[None, None, :], (R_count, trap_nodes, trap_nodes))
            rows.append(np.broadcast_to(species_row, (R_count, trap_nodes, trap_nodes)).ravel())
            cols.append(phi_col.ravel())
            values.append((sign * drate_dphi * volume[None, nodes, None]).ravel())
            for partner, drate_dc in ((trap_setup.trap, trap.drate_dtrap), (trap_setup.filled, trap.drate_dfilled)):
                rows.append(((1 + species)[:, None] + nv * nodes[None, :]).ravel())
                cols.append(((1 + partner)[:, None] + nv * nodes[None, :]).ravel())
                values.append((sign * drate_dc * dc_dw[partner[:, None], nodes[None, :]]
                               * volume[None, nodes]).ravel())
            if barrier.side == 'right' and floating:
                vR_rows.append(((1 + species)[:, None] + nv * nodes[None, :]).ravel())
                vR_values.append((sign * drate_dphi.sum(axis=2) * volume[None, nodes]).ravel())
        first_face = 0 if barrier.side == 'left' else J - 2
        if floating and first_face < trap.face_flux.size:
            # d(face flux at the first face)/d: the frame nodes beyond that face
            factor = barrier.charge * barrier.direction * e
            beyond = np.arange(first_face + 1, trap_nodes)
            beyond_nodes = nodes[beyond]
            weights = volume[None, beyond_nodes]
            flux_dphi = factor * (drate_dphi[:, beyond, :] * weights[:, :, None]).sum(axis=(0, 1))
            current_extra_cols.append(nv * nodes)
            current_extra_values.append(flux_dphi)
            current_extra_cols.append(((1 + trap_setup.trap)[:, None] + nv * beyond_nodes[None, :]).ravel())
            current_extra_values.append((factor * trap.drate_dtrap[:, beyond]
                                         * dc_dw[trap_setup.trap[:, None], beyond_nodes[None, :]] * weights).ravel())
            current_extra_cols.append(((1 + trap_setup.filled)[:, None] + nv * beyond_nodes[None, :]).ravel())
            current_extra_values.append((factor * trap.drate_dfilled[:, beyond]
                                         * dc_dw[trap_setup.filled[:, None], beyond_nodes[None, :]] * weights).ravel())
            if barrier.side == 'right':
                current_vR += float(np.sum(flux_dphi))
    if vR_rows:
        # right contact: E_F(metal) moves with kT vR, which shifts the frame
        # energies as phi does at every node
        rows.append(np.concatenate(vR_rows))
        cols.append(np.full(sum(r.size for r in vR_rows), N - 1))
        values.append(np.concatenate(vR_values))

    # floating row and column
    if floating:
        species = np.arange(Ns)
        current_cols = [1 + species, 1 + species + nv, np.array([0]), np.array([nv])]
        current_values = [e * q * dF_uL[:, 0], e * q * dF_uR[:, 0],
                          np.array([e * np.sum(q * dF_pL[:, 0]) + a0 * eps_kT_first / (h[0] * dt)]),
                          np.array([e * np.sum(q * dF_pR[:, 0]) - a0 * eps_kT_first / (h[0] * dt)])]
        if has_mediated:
            current_cols.extend([1 + med.pm, 1 + med.pm + nv])
            current_values.extend([e * q[spk] * v_med_left[:, 0], e * q[spk] * v_med_right[:, 0]])
        if site_exclusion is not None and site_exclusion.pair_i.size:
            current_cols.extend([1 + pair_k, 1 + pair_k + nv])
            current_values.extend([e * q[pair_i] * exclusion_left[:, 0], e * q[pair_i] * exclusion_right[:, 0]])
        current_cols.extend(current_extra_cols)
        current_values.extend(current_extra_values)
        if current_vR != 0.0:
            current_cols.append(np.array([N - 1]))
            current_values.append(np.array([current_vR]))
        current_cols = np.concatenate(current_cols)
        current_values = np.concatenate(current_values)
        if biased:
            current_cols = np.append(current_cols, N - 1)
            current_values = np.append(resistance_kT * current_values, 1.0)
        rows.append(np.full(current_cols.size, N - 1))
        cols.append(current_cols)
        values.append(current_values)

    if interface is not None:
        rows.append(states.rows)
        cols.append(states.cols)
        values.append(states.values)

    row_index = np.concatenate([np.asarray(r, dtype=np.int64).ravel() for r in rows])
    column_index = np.concatenate([np.asarray(r, dtype=np.int64).ravel() for r in cols])
    entry_values = np.concatenate([np.asarray(v, dtype=float).ravel() for v in values])
    # remove the Dirichlet rows, then add their identity entries
    is_dirichlet = np.zeros(N, dtype=bool)
    if insulator is not None:
        insulator_rows = (1 + np.arange(Ns))[:, None] + nv * np.flatnonzero(insulator.nodes)[None, :]
        is_dirichlet[insulator_rows.ravel()] = True
    is_dirichlet[0] = not (EF_free or interfacial)
    is_dirichlet[1 + np.flatnonzero(dirichlet_left)] = True
    if database is not None:
        absent_species, absent_nodes = np.nonzero(database.species_absent)
        is_dirichlet[1 + absent_species + nv * absent_nodes] = True
    if has_right:
        is_dirichlet[nv * (J - 1)] = True
        is_dirichlet[1 + np.flatnonzero(dirichlet_right) + nv * (J - 1)] = True
    keep = ~is_dirichlet[row_index]
    dirichlet_index = np.flatnonzero(is_dirichlet)
    row_index = np.concatenate([row_index[keep], dirichlet_index])
    column_index = np.concatenate([column_index[keep], dirichlet_index])
    entry_values = np.concatenate([entry_values[keep], np.ones(dirichlet_index.size)])
    if dipolar:
        # the contact potential steps with the dipole densities
        dipole_factor = interface.layer.K if interfacial else 1.0
        row_index = np.concatenate([row_index, np.zeros(states.dipole_columns.size, dtype=np.int64)])
        column_index = np.concatenate([column_index, states.dipole_columns])
        entry_values = np.concatenate([entry_values, -dipole_factor * states.dipole_values])
    if dipolar_right:
        # the right contact potential and the Dirichlet densities there step
        # with the dipole densities
        right_species = np.flatnonzero(dirichlet_right if database is None
                                       else dirichlet_right & ~database.species_absent[:, J - 1])
        dln_surface = dc_surface_right_dstep / (surface_c_right + c0)
        for k_sheet, column in enumerate(states.dipole_columns):
            row_index = np.concatenate([row_index, [nv * (J - 1)], 1 + right_species + nv * (J - 1)])
            column_index = np.concatenate([column_index, np.full(1 + right_species.size, column, dtype=np.int64)])
            entry_values = np.concatenate([entry_values, [states.dipole_right_values[k_sheet]],
                                           -dln_surface[right_species] * states.dipole_right_values[k_sheet]])
    if EF_free or interfacial or dipolar:
        # the Dirichlet values depend on the surface Fermi level (phi_0)
        surface_species = np.flatnonzero(dirichlet_left if database is None
                                         else dirichlet_left & ~database.species_absent[:, 0])
        row_index = np.concatenate([row_index, 1 + surface_species])
        column_index = np.concatenate([column_index, np.zeros(surface_species.size, dtype=np.int64)])
        entry_values = np.concatenate([entry_values, -dlnc_surface_dphi[surface_species]])
    if floating and has_right:
        row_index = np.append(row_index, nv * (J - 1))
        column_index = np.append(column_index, N - 1)
        entry_values = np.append(entry_values, 1.0)
    Jm = sparse.csr_matrix((entry_values, (row_index, column_index)), shape=(N, N))
    scale = np.vstack([scale_poisson, scale_species]).ravel(order='F')
    scale = np.concatenate([scale, scale_states])
    if floating:
        scale = np.append(scale, scale_current)
    Jm = sparse.diags(scale) @ Jm
    return F, Jm.tocsr(), aux
