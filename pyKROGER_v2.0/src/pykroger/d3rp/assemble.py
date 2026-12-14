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
for a carrier with a saturation velocity (d3rp.velocity_saturation).  Robin contacts: flux v*(c - c_s) into the contact, v raised by the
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
derivatives through the field at the node.
"""

import numpy as np
import scipy.sparse as sparse

from ..carriers import carrier_degeneracy
from ..kinetics.network import kinetic_bernoulli, kinetic_reaction_jacobian, kinetic_reaction_rates
from ..kinetics.precipitates import precips_rates_columns, precips_sink_strength_columns
from ..struct import Struct
from .geometry import surface_concentrations
from .interface_states import interface_terms, interfacial_surface_values
from .schottky_tunneling import tunneling_floor_eV, tunneling_source
from .site_exclusion import site_exclusion_coupling, site_exclusion_excess
from .thermionic_contact import image_force_factor
from .trap_tunneling import field_enhancement_factors, trap_tunneling_terms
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


def tunneling_floor(y, model, conditions, mesh, metal_EF_eV):
    """Energy floor of the tunneling source for one time step, from the
    accepted state y at its start (ts.tunneling.floor_eV)."""
    nv = model.Ns + 1
    Y = node_matrix(y, nv, mesh.J)
    phi = Y[0]
    c = np.maximum(np.exp(Y[1:]) - conditions.solver.c_shift, 0)
    lnc = np.log(np.maximum(c, TINY))
    icar = np.asarray(model.icar)
    delta_carriers = carrier_degeneracy(lnc[icar] - model.lnN[icar][:, None], model.car_is_band, model.car_degen,
                                        conditions)[0]
    ie = model.ie
    electron = int(np.flatnonzero(icar == ie)[0])
    kT = conditions.kB * conditions.T_anneal
    barrier = model.bands.Ec - metal_EF_eV - kT * phi
    EFn = (model.car_E[electron] - kT * phi
           + model.car_sgn[electron] * kT * (lnc[ie] - model.lnN[ie] + delta_carriers[electron]) - metal_EF_eV)
    return tunneling_floor_eV((mesh.x - mesh.x[0]) * 1e7, barrier, EFn, conditions.T_anneal, conditions)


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
    eps_kT = conditions.eps_r * conditions.eps0 * kT
    q = model.q
    if EF_free:
        EFs_now = bcL.E_ref + kT * phi[0]
        surface_c_left = surface_concentrations(model, conditions, bcL, EFs_now)
        # d ln(c_s + c0)/d phi_0 by a finite difference (carriers: Fermi-Dirac)
        dphi_fd = 1e-6
        surface_c_shifted = surface_concentrations(model, conditions, bcL, EFs_now + kT * dphi_fd)
        dlnc_surface_dphi = (np.log(surface_c_shifted + c0) - np.log(surface_c_left + c0)) / dphi_fd
    elif interfacial:
        # interfacial layer at the left contact: phi_0 is solved and the
        # surface densities follow it
        surface_c_left, dc_surface_dphi = interfacial_surface_values(interface, bcL.c, q, phi[0])
        dlnc_surface_dphi = dc_surface_dphi / (surface_c_left + c0)
    else:
        surface_c_left = bcL.c

    # degeneracy corrections of the electronic carriers (derivatives w.r.t. ln c)
    delta = np.zeros((Ns, J))
    ddelta = np.zeros((Ns, J))
    delta[icar], ddelta[icar] = carrier_degeneracy(lnc[icar] - model.lnN[icar][:, None], model.car_is_band,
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
    Bp, dBp = kinetic_bernoulli(xarg)
    Bm, dBm = kinetic_bernoulli(-xarg)
    inv_h = 1 / h
    Dh = model.D_depth[:, None] * inv_h[None, :]
    med = model.med
    has_mediated = med.n > 0
    if has_mediated:
        activity = med.A @ c
        activity_face = 0.5 * (activity[:, :-1] + activity[:, 1:])
        Dh[med.sp, :] = (model.D_depth[med.sp][:, None] * inv_h[None, :]) * activity_face
    # velocity saturation of the carriers (d3rp.velocity_saturation): the face
    # diffusivity times mu(E)/mu0 with E the field at the face
    saturation = velocity_saturation_inputs(conditions, model)
    if saturation is not None:
        mobility_factor, dln_mobility_factor = face_mobility_factor(saturation, dphi, h, kT)
        Dh[saturation.species, :] = Dh[saturation.species, :] * mobility_factor
    cL = c[:, :-1]
    cR = c[:, 1:]
    Flux = Dh * (Bp * cL - Bm * cR)
    G = Dh * (dBp * cL + dBm * cR)

    # reactions (mass action, shared with the 0D kinetic codes)
    rx = model.rx
    Ef, Eb, rate, Rp, gross, sR = kinetic_reaction_rates(rx, c, lnc, delta[icar])
    # field enhancement of chosen capture reactions (Hurkx): both directions
    # times 1 + Gamma(F) at the node
    enhancement = ts.get('field_enhancement', None)
    if enhancement is not None:
        enhancement_factor, denhancement_dleft, denhancement_dright, field_left, field_right = \
            field_enhancement_factors(enhancement, phi, mesh.x, conditions)
        enhanced = enhancement.reactions
        enhanced_rate = rate[enhanced].copy()          # the rates without the factor
        Ef = Ef.copy()
        Eb = Eb.copy()
        Ef[enhanced] *= enhancement_factor
        Eb[enhanced] *= enhancement_factor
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
    # optical generation of electron-hole pairs (d3rp.light), per control volume
    generation = ts.get('generation', None)
    if generation is not None:
        Fs[list(ts.generation_species)] -= generation[None, :]
    # tunneling through the left Schottky barrier: electrons generated at their
    # exit points (ts.tunneling: metal_EF_eV and the step's energy floor)
    tunneling = ts.get('tunneling', None)
    if tunneling is not None:
        ie = model.ie
        electron = int(np.flatnonzero(np.asarray(icar) == ie)[0])
        electron_sign = model.car_sgn[electron]
        x_nm = (mesh.x - mesh.x[0]) * 1e7
        barrier = model.bands.Ec - tunneling.metal_EF_eV - kT * phi
        EFn = (model.car_E[electron] - kT * phi + electron_sign * kT * (lnc[ie] - model.lnN[ie] + delta[ie])
               - tunneling.metal_EF_eV)
        # far below the energy floor the backflow is nil; E_Fn is held there so
        # that nodes nearly empty of electrons (ln c -> -inf) give no huge
        # derivatives through the exit-point interpolation
        EFn_lowest = tunneling.floor_eV - TUNNELING_EFN_MARGIN_KT * kT
        EFn_free = (EFn > EFn_lowest) & (c[ie] > TUNNELING_C_FLOOR)
        EFn = np.where(EFn_free, EFn, EFn_lowest)
        source = tunneling_source(x_nm, barrier, EFn, conditions.T_anneal, conditions, tunneling.floor_eV,
                                  need_jacobian)
        tunneling_nodes = source.num_nodes
        Fs[ie, :tunneling_nodes] -= source.generation
    # trap-assisted tunneling: traps within the depth exchange electrons with the metal
    trap_tunneling = ts.get('trap_tunneling', None)
    if trap_tunneling is not None:
        trap_setup = trap_tunneling.setup
        trap_nodes = trap_setup.num_nodes
        electron_index = int(np.flatnonzero(np.asarray(icar) == model.ie)[0])
        trap_barrier = model.car_E[electron_index] - trap_tunneling.metal_EF_eV - kT * phi
        trap = trap_tunneling_terms(trap_setup, (mesh.x - mesh.x[0]) * 1e7, trap_barrier,
                                    c[trap_setup.trap, :trap_nodes], c[trap_setup.filled, :trap_nodes],
                                    volume[:trap_nodes], conditions.T_anneal, conditions, need_jacobian)
        trap_per_area = trap.rate * volume[None, :trap_nodes]
        np.add.at(Fs, (trap_setup.trap[:, None], np.arange(trap_nodes)[None, :]), trap_per_area)
        np.add.at(Fs, (trap_setup.filled[:, None], np.arange(trap_nodes)[None, :]), -trap_per_area)
    # interface states: capture and emission at their nodes (sheet rates)
    if interface is not None:
        states = interface_terms(interface, y, nv, J, phi, c, dc_dw, delta, ddelta, dlnc_dw, model, conditions, ts,
                                 need_jacobian)
        Fs += states.carrier_loss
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
    robin_surface_left = surface_c_left if interfacial else bcL.c
    robin_flux_left = velocity_left * (c[:, 0] - robin_surface_left)
    Fs[robin_left, 0] += robin_flux_left[robin_left]
    dirichlet_left = bcL.type == 1
    has_right = not mesh.symmetric
    if has_right:
        robin_right = bcR.type == 2
        velocity_right, dln_velocity_right_inner, dln_velocity_right_surface, image_right = _robin_velocity(
            bcR, phi[J - 1], phi[J - 2], h[J - 2], kT)
        robin_flux_right = velocity_right * (c[:, J - 1] - bcR.c)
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
            Fp[0] += interface.layer.K * (phi[0] - interface.phi_metal)

    # row scaling (does not change the Newton step; improves conditioning)
    turnover_out = np.hstack([Dh * Bp, zero_column]) * dc_dw + np.hstack([zero_column, Dh * Bm]) * dc_dw
    turnover_in = np.hstack([zero_column, Dh * Bp * cL]) + np.hstack([Dh * Bm * cR, zero_column])
    scale_species = volume * (a0 * dc_dw / dt + gross) + turnover_out + turnover_in + TINY
    if generation is not None:
        scale_species[list(ts.generation_species)] += generation[None, :]
    if tunneling is not None:
        scale_species[ie, :tunneling_nodes] += np.abs(source.generation)
    if trap_tunneling is not None:
        np.add.at(scale_species, (trap_setup.trap[:, None], np.arange(trap_nodes)[None, :]), np.abs(trap_per_area))
        np.add.at(scale_species, (trap_setup.filled[:, None], np.arange(trap_nodes)[None, :]), np.abs(trap_per_area))
    # a thermionic contact row is dominated by its (lowered) emission term
    scale_species[robin_left & image_left, 0] += (velocity_left * dc_dw[:, 0])[robin_left & image_left]
    if has_right:
        scale_species[robin_right & image_right, J - 1] += (velocity_right * dc_dw[:, J - 1])[robin_right & image_right]
    scale_species = 1 / scale_species
    scale_poisson = 1 / (eps_kT * (np.append(inv_h, 0) + np.insert(inv_h, 0, 0)))
    if interfacial:
        scale_poisson[0] = 1 / (eps_kT * inv_h[0] + interface.layer.K)

    # Dirichlet rows
    Fs[dirichlet_left, 0] = w[dirichlet_left, 0] - np.log(surface_c_left[dirichlet_left] + c0)
    scale_species[dirichlet_left, 0] = 1
    if not (EF_free or interfacial):
        Fp[0] = phi[0] - bcL.phi
        scale_poisson[0] = 1
    vR = y[-1] if floating else 0.0
    if has_right:
        Fs[dirichlet_right, J - 1] = w[dirichlet_right, J - 1] - np.log(bcR.c[dirichlet_right] + c0)
        scale_species[dirichlet_right, J - 1] = 1
        Fp[J - 1] = phi[J - 1] - bcR.phi + vR
        scale_poisson[J - 1] = 1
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
        displacement = -eps_kT * (phi[1] - phi[0]) / h[0]
        K = e * np.sum(q * Flux[:, 0]) + (a0 * displacement + ts.HD) / dt
        scale_current = 1 / (e * np.sum(np.abs(q) * (Dh[:, 0] * (Bp[:, 0] * cL[:, 0] + Bm[:, 0] * cR[:, 0])))
                             + a0 * eps_kT / (h[0] * dt) + TINY)
        if tunneling is not None:
            # tunneled electrons crossing the first face
            K -= e * source.face_flux[0]
            scale_current = 1 / (1 / scale_current + e * abs(source.face_flux[0]))
        if trap_tunneling is not None and trap.face_flux.size:
            # electrons from the metal into traps beyond the first face
            K -= e * trap.face_flux[0]
            scale_current = 1 / (1 / scale_current + e * abs(trap.face_flux[0]))
        if biased:
            resistance_kT = ts.bias.R_over_kT
            K = vR - ts.bias.V_over_kT + resistance_kT * K
            scale_current = 1 / (1 + resistance_kT / scale_current)
        if no_scale:
            scale_current = 1.0
        F = np.append(F, K * scale_current)

    aux.c = c
    aux.Flux = Flux
    aux.rate = rate
    aux.Rp = Rp
    aux.rho = rho
    aux.delta = delta
    aux.D1 = -eps_kT * (phi[1] - phi[0]) / h[0]
    aux.D_faces = -eps_kT * dphi / h   # displacement field eps*E at every face (C/cm^2)
    if interface is not None:
        aux.interface_n = states.n         # sheet densities of the interface states (cm^-2)
    # one-way (drift + diffusion) charge fluxes at every face: the scale of
    # the round-off of the net currents
    aux.gross_current = e * (np.abs(q) @ (Dh * (Bp * cL + Bm * cR)))
    if tunneling is not None:
        # charge current of the tunneled electrons at every face (A/cm2)
        face_current = np.zeros(J - 1)
        face_current[:tunneling_nodes - 1] = -e * source.face_flux
        aux.tunneling = Struct(generation=source.generation, face_current=face_current,
                               first_face_flux=source.face_flux[0], J_net_A_cm2=source.J_net_A_cm2,
                               J_forward_A_cm2=source.J_forward_A_cm2, floor_eV=source.floor_eV)
        aux.gross_current = aux.gross_current + np.abs(face_current)
    if trap_tunneling is not None:
        # charge current of the electrons from the metal into traps at every face (A/cm2)
        trap_face_current = np.zeros(J - 1)
        trap_face_current[:trap.face_flux.size] = -e * trap.face_flux
        aux.trap_tunneling = Struct(rate=trap.rate, face_current=trap_face_current,
                                    first_face_flux=float(trap.face_flux[0]) if trap.face_flux.size else 0.0,
                                    J_A_cm2=trap.J_A_cm2, level_eV=trap.level_eV, transmission=trap.transmission)
        aux.gross_current = aux.gross_current + np.abs(trap_face_current)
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
        # d Rp_i/d phi through 1 + Gamma(F): S_ir * rate_r(without factor) * dfactor/dphi
        S_enhanced = rx.S[:, enhanced].toarray() if sparse.issparse(rx.S) else np.asarray(rx.S)[:, enhanced]
        for neighbour, dfactor in ((field_left, denhancement_dleft), (field_right, denhancement_dright)):
            drate = enhanced_rate * dfactor                  # reactions x J
            dRp = S_enhanced @ drate                         # species x J
            rows.append(species_rows.ravel())
            cols.append(np.broadcast_to((nv * neighbour)[None, :], (Ns, J)).ravel())
            values.append((-dRp * volume[None, :]).ravel())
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
    if interfacial:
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

    # tunneling: dense block of the electron rows and the nodes within the depth
    # (b = Ec - E_F(metal) - kT phi, E_Fn = car_E - kT phi + sgn kT (ln c - ln N + delta))
    if tunneling is not None:
        nodes = np.arange(tunneling_nodes)
        dEFn_dw = np.where(EFn_free[:tunneling_nodes],
                           electron_sign * kT * (1 + ddelta[ie, :tunneling_nodes]) * dlnc_dw[ie, :tunneling_nodes], 0.0)
        generation_dphi = -kT * (source.dgeneration_db + source.dgeneration_df)
        generation_dw = source.dgeneration_df * dEFn_dw[None, :]
        electron_rows = np.broadcast_to((1 + ie + nv * nodes)[:, None], (tunneling_nodes, tunneling_nodes))
        rows.append(electron_rows.ravel())
        cols.append(np.broadcast_to((nv * nodes)[None, :], (tunneling_nodes, tunneling_nodes)).ravel())
        values.append(-generation_dphi.ravel())
        rows.append(electron_rows.ravel())
        cols.append(np.broadcast_to((1 + ie + nv * nodes)[None, :], (tunneling_nodes, tunneling_nodes)).ravel())
        values.append(-generation_dw.ravel())
        flux_dphi = -kT * (source.dface_flux_db[0] + source.dface_flux_df[0])
        flux_dw = source.dface_flux_df[0] * dEFn_dw

    # trap-assisted tunneling: trap rows at the nodes within the depth
    if trap_tunneling is not None:
        trap_node_index = np.arange(trap_nodes)
        R_count = trap_setup.reactions.size
        drate_dphi = -kT * trap.drate_db                                   # reactions x m x m
        for species, sign in ((trap_setup.trap, 1.0), (trap_setup.filled, -1.0)):
            species_row = (1 + species)[:, None, None] + nv * trap_node_index[None, :, None]
            phi_col = np.broadcast_to((nv * trap_node_index)[None, None, :], (R_count, trap_nodes, trap_nodes))
            rows.append(np.broadcast_to(species_row, (R_count, trap_nodes, trap_nodes)).ravel())
            cols.append(phi_col.ravel())
            values.append((sign * drate_dphi * volume[None, :trap_nodes, None]).ravel())
            for partner, drate_dc in ((trap_setup.trap, trap.drate_dtrap), (trap_setup.filled, trap.drate_dfilled)):
                rows.append(((1 + species)[:, None] + nv * trap_node_index[None, :]).ravel())
                cols.append(((1 + partner)[:, None] + nv * trap_node_index[None, :]).ravel())
                values.append((sign * drate_dc * dc_dw[partner[:, None], trap_node_index[None, :]]
                               * volume[None, :trap_nodes]).ravel())

    # floating row and column
    if floating:
        species = np.arange(Ns)
        current_cols = [1 + species, 1 + species + nv, np.array([0]), np.array([nv])]
        current_values = [e * q * dF_uL[:, 0], e * q * dF_uR[:, 0],
                          np.array([e * np.sum(q * dF_pL[:, 0]) + a0 * eps_kT / (h[0] * dt)]),
                          np.array([e * np.sum(q * dF_pR[:, 0]) - a0 * eps_kT / (h[0] * dt)])]
        if has_mediated:
            current_cols.extend([1 + med.pm, 1 + med.pm + nv])
            current_values.extend([e * q[spk] * v_med_left[:, 0], e * q[spk] * v_med_right[:, 0]])
        if site_exclusion is not None and site_exclusion.pair_i.size:
            current_cols.extend([1 + pair_k, 1 + pair_k + nv])
            current_values.extend([e * q[pair_i] * exclusion_left[:, 0], e * q[pair_i] * exclusion_right[:, 0]])
        if tunneling is not None:
            current_cols.extend([nv * nodes, 1 + ie + nv * nodes])
            current_values.extend([-e * flux_dphi,
                                   -e * flux_dw])
        if trap_tunneling is not None and trap_nodes > 1:
            # d(face_flux[0])/d: the nodes beyond the first face
            beyond = np.arange(1, trap_nodes)
            weights = volume[None, beyond]
            current_cols.append(nv * trap_node_index)
            current_values.append(-e * (drate_dphi[:, beyond, :] * weights[:, :, None]).sum(axis=(0, 1)))
            current_cols.append(((1 + trap_setup.trap)[:, None] + nv * beyond[None, :]).ravel())
            current_values.append((-e * trap.drate_dtrap[:, beyond] * dc_dw[trap_setup.trap[:, None], beyond[None, :]]
                                   * weights).ravel())
            current_cols.append(((1 + trap_setup.filled)[:, None] + nv * beyond[None, :]).ravel())
            current_values.append((-e * trap.drate_dfilled[:, beyond]
                                   * dc_dw[trap_setup.filled[:, None], beyond[None, :]] * weights).ravel())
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
    is_dirichlet[0] = not (EF_free or interfacial)
    is_dirichlet[1 + np.flatnonzero(dirichlet_left)] = True
    if has_right:
        is_dirichlet[nv * (J - 1)] = True
        is_dirichlet[1 + np.flatnonzero(dirichlet_right) + nv * (J - 1)] = True
    keep = ~is_dirichlet[row_index]
    dirichlet_index = np.flatnonzero(is_dirichlet)
    row_index = np.concatenate([row_index[keep], dirichlet_index])
    column_index = np.concatenate([column_index[keep], dirichlet_index])
    entry_values = np.concatenate([entry_values[keep], np.ones(dirichlet_index.size)])
    if EF_free or interfacial:
        # the Dirichlet values depend on the surface Fermi level (phi_0)
        surface_species = np.flatnonzero(dirichlet_left)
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
