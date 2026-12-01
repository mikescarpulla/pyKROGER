"""Residual and Jacobian of the coupled drift-diffusion-reaction-Poisson system.

MATLAB: D3RP/D3RP_assemble.m.

Unknowns (node-major ordering, nv = Ns + 1 per node; 0-based):
  y[nv*j]         = phi_j = psi_j/kBT
  y[nv*j + 1 + i] = w_ij  = ln(c_ij + c0), the shifted-log concentration:
                    ln(c) for c >> c0 (positivity, 40 decades of range),
                    linear for c << c0, which keeps the Jacobian well
                    conditioned for negligible species (c0 = conditions.solver.c_shift)
  y[-1]           = vR (full wafer, not mesh.symmetric): offset of the
                    electron electrochemical potential at x = L relative to
                    x = 0 (in kBT)

Species i at node j (finite volume of width V_j):
  V_j*(a0*c_ij + H_ij)/dt + Flux_i(j+1/2) - Flux_i(j-1/2) - V_j*R_ij = 0
Scharfetter-Gummel flux driven by the electrochemical potential gradient:
  Flux = (D/h)*[B(dW)*c_j - B(-dW)*c_j+1],  dW = q*(phi_j+1 - phi_j) + (delta_j+1 - delta_j)
with D = model.D_depth (along conditions.depth_direction).  Mediated
diffusion: D of a mediated species at face j+1/2 is D*(a_j + a_j+1)/2, a =
model.med.A @ c.  Poisson: -(eps/h)(psi_j+1 - psi_j) + (eps/h)(psi_j -
psi_j-1) - e*V_j*sum_i q_i c_ij = 0.  Floating wafer: total current through
the first face is zero, e*sum_i q_i*Flux_i(3/2) + d/dt[eps*E(3/2)] = 0.
"""

import numpy as np
import scipy.sparse as sparse

from ..carriers import carrier_degeneracy
from ..kinetics.network import kinetic_bernoulli, kinetic_reaction_jacobian, kinetic_reaction_rates
from ..kinetics.precipitates import precips_rates_columns, precips_sink_strength_columns
from ..struct import Struct

TINY = 1e-300


def node_matrix(y, nv, J):
    """The nv x J array of the node unknowns of y (column j = node j)."""
    return np.reshape(y[:nv * J], (nv, J), order='F')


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
    floating = not mesh.symmetric
    if floating:
        N += 1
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

    # degeneracy corrections of the electronic carriers (derivatives w.r.t. ln c)
    delta = np.zeros((Ns, J))
    ddelta = np.zeros((Ns, J))
    delta[icar], ddelta[icar] = carrier_degeneracy(lnc[icar] - model.lnN[icar][:, None], model.car_is_band,
                                                   model.car_degen, conditions)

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
    cL = c[:, :-1]
    cR = c[:, 1:]
    Flux = Dh * (Bp * cL - Bm * cR)
    G = Dh * (dBp * cL + dBm * cR)

    # reactions (mass action, shared with the 0D kinetic codes)
    rx = model.rx
    Ef, Eb, rate, Rp, gross, sR = kinetic_reaction_rates(rx, c, lnc, delta[icar])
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
    aux = Struct()
    # balance residual at the surface nodes before the boundary conditions =
    # particle flux entering the crystal through that surface
    aux.Fin_L = Fs[:, 0].copy()
    aux.Fin_R = Fs[:, J - 1].copy()
    robin_left = bcL.type == 2
    Fs[robin_left, 0] += bcL.v[robin_left] * (c[robin_left, 0] - bcL.c[robin_left])
    dirichlet_left = bcL.type == 1
    has_right = not mesh.symmetric
    if has_right:
        robin_right = bcR.type == 2
        Fs[robin_right, J - 1] += bcR.v[robin_right] * (c[robin_right, J - 1] - bcR.c[robin_right])
        dirichlet_right = bcR.type == 1
    else:
        robin_right = np.zeros(Ns, dtype=bool)
        dirichlet_right = np.zeros(Ns, dtype=bool)

    # Poisson residual
    rho = q @ c
    Fp = np.zeros(J)
    Fp[:-1] -= eps_kT * dphi / h
    Fp[1:] += eps_kT * dphi / h
    Fp -= e * volume * rho

    # row scaling (does not change the Newton step; improves conditioning)
    turnover_out = np.hstack([Dh * Bp, zero_column]) * dc_dw + np.hstack([zero_column, Dh * Bm]) * dc_dw
    turnover_in = np.hstack([zero_column, Dh * Bp * cL]) + np.hstack([Dh * Bm * cR, zero_column])
    scale_species = 1 / (volume * (a0 * dc_dw / dt + gross) + turnover_out + turnover_in + TINY)
    scale_poisson = 1 / (eps_kT * (np.append(inv_h, 0) + np.insert(inv_h, 0, 0)))

    # Dirichlet rows
    Fs[dirichlet_left, 0] = w[dirichlet_left, 0] - np.log(bcL.c[dirichlet_left] + c0)
    scale_species[dirichlet_left, 0] = 1
    Fp[0] = phi[0] - bcL.phi
    scale_poisson[0] = 1
    vR = y[-1] if floating else 0.0
    if has_right:
        Fs[dirichlet_right, J - 1] = w[dirichlet_right, J - 1] - np.log(bcR.c[dirichlet_right] + c0)
        scale_species[dirichlet_right, J - 1] = 1
        Fp[J - 1] = phi[J - 1] - bcR.phi + vR
        scale_poisson[J - 1] = 1
    no_scale = bool(ts.get('noscale', False))
    if no_scale:
        scale_poisson = np.ones(scale_poisson.shape)
        scale_species = np.ones(scale_species.shape)
    F = np.vstack([Fp * scale_poisson, Fs * scale_species]).ravel(order='F')

    # floating-wafer zero-current condition
    scale_current = 1.0
    if floating:
        displacement = -eps_kT * (phi[1] - phi[0]) / h[0]
        K = e * np.sum(q * Flux[:, 0]) + (a0 * displacement + ts.HD) / dt
        scale_current = 1 / (e * np.sum(np.abs(q) * (Dh[:, 0] * (Bp[:, 0] * cL[:, 0] + Bm[:, 0] * cR[:, 0])))
                             + a0 * eps_kT / (h[0] * dt) + TINY)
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
    # transport: Flux[i, j] between nodes j and j+1
    ddelta_c = ddelta / np.maximum(c, TINY)
    dF_uL = (Dh * Bp - G * ddelta_c[:, :-1]) * dc_dw[:, :-1]
    dF_uR = (-Dh * Bm + G * ddelta_c[:, 1:]) * dc_dw[:, 1:]
    dF_pL = -G * q[:, None]
    dF_pR = G * q[:, None]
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
    # Robin boundary terms
    robin_index = np.flatnonzero(robin_left)
    rows.append(1 + robin_index)
    cols.append(1 + robin_index)
    values.append(bcL.v[robin_index] * dc_dw[robin_index, 0])
    if has_right:
        robin_index = np.flatnonzero(robin_right)
        rows.append(1 + robin_index + nv * (J - 1))
        cols.append(1 + robin_index + nv * (J - 1))
        values.append(bcR.v[robin_index] * dc_dw[robin_index, J - 1])
    # Poisson rows
    poisson_diagonal = np.zeros(J)
    poisson_diagonal[:-1] += eps_kT / h
    poisson_diagonal[1:] += eps_kT / h
    rows.extend([offsets, offsets[:-1], offsets[1:]])
    cols.extend([offsets, offsets[1:], offsets[:-1]])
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
        current_cols = np.concatenate(current_cols)
        rows.append(np.full(current_cols.size, N - 1))
        cols.append(current_cols)
        values.append(np.concatenate(current_values))

    row_index = np.concatenate([np.asarray(r, dtype=np.int64).ravel() for r in rows])
    column_index = np.concatenate([np.asarray(r, dtype=np.int64).ravel() for r in cols])
    entry_values = np.concatenate([np.asarray(v, dtype=float).ravel() for v in values])
    # remove the Dirichlet rows, then add their identity entries
    is_dirichlet = np.zeros(N, dtype=bool)
    is_dirichlet[0] = True
    is_dirichlet[1 + np.flatnonzero(dirichlet_left)] = True
    if has_right:
        is_dirichlet[nv * (J - 1)] = True
        is_dirichlet[1 + np.flatnonzero(dirichlet_right) + nv * (J - 1)] = True
    keep = ~is_dirichlet[row_index]
    dirichlet_index = np.flatnonzero(is_dirichlet)
    row_index = np.concatenate([row_index[keep], dirichlet_index])
    column_index = np.concatenate([column_index[keep], dirichlet_index])
    entry_values = np.concatenate([entry_values[keep], np.ones(dirichlet_index.size)])
    if floating and has_right:
        row_index = np.append(row_index, nv * (J - 1))
        column_index = np.append(column_index, N - 1)
        entry_values = np.append(entry_values, 1.0)
    Jm = sparse.csr_matrix((entry_values, (row_index, column_index)), shape=(N, N))
    scale = np.vstack([scale_poisson, scale_species]).ravel(order='F')
    if floating:
        scale = np.append(scale, scale_current)
    Jm = sparse.diags(scale) @ Jm
    return F, Jm.tocsr(), aux
