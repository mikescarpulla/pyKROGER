"""Results of a KROGER.D3RP1D run: profiles, charges, element totals, growth.

MATLAB: D3RP/D3RP_postprocess.m, D3RP_report_diffusion.m.
"""

import numpy as np

from ..carriers import carrier_degeneracy
from ..kinetics.diffusion import crystal_direction_vector, diffusion_coefficients
from ..kinetics.precipitates import precips_size_grid
from ..struct import Struct
from .layer_bands import face_permittivity, node_bands, node_carrier_energies, node_lnN
from .layers import layer_nodes, layers
from .site_exclusion import site_exclusion_excess


def _native_defects(model, element):
    """Species with only this element (vacancies, interstitials): 0-based indices."""
    index = []
    for i in range(model.Ns):
        nonzero = np.flatnonzero(model.dm[i] != 0)
        is_single = nonzero.size == 1 and model.carrier[i] < 0 and model.code[i] >= 0
        if is_single and nonzero[0] == element:
            index.append(i)
    return np.array(index, dtype=int)


def _local_mu(eta, c, index, model, element, EFn):
    if index.size == 0:
        return np.full(c.shape[1], np.nan)
    estimate = (eta[index] + model.q[index][:, None] * EFn[None, :]) / model.dm[index, element][:, None]
    weight = c[index]
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.sum(estimate * weight, axis=0) / np.sum(weight, axis=0)


def postprocess(sol, model, conditions, defects):
    """Derived quantities at every output time k (profiles per output time in
    out.prof[k], since the mesh can change when the surfaces grow).

    prof[k]: x_um (material coordinate; the original front surface is 0),
    depth_um (below the current front surface), C (J x Ns), psi (V), EC, EV
    (eV, KROGER scale: EC = Ec(T) - psi), EFn, EFp (quasi-Fermi levels of the
    first band electron and hole), EF_carriers (J x K), Cfam (J x nfam), mu
    (J x num_elements, local element chemical potentials backed out from the
    single-element native defects; NaN without such defects), and with
    precipitates precips_number, precips_units, precips_mean_radius_nm (J x
    num_types).  Labels: names (columns of C), fam_names (columns of Cfam);
    with precipitates also precips_index and precips_size_grid.
    Time series: areal_fam (nfam x nt, cm^-2 of the simulated domain),
    Q_bulk, sigma_L, sigma_R, Q_total (C/cm^2), element_totals
    (num_elements x nt, cm^-2), vR, growth_L_nm, growth_R_nm,
    growth_to_surface (2 x nt), growth_balance_error.
    Currents (A/cm^2, along +x, from the BDF formula of the accepted
    steps): prof[k].J_species (faces x Ns, conduction current e*q_i*Flux_i of
    every species), J_displacement, J_total and x_face_um (NaN at t = 0 and
    after a mesh change), and with conditions.schottky_tunneling_feedback
    J_tunneling (the tunneled electrons' current at the faces, part of
    J_total), and with conditions.schottky_trap_tunneling_reactions
    J_trap_tunneling (the current of the electrons from the metal into the
    traps at the faces, part of J_total); out.currents: one row per accepted step with t,
    V_applied (NaN without bias), V_device (= vR, left contact relative to
    the right one), J_total (mean over the faces), continuity_error (largest
    deviation of the total current between faces / the larger of the largest
    one-way drift-diffusion charge flux or displacement current at a face and
    the displacement current that the Newton tolerance on the potential
    allows, eps*kBT/q*newton_tol_phi/(thickness*dt)),
    J_displacement_left/right, J_species_left/right (steps x Ns) and
    flux_left/right (particle fluxes, cm^-2 s^-1, steps x Ns; the only
    record of neutral species) at the first and last face,
    transferred_left/right (cm^-2, steps x Ns): the particles carried
    through those faces since t = 0, integrated with the BDF formula of the
    steps (they balance the content changes to round-off),
    gross_current_left/right (A/cm2): the one-way drift-diffusion charge
    current plus the size of the displacement and tunneled currents at the
    first and last face, the scale of the round-off of the currents there
    (with fine meshes at a heavily doped contact it can be many orders above
    the net current); prof[k].flux
    (faces x Ns): the particle fluxes at the faces.
    """
    kT = conditions.kB * conditions.T_anneal
    bands = model.bands
    Ns = model.Ns
    nv = Ns + 1
    nt = len(sol.t)
    nfam = len(model.fam_names)
    num_elements = int(defects.num_elements)
    natives = [_native_defects(model, element) for element in range(num_elements)]
    # permittivity of every face and bands of every node (d3rp.layer_bands)
    eps_s = face_permittivity(model, conditions, sol.mesh_final.J - 1) * conditions.eps0
    Ec_nodes, Ev_nodes = node_bands(model)
    carrier_levels = node_carrier_energies(model)
    lnN_nodes = node_lnN(model, np.arange(Ns))
    profile = model.get('band_profile', None)
    g_nodes = model.g[:, None] + (profile.shift_g if profile is not None else 0.0)
    e = conditions.q
    c0 = conditions.solver.c_shift
    # fixed doping of a layered wafer (conditions.layers)
    layer_info = layers(conditions)
    ie = model.ie
    ih = model.ih
    icar = model.icar
    has_right = not sol.mesh_final.symmetric
    has_precips = 'precips_index' in model
    site_exclusion = model.get('site_exclusion', None)
    out = Struct()
    out.t = np.asarray(sol.t)
    out.names = list(model.names)
    out.fam_names = list(model.fam_names)
    if has_precips:
        out.precips_index = model.precips_index
        out.precips_size_grid = precips_size_grid(model.precips_cells, [d.r1 for d in model.precips_data])
    out.areal_fam = np.zeros((nfam, nt))
    out.Q_bulk = np.zeros(nt)
    out.sigma_L = np.zeros(nt)
    out.sigma_R = np.zeros(nt)
    out.Q_total = np.zeros(nt)
    out.element_totals = np.zeros((num_elements, nt))
    out.vR = np.zeros(nt)
    out.prof = []
    # tunneling feedback: every profile gets J_tunneling
    has_tunneling_faces = any('J_tunneling' in faces for faces in sol.J_faces)
    has_trap_faces = any('J_trap_tunneling' in faces for faces in sol.J_faces)
    for k in range(nt):
        x = np.asarray(sol.Xc[k])
        J = x.size
        hh = np.diff(x)
        volume = np.zeros(J)
        volume[:-1] += hh / 2
        volume[1:] += hh / 2
        Y = np.reshape(sol.Yc[k][:nv * J], (nv, J), order='F')
        phi = Y[0]
        c = np.maximum(np.exp(Y[1:]) - c0, 0)
        u = np.log(np.maximum(c, 1e-300))
        psi = phi * kT
        # quasi-Fermi level of every electronic carrier (local level E_k - psi)
        xc = u[icar] - lnN_nodes[icar]
        delta_carriers = carrier_degeneracy(xc, model.car_is_band, model.car_degen, conditions)[0]
        EF_carriers = (carrier_levels - psi[None, :]) + model.car_sgn[:, None] * (kT * (xc + delta_carriers))
        EFn = EF_carriers[ie]
        EFp = EF_carriers[ih]
        Cfam = np.zeros((J, nfam))
        for f, members in enumerate(model.fam_members):
            Cfam[:, f] = c[members].sum(axis=0)
            out.areal_fam[f, k] = np.sum(Cfam[:, f] * volume)
        eta = g_nodes + kT * (u - lnN_nodes) + model.q[:, None] * psi[None, :]
        if site_exclusion is not None:
            eta[site_exclusion.species] += kT * site_exclusion_excess(site_exclusion, c)[0][site_exclusion.species]
        eta[ie] = EFn
        P = Struct()
        P.x_um = x * 1e4
        P.depth_um = (x - x[0]) * 1e4
        P.C = c.T.copy()
        P.psi = psi.copy()
        P.EC = Ec_nodes - psi
        P.EV = Ev_nodes - psi
        P.EFn = EFn.copy()
        P.EFp = EFp.copy()
        P.EF_carriers = EF_carriers.T.copy()
        P.Cfam = Cfam
        P.mu = np.zeros((J, num_elements))
        for element in range(num_elements):
            P.mu[:, element] = _local_mu(eta, c, natives[element], model, element, EFn)
        if has_precips:
            num_types = len(model.precips_cells)
            P.precips_number = np.zeros((J, num_types))
            P.precips_units = np.zeros((J, num_types))
            P.precips_mean_radius_nm = np.zeros((J, num_types))
            for p, cells in enumerate(model.precips_cells):
                index = model.precips_index[cells.off + np.arange(cells.nz)]
                P.precips_number[:, p] = c[index].sum(axis=0)
                P.precips_units[:, p] = cells.units @ c[index]
                mean_units = P.precips_units[:, p] / np.maximum(P.precips_number[:, p], 1e-300)
                P.precips_mean_radius_nm[:, p] = 1e7 * model.precips_data[p].r1 * mean_units ** (1 / 3)
        # current densities (A/cm^2, along +x) at the faces between the nodes
        P.x_face_um = 0.5 * (P.x_um[1:] + P.x_um[:-1])
        faces = sol.J_faces[k]
        P.J_species = faces.J_species.T.copy()
        P.J_displacement = faces.J_displacement.copy()
        P.flux = faces.flux.T.copy()
        P.J_total = P.J_species.sum(axis=1) + P.J_displacement
        if has_tunneling_faces:
            # conditions.schottky_tunneling_feedback: the tunneled electrons' current
            # (NaN where the faces have no step, as J_species)
            P.J_tunneling = np.full(P.J_displacement.size, np.nan)
            if 'J_tunneling' in faces:
                P.J_tunneling = np.asarray(faces.J_tunneling, dtype=float).ravel().copy()
            P.J_total = P.J_total + P.J_tunneling
        if has_trap_faces:
            # trap-assisted tunneling: the electrons from the metal into the traps
            P.J_trap_tunneling = np.full(P.J_displacement.size, np.nan)
            if 'J_trap_tunneling' in faces:
                P.J_trap_tunneling = np.asarray(faces.J_trap_tunneling, dtype=float).ravel().copy()
            P.J_total = P.J_total + P.J_trap_tunneling
        out.prof.append(P)
        rho = model.q @ c
        if layer_info is not None:
            rho = rho + layer_nodes(layer_info, x).fixed_charge
        out.Q_bulk[k] = e * np.sum(rho * volume)
        # charge held in the surface states (Gauss's law, zero field outside)
        out.sigma_L[k] = -eps_s[0] * (psi[1] - psi[0]) / hh[0] - e * volume[0] * rho[0]
        if has_right:
            out.sigma_R[k] = eps_s[-1] * (psi[J - 1] - psi[J - 2]) / hh[J - 2] - e * volume[J - 1] * rho[J - 1]
        out.Q_total[k] = out.Q_bulk[k] + out.sigma_L[k] + out.sigma_R[k]
        out.element_totals[:, k] = (model.dm.T @ c) @ volume
        if has_right:
            out.vR[k] = sol.Yc[k][-1] * kT
    out.currents = sol.currents
    out.growth_L_nm = 1e7 * sol.surface_growth_cm[0]
    out.growth_R_nm = 1e7 * sol.surface_growth_cm[1]
    out.growth_to_surface = sol.G_to_surface_cm2
    out.growth_balance_error = np.sum(sol.G_to_surface_cm2, axis=0) + (sol.G_deficit_cm2 - sol.G_deficit_cm2[0])
    return out


def report_diffusion(model, defects, conditions, T):
    """Prints how diffusion enters a run at T (K): isotropic, or the depth
    direction and, for each defect family with an anisotropic tensor, its
    principal values, the diffusivity along the depth, its ratio to the
    database D along the reference direction, and the 3D capture diffusivity."""
    if conditions.get('diffusion_anisotropy_flag', 'Off') != 'On':
        print('Diffusion: isotropic tensors (diffusion_anisotropy_flag Off)')
        return
    n = crystal_direction_vector(conditions.depth_direction, conditions.lattice_constants_A, conditions.lattice_angles_deg)
    n = np.ravel(n)
    print(f'Diffusion along the depth direction {conditions.depth_direction} = ({n[0]:.4f}, {n[1]:.4f}, {n[2]:.4f}) '
          f'in the crystal frame (a*, b, c)')
    diffusion = diffusion_coefficients(defects, conditions, T)
    for members in model.fam_members:
        for i in members:
            k = model.code[i]
            is_mobile = diffusion.D_reference[k] > 0
            is_anisotropic = np.any(model.D_axes[i] != model.D_axes[i, 0])
            if is_mobile and is_anisotropic:
                ratio = model.D_depth[i] / diffusion.D_reference[k]
                print(f'  {model.names[i]:<24s} D(a*, b, c) {model.D_axes[i, 0]:.2e} {model.D_axes[i, 1]:.2e} '
                      f'{model.D_axes[i, 2]:.2e}, depth {model.D_depth[i]:.2e} ({ratio:.3g} x D along '
                      f'{defects.cs_D_reference_direction[k]}), capture {model.D[i]:.2e} cm^2/s')
                break
