"""Reduced drift-diffusion-Poisson (DDP) solve of a run whose defects are all
frozen (MATLAB: D3RP/D3RP_reduced_solver.m).

When conditions.frozen_processes leaves no defect able to move (D = 0 for
every species that is not an electronic carrier) and no reaction that
involves a defect (capture and emission and defect reactions frozen, or the
reactions frozen in the rxns database), each defect keeps its starting
concentration at every node: its rows of the full system only say
c(t) = c(0).  The reduced solve drops them.  The unknowns per node are the
potential and the electronic carriers only, and the defects enter Poisson's
equation as a fixed charge q_defects . c_defects(x), added to
mesh.fixed_charge.  The same time integrator (d3rp.transient) runs on the
smaller system; the solution is then expanded back to every species (the
defects at their starting values, their fluxes zero), so the result is that
of the full run with every output in place.

The reduced solve equals the full one to the Newton tolerance: the frozen
defect rows of the full system are local, carry no error in the step
control and leave the carrier and Poisson rows unchanged.

Site exclusion acts only on the fluxes of the species on the limited sites;
when those are all frozen defects (no flux) it has no effect and the reduced
model drops it.  Not used (the full engine runs, with the reason printed)
with precipitates, site exclusion of electronic carriers, mediated diffusion, interface states, trap-assisted
tunneling, field-enhanced reactions or surface growth, which couple the
defects to the rest in ways the reduced model does not hold.
conditions.frozen_processes.reduced_solver = False keeps every species in
the solve.
"""

import numpy as np

from ..kinetics.frozen_processes import frozen_process_settings
from ..struct import Struct
from .defect_generation import has_defect_generation
from .band_to_band_tunneling import band_to_band_tunneling_setup
from .trap_tunneling import field_enhancement_setup, trap_tunneling_setup
from .transient import transient

# fields of the model with one entry (row) per species
_PER_SPECIES_FIELDS = ('names', 'code', 'q', 'g', 'lnN', 'D', 'D_axes', 'D_depth', 'dm', 'fam', 'carrier', 'vth')
# fields of the model that index the defect database by species; the
# transient does not use them, so the reduced model has none
_DATABASE_MAP_FIELDS = ('fam_names', 'fam_members', 'fam_dbindex', 'cs_map', 'def_map', 'dsel')
# fields of a surface condition with one entry per species
_PER_SPECIES_SURFACE_FIELDS = ('type', 'c', 'v', 'image_force_charge', 'lnc_at_EF0')


def reduced_solver_reason(model, conditions, mesh, interface=None):
    """Why the reduced DDP solve cannot be used for this run ('' when it can).
    'not requested' when conditions.frozen_processes freezes nothing or sets
    reduced_solver False."""
    settings = frozen_process_settings(conditions)
    if not settings.any or not settings.reduced_solver:
        return 'not requested'
    is_defect = np.asarray(model.carrier) < 0
    if not np.any(is_defect):
        return 'no defects'
    if np.any(np.asarray(model.D_depth)[is_defect] != 0):
        mobile = [model.names[i] for i in np.flatnonzero(is_defect & (np.asarray(model.D_depth) != 0))]
        return 'defects still move: ' + ', '.join(mobile)
    involved = np.asarray(abs(model.rx.Sabs).sum(axis=1)).ravel() != 0 if model.R else np.zeros(model.Ns, dtype=bool)
    if np.any(involved & is_defect):
        reacting = [model.names[i] for i in np.flatnonzero(involved & is_defect)]
        return 'defects still react: ' + ', '.join(reacting)
    if model.get('precips_index', None) is not None and np.size(model.precips_index):
        return 'precipitates'
    site_exclusion = model.get('site_exclusion', None)
    if site_exclusion is not None and np.any(~is_defect[np.asarray(site_exclusion.species, dtype=int)]):
        return 'site exclusion of electronic carriers'
    if model.med.n:
        return 'mediated diffusion'
    if interface is not None:
        return 'interface states'
    if not mesh.symmetric and trap_tunneling_setup(model, conditions, mesh) is not None:
        return 'trap-assisted tunneling'
    if field_enhancement_setup(model, conditions) is not None:
        return 'field-enhanced reactions'
    if band_to_band_tunneling_setup(model, conditions) is not None:
        return 'band-to-band tunneling'
    if model.get('insulator', None) is not None:
        return 'insulator layer'
    if model.get('layer_species', None) is not None:
        return 'layer databases'
    if conditions.get('surface_growth_flag', 'Off') == 'On':
        return 'surface growth'
    if has_defect_generation(conditions):
        return 'defect generation'
    return ''


def reduce_model(model, keep):
    """The model of the species keep (0-based indices, every electronic
    carrier among them) with the reactions remapped; every reaction must
    involve kept species only."""
    keep = np.asarray(keep, dtype=int)
    new_index = np.full(model.Ns, -1, dtype=int)
    new_index[keep] = np.arange(keep.size)
    reduced = Struct(model)
    for field in _PER_SPECIES_FIELDS:
        value = model[field]
        reduced[field] = [value[i] for i in keep] if isinstance(value, list) else np.asarray(value)[keep]
    for field in _DATABASE_MAP_FIELDS:
        reduced.pop(field, None)
    # site exclusion of frozen defects only (reduced_solver_reason): no effect
    reduced.pop('site_exclusion', None)
    # position-dependent bands (d3rp.layer_bands): the rows of the kept species
    profile = model.get('band_profile', None)
    if profile is not None:
        reduced.band_profile = Struct(profile)
        reduced.band_profile.shift_g = profile.shift_g[keep]
        reduced.band_profile.shift_lnN = profile.shift_lnN[keep]
        if profile.get('image_g', None) is not None:
            reduced.band_profile.image_g = profile.image_g[keep]
    reduced.Ns = int(keep.size)
    if 'Ns_network' in model:
        reduced.Ns_network = int(keep.size)
    if np.any(new_index[model.icar] < 0):
        raise ValueError('reduce_model: every electronic carrier must be kept')
    reduced.icar = new_index[model.icar]
    reduced.ie = int(new_index[model.ie])
    reduced.ih = int(new_index[model.ih])

    rx = Struct(model.rx)
    rx.reac = [new_index[np.asarray(side, dtype=int)] for side in model.rx.reac]
    rx.prod = [new_index[np.asarray(side, dtype=int)] for side in model.rx.prod]
    if any(np.any(side < 0) for side in rx.reac + rx.prod):
        raise ValueError('reduce_model: a reaction involves a species that is not kept')
    rx.Mf = model.rx.Mf[:, keep]
    rx.Mb = model.rx.Mb[:, keep]
    rx.S = model.rx.S[keep, :]
    rx.Sabs = model.rx.Sabs[keep, :]
    rx.medB = model.rx.medB[:, keep]
    diffpair = np.array(model.rx.diffpair, dtype=int)
    is_diffusion = np.asarray(model.rx.rcode) == 1
    diffpair[is_diffusion] = new_index[diffpair[is_diffusion]]
    rx.diffpair = diffpair
    jb = np.array(model.rx.jb, dtype=int)
    is_SRH = np.asarray(model.rx.rcode) == 3
    jb[is_SRH] = new_index[jb[is_SRH]]
    rx.jb = jb
    tri = Struct(model.rx.tri)
    tri.i = new_index[tri.i]
    tri.k = new_index[tri.k]
    if np.any(tri.i < 0) or np.any(tri.k < 0):
        raise ValueError('reduce_model: a reaction involves a species that is not kept')
    rx.tri = tri
    reduced.rx = rx
    med = Struct(model.med)
    med.A = model.med.A[:, keep]
    reduced.med = med
    return reduced


def _reduce_surface(bc, keep):
    reduced = Struct(bc)
    for field in _PER_SPECIES_SURFACE_FIELDS:
        if field in bc:
            reduced[field] = np.asarray(bc[field])[keep]
    return reduced


def _expand_unknowns(y_reduced, keep, frozen_w, nv, J):
    """The full unknown vector from a reduced one: the frozen species at
    their starting shifted-log values frozen_w (n_frozen x J)."""
    nv_reduced = keep.size + 1
    Y_reduced = np.reshape(y_reduced[:nv_reduced * J], (nv_reduced, J), order='F')
    Y = np.empty((nv, J))
    Y[0] = Y_reduced[0]
    Y[1 + keep] = Y_reduced[1:]
    frozen = np.setdiff1d(np.arange(nv - 1), keep)
    Y[1 + frozen] = frozen_w
    return np.concatenate([Y.ravel(order='F'), y_reduced[nv_reduced * J:]])


def _expand_species_rows(values, keep, Ns, fill):
    """Ns x ... array with the rows of the kept species from values and fill
    in the others."""
    values = np.asarray(values)
    full = np.full((Ns,) + values.shape[1:], fill, dtype=float)
    full[keep] = values
    return full


def _expand_species_columns(values, keep, Ns):
    """... x Ns array with the columns of the kept species from values and 0
    in the others."""
    values = np.asarray(values)
    full = np.zeros(values.shape[:-1] + (Ns,))
    full[..., keep] = values
    return full


def transient_frozen_defects(model, conditions, defects, mesh, bcL, bcR, Y0, bias=None, vR0=0.0, light=None,
                             interface=None, Z0=None):
    """d3rp.transient, with the reduced DDP solve when every defect is frozen
    (module notes); the solution Struct has the shape of the full run."""
    reason = reduced_solver_reason(model, conditions, mesh, interface)
    if reason:
        if reason != 'not requested':
            print(f'Reduced drift-diffusion-Poisson solve not used ({reason}): every species is solved')
        return transient(model, conditions, defects, mesh, bcL, bcR, Y0, bias=bias, vR0=vR0, light=light,
                         interface=interface, Z0=Z0)
    Ns = model.Ns
    keep = np.flatnonzero(np.asarray(model.carrier) >= 0)
    frozen = np.flatnonzero(np.asarray(model.carrier) < 0)
    c0 = conditions.solver.c_shift
    Y0 = np.asarray(Y0, dtype=float)
    # the defects as the full solve holds them: w = ln(c + c0), c = exp(w) - c0
    frozen_w = np.log(np.exp(Y0[1 + frozen]) + c0)
    frozen_c = np.maximum(np.exp(frozen_w) - c0, 0)
    reduced_mesh = Struct(mesh)
    defect_charge = np.asarray(model.q)[frozen] @ frozen_c
    reduced_mesh.fixed_charge = mesh.fixed_charge + defect_charge if 'fixed_charge' in mesh else defect_charge
    reduced_model = reduce_model(model, keep)
    reduced_bcL = _reduce_surface(bcL, keep)
    reduced_bcR = reduced_bcL if bcR is bcL else _reduce_surface(bcR, keep)
    print(f'Reduced drift-diffusion-Poisson solve: {keep.size} carriers and the potential per node; '
          f'{frozen.size} frozen defect species as fixed charge')
    Y0_reduced = np.vstack([Y0[:1], Y0[1 + keep]])
    sol = transient(reduced_model, conditions, defects, reduced_mesh, reduced_bcL, reduced_bcR, Y0_reduced, bias=bias,
                    vR0=vR0, light=light, interface=None, Z0=None)

    # back to every species
    J = mesh.J
    nv = Ns + 1
    sol.Yc = [None if y is None else _expand_unknowns(y, keep, frozen_w, nv, J) for y in sol.Yc]
    sol.mesh_final = mesh
    currents = sol.currents
    for field in ('J_species_left', 'J_species_right', 'flux_left', 'flux_right', 'transferred_left',
                  'transferred_right'):
        currents[field] = _expand_species_columns(currents[field], keep, Ns)
    for k, faces in enumerate(sol.J_faces):
        if faces is None:
            continue
        faces = Struct(faces)
        fill = np.nan if np.all(np.isnan(faces.J_species)) else 0.0
        faces.J_species = _expand_species_rows(faces.J_species, keep, Ns, fill)
        if 'flux' in faces:
            faces.flux = _expand_species_rows(faces.flux, keep, Ns, fill)
        sol.J_faces[k] = faces
    sol.reduced_solver = Struct(carriers=[model.names[i] for i in keep], fixed_defects=[model.names[i] for i in frozen])
    return sol
