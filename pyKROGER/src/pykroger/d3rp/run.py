"""KROGER.D3RP1D: defect drift-diffusion-reaction-Poisson in 1D.

MATLAB: core/+KROGER/D3RP1D.m.
"""

import numpy as np

from ..kinetics.frozen_processes import frozen_process_settings, frozen_process_summary
from ..kinetics.network import kinetic_network
from ..kinetics.precipitates import precips_at_T, precips_attach, precips_setup
from ..struct import Struct
from .geometry import d3rp_mesh, surface_EF_reference
from .initial import initial_bulk, initial_profile
from .layer_bands import attach_band_profile, contact_surface_bc
from .layers import layers
from .light import LightSource, has_light
from .postprocess import postprocess, report_diffusion
from .problem_check import check_conditions, decide
from .schottky import schottky_leakage_result
from .site_exclusion import site_exclusion_setup
from .solution_check import store_checks
from .reduced_solver import transient_frozen_defects


def build_model(conditions, defects, rxns, precips=None, layer_databases=None):
    """Steps 1-2 of D3RP1D: the model at conditions.T_anneal (with site
    exclusion and precipitate cells when requested) and the initial bulk
    state.  Returns a Struct with model, cbulk (with the precipitate cells),
    E_ref, c_T_init, z0 (initial cells), has_precips and, for a layered wafer
    (conditions.layers), layer_bulk (c and EF of every layer's bulk state,
    initial_bulk; None otherwise).  layer_databases: what each layer uses
    when the layers name their own databases (d3rp.layer_databases,
    resolve_layer_databases; defects and rxns are then the union databases)."""
    from .material_files import check_materials_resolved
    from .interface_files import check_interfaces_resolved
    check_materials_resolved(conditions)
    check_interfaces_resolved(conditions)
    T = conditions.T_anneal
    is_anisotropic = conditions.get('diffusion_anisotropy_flag', 'Off') == 'On'
    if is_anisotropic and not conditions.get('depth_direction', ''):
        raise ValueError("KROGER.D3RP1D: diffusion_anisotropy_flag = 'On' needs conditions.depth_direction, the "
                         "crystallographic direction of the depth (e.g. '(001)', '(-201)' or '[010]')")
    model = kinetic_network(defects, conditions, T, rxns)
    # species frozen in place (e.g. the ions during a fast measurement)
    frozen_processes = frozen_process_settings(conditions)
    frozen = list(conditions.get('frozen_species_names', []))
    frozen += [name for name in frozen_processes.species if name not in frozen]
    for name in frozen:
        if name not in model.names:
            raise ValueError(f'conditions.frozen_species_names: {name} is not a simulated species')
        model.D_depth[list(model.names).index(name)] = 0.0
    if frozen:
        print(f'Frozen in place (no transport): {", ".join(frozen)}')
    if frozen_processes.defect_transport:
        # every species that is not an electronic carrier
        model.D_depth[np.asarray(model.carrier) < 0] = 0.0
    summary = frozen_process_summary(frozen_processes)
    if summary:
        print(f'Frozen processes: {summary}')
    counts = model.rxn_counts
    print(f'KROGER.D3RP1D model at {T:.1f} K: {model.Ns} species, {model.R} reactions (rxns database: {counts.closed} closed, '
          f'{counts.frozen} frozen, {counts.zero_rate} zero rate, {counts.not_simulated} with species not simulated)')
    if counts.frozen_by_process:
        print(f'  {counts.frozen_by_process} reactions frozen by conditions.frozen_processes')
    if layer_databases is not None:
        from .layer_databases import layer_species
        model.layer_species = layer_species(model, conditions, layer_databases, T)
        print(f'Layer databases: {", ".join(n or "(problem)" for n in layer_databases.defect_names)} (defects), '
              f'{", ".join(n or "(problem)" for n in layer_databases.rxns_names)} (reactions)')
    report_diffusion(model, defects, conditions, T)
    site_exclusion = site_exclusion_setup(model, conditions, defects)
    if site_exclusion is not None:
        model.site_exclusion = site_exclusion
        limited = ', '.join(f'type {s} ({conditions.num_sites[s]:.3g} cm-3)' for s in site_exclusion.site_types)
        print(f'Site exclusion on site {limited}: {", ".join(model.names[i] for i in site_exclusion.species)}')

    cbulk, E_ref, c_T_init, layer_bulk = initial_bulk(model, conditions, defects, rxns, T, conditions.init_mode,
                                                      with_layers=True, layer_databases=layer_databases)
    if layer_bulk is not None:
        layer_info = layers(conditions)
        for k in range(layer_info.count):
            print(f'Layer {k + 1} ({layer_info.names[k]}, {1e4 * layer_info.thickness_cm[k]:.4g} um, N_D - N_A = '
                  f'{layer_info.net_doping[k]:.3e} cm-3): EF = {layer_bulk.EF[k]:.4f} eV (Ec - EF = '
                  f'{model.bands.Ec - layer_bulk.EF[k]:.4f} eV), n = {layer_bulk.c[model.ie, k]:.3e} cm-3')
        print(f'Reference (E_ref): layer {layer_info.reference + 1} at the back face')
    else:
        print(f'Initial bulk: EF = {E_ref:.4f} eV (Ec - EF = {model.bands.Ec - E_ref:.4f} eV), n = {cbulk[model.ie]:.3e} cm-3')

    # precipitates: immobile pseudo-species appended to the species list
    has_precips = precips is not None and (not isinstance(precips, (list, tuple)) or len(precips) > 0)
    z0 = np.zeros(0)
    if has_precips:
        precips_cells = precips_setup(precips, model, defects)
        precips_data = precips_at_T(precips_cells, precips, model, conditions, T)
        model = precips_attach(model, precips_cells, precips_data)
        z0 = np.zeros(model.precips_index.size)
        init_cells = conditions.get('precips_init_cells', None)
        if init_cells is not None and np.size(init_cells) > 0:
            z0 = np.asarray(init_cells, dtype=float).ravel()
        cbulk = np.concatenate([cbulk, z0])
        print(f'Precipitates: {z0.size} size cells per node ({", ".join(cells.name for cells in precips_cells)})')
    if site_exclusion is not None:
        # set up again for the full species list (precipitate cells use no sites)
        model.site_exclusion = site_exclusion_setup(model, conditions, defects)

    return Struct(model=model, cbulk=cbulk, E_ref=E_ref, c_T_init=c_T_init, z0=z0, has_precips=has_precips,
                  layer_bulk=layer_bulk)


def finish_result(result, sol, conditions, defects, setup, symmetric, bcL, bcR):
    """Initial state, surface conditions and solver statistics of a run (shared by
    D3RP1D and D3RP1D_TD); prints the summary."""
    result.E_ref = setup.E_ref
    result.c_bulk_init = setup.cbulk
    result.c_bulk_T_init = setup.c_T_init
    result.symmetric = bool(symmetric)
    if setup.get('layer_bulk') is not None:
        # bulk state of every layer of a layered wafer (conditions.layers)
        result.layer_c_bulk = setup.layer_bulk.c
        result.layer_EF_bulk = setup.layer_bulk.EF
    result.EFs_left = bcL.EFs
    result.EFs_right = bcR.EFs
    if bcL.get('EF_free', False):
        # surface Fermi level at every output time (it is an unknown)
        result.EFs_left_t = sol.EFs_left_t
    result.mu_surface_left = bcL.mu
    result.mu_surface_right = bcR.mu
    # solver statistics
    for field in ('nsteps', 'nrejected', 'nfailed', 'full_newton_retries', 'n_positivity_retries', 'n_factorizations',
                  'nodes_inserted', 'nodes_removed', 'step_stats', 'wall_time'):
        result[field] = sol[field]
    print(f'Done: {sol.nsteps} steps ({sol.nrejected} rejected, {sol.nfailed} Newton failures, '
          f'{sol.full_newton_retries} full-Newton retries), {sol.wall_time:.1f} s')
    if conditions.get('growth_element', ''):
        print(f'Front surface advanced {result.growth_L_nm[-1]:.3f} nm ({conditions.growth_element} conservation)')
    element_names = list(defects.element_names)
    # atoms held by sheet species (conditions.interfaces, d3rp.interface_reactions)
    # count in the element totals
    interface = sol.get('interface', None)
    faces = interface.get('faces', None) if interface is not None else None
    if faces is not None and faces.n_sheet:
        nv = setup.model.Ns + 1
        elements = np.vstack([face.sheet_elements for face in faces.entries])
        for k, y in enumerate(sol.Yc):
            J = sol.Xc[k].size
            z = np.asarray(y[nv * J + faces.first_unknown:nv * J + faces.first_unknown + faces.n_sheet], dtype=float)
            n = np.maximum(np.exp(z) - conditions.solver.c_shift, 0)
            result.element_totals[:, k] = result.element_totals[:, k] + elements.T @ n
    for name in conditions.get('fixed_element_names', []):
        totals = result.element_totals[element_names.index(name)]
        if abs(totals[0]) < 1:   # (cm^-2) none at the start but round-off
            print(f'{name} total: {totals[-1]:.2e} cm-2 (none at the start)')
        else:
            print(f'{name} total changed by {abs(totals[-1] / totals[0] - 1):.2e} (relative)')
    # Schottky reverse leakage of every stored profile (post-processing)
    result = schottky_leakage_result(result, conditions, setup.model)
    # post-run solution checks: a pass/fail table in result.checks, printed
    result = store_checks(result, setup.model, conditions, defects, bcL, bcR)
    return result


def D3RP1D(conditions, defects, rxns, precips=None, accept_warnings=False, check_problem=True):
    """Runs one isothermal anneal of a wafer (KROGER.D3RP1D).

    1) builds the model (species + reaction network from rxns) at
       conditions.T_anneal; the depth coordinate is along
       conditions.depth_direction (Miller notation), which sets the
       diffusivities of the fluxes when diffusion_anisotropy_flag = 'On'
    2) sets the initial bulk state (conditions.init_mode: 'equilibrium',
       'fullquench' or 'user', see :func:`initial_bulk`)
    3) meshes the wafer, sets the surface conditions and the initial
       quasi-equilibrium band bending
    4) integrates in time and post-processes

    precips (optional): precipitate definitions (kinetics.precips_new); their
    size distributions are solved at every node, with initial cell
    populations conditions.precips_init_cells (uniform; default 0).
    conditions.site_exclusion_site_types (optional, 0-based) limits the
    occupancy of those site types to conditions.num_sites (lattice-gas
    statistics, d3rp.site_exclusion).  conditions.EFs_ref may be one
    reference for both surfaces or a [left, right] pair.  Light: see
    d3rp.light (pair generation through one face; the floating wafer then
    develops its photovoltage).  conditions.frozen_species_names: species
    held in place (no transport).
    conditions, defects and rxns are not modified and not copied into the
    result, which holds computed results only.

    The run starts with the problem checker (d3rp.problem_check): errors stop
    it with one message listing every problem; warnings are printed and the
    user is asked whether to go on, unless accept_warnings (scripts and batch
    runs, which otherwise stop).  check_problem=False skips the checker (a
    caller that has already checked the problem).
    """
    from .layer_databases import resolve_layer_databases
    defects, rxns, layer_databases = resolve_layer_databases(conditions, defects, rxns)
    if check_problem:
        decide(check_conditions(conditions, defects, rxns, 'D3RP1D'), 'D3RP1D', accept_warnings)
    setup = build_model(conditions, defects, rxns, precips, layer_databases)
    model = setup.model
    cbulk = setup.cbulk
    E_ref = setup.E_ref
    has_precips = setup.has_precips
    z0 = setup.z0
    T = conditions.T_anneal

    # symmetry of the two faces
    same_faces = np.array_equal(np.asarray(conditions.ambient_left), np.asarray(conditions.ambient_right)) and \
        conditions.EFs_left_eV == conditions.EFs_right_eV and \
        surface_EF_reference(conditions, 'left') == surface_EF_reference(conditions, 'right') and \
        not has_light(conditions)
    symmetric = conditions.symmetry_flag == 'On' or (conditions.symmetry_flag == 'Auto' and same_faces)
    # layered wafer (conditions.layers): both faces, no surface growth
    has_layers = setup.layer_bulk is not None
    if has_layers:
        if conditions.symmetry_flag == 'On' or conditions.get('surface_growth_flag', 'Off') == 'On':
            raise ValueError('KROGER.D3RP1D: a layered wafer (conditions.layers) needs symmetry_flag Off or Auto and '
                             'surface_growth_flag Off')
        symmetric = False
    mesh = d3rp_mesh(conditions, symmetric)
    print(f'Mesh: {mesh.J} nodes, symmetric half-wafer = {int(symmetric)}, floating-potential unknown = {int(not symmetric)}')
    # position-dependent bands of the layers (d3rp.layer_bands)
    attach_band_profile(model, conditions, mesh)

    # bulk Fermi level at each face (an ohmic face is held at it): that of the
    # layer at the face of a layered wafer, E_ref otherwise
    EF_left = setup.layer_bulk.EF[0] if has_layers else E_ref
    EF_right = setup.layer_bulk.EF[-1] if has_layers else E_ref
    bcL = contact_surface_bc(model, conditions, defects, 'left', E_ref, EF_left)
    bcR = bcL if symmetric else contact_surface_bc(model, conditions, defects, 'right', E_ref, EF_right)
    Y0, info0 = initial_profile(model, conditions, mesh, cbulk, E_ref, bcL, bcR, setup.layer_bulk)
    if has_precips:
        # as in the MATLAB code, the cells enter as ln(z0 + c_shift), which the
        # time integration shifts once more (initial cells z0 + c_shift)
        Y0[1 + model.precips_index, :] = np.log(z0 + conditions.solver.c_shift)[:, None]
    print(f'Initial band bending solved ({info0.qe_iterations} Newton iterations); surface psi = '
          f'{Y0[0, 0] * conditions.kB * T:.3f} V')

    light = None
    if has_light(conditions):
        if symmetric:
            raise ValueError('KROGER.D3RP1D: light enters through one face; use symmetry_flag Off or Auto')
        light = LightSource(conditions)
    sol = transient_frozen_defects(model, conditions, defects, mesh, bcL, bcR, Y0, light=light)
    result = postprocess(sol, model, conditions, defects)

    return finish_result(result, sol, conditions, defects, setup, symmetric, bcL, bcR)
