"""Interfaces: sheet species, interface reactions and dipoles at the faces,
and sheet species, reactions and crossing rules between two layers.

MATLAB: D3RP/D3RP_interface_reactions_build.m, D3RP_interface_reactions_terms.m,
D3RP_interface_reactions_dipole.m.

Design "D3RP: interfaces, interface reactions and a reusable barrier package",
sections 2 to 6, at the faces (the left contact and the right face) and at
the boundaries between layers (conditions.layers).  A boundary uses the mesh
node on it (which belongs to the front layer) and the next node (the first
of the back layer), so no second node is added.  Off when
conditions.interfaces is absent or empty.

conditions.interfaces is a list of entries:
  name                      label (text)
  location                  'left' (the left contact, x = 0), 'right' (the
                            back face) or k, the boundary between layer k
                            and layer k+1 (conditions.layers, counted from 1)
  reservoir                 'metal', 'ambient' or 'none' (default 'none';
                            'none' between layers)
  sites                     interface sites: list of {name, density_cm2}
  sheet_species             species that exist only on the interface (cm^-2),
                            list of entries:
    name                    label, unique among all species
    charge                  charge (e)
    site                    name of the interface site it occupies
    elements                atoms it holds relative to the perfect crystal and
                            the clean interface ({element: count}, default none)
    standard_energy_eV      g at E_F = 0 and element chemical potentials 0,
                            the reference of cs_Eform (default 0)
    initial_cm2             density at the start (default 0)
    dipole_separation_nm,   a dipole sheet species: charge separation d (nm)
    dipole_charge_e,        and the charge q (e, default 1) of its two ends,
    dipole_eps_r            and the relative permittivity across it (default
                            conditions.eps_r), at either face.  The
                            potential steps across the face by
                            sum q e n d / (eps0 eps_r), higher on the side
                            of the positive ends; d > 0 puts the positive
                            ends toward +x (into the semiconductor at the
                            left contact, toward the metal or ambient at the
                            right face).  So d > 0 lowers the electron
                            barrier at the left contact and raises it at the
                            right face.  Not between layers: a fixed dipole
                            there is given in the interface file and steps
                            the electron affinity (pykroger.d3rp.interface_files)
  reactions                 interface reactions, list of entries in the rxns
                            format with a place tag on each name:
    name                    label
    reactant_names,         names with place tags: X@face (species X of the
    product_names           bulk at the face node; at a face only),
                            X@front and X@back (species X of the bulk at the
                            last node of the front layer, on the boundary,
                            or at the first node of the back layer; between
                            layers only), X@sheet (a sheet species,
                            or an interface site name for an empty site),
                            e^{-}@metal, h^{+}@metal (carriers at the metal
                            Fermi level; left contact only), El@metal and
                            El@ambient (element El at the metal's or the
                            ambient's chemical potential)
    reactant_stoichiometry, numbers of each name (default 1 each)
    product_stoichiometry
    rate_type               'velocity': kf = k0 (cm/s) times the empty or
                            occupied fraction of every sheet reactant (one
                            bulk reactant); 'arrhenius': kf = k0 exp(-Ea/kBT),
                            units set by the reaction order (cm^-3 and cm^-2
                            densities); 'SRH': kf = k0 (cross section, cm^2)
                            times the thermal velocity of its band carrier
                            reactant, exp(-Ea/kBT)
    k0, E_activation        (E_activation eV, default 0)
    kb_mode                 'DetailedBalance' (default) or 'irreversible'
  metal_mu_eV               element chemical potentials of the metal
                            ({element: mu}, eV, cs_Eform reference); elements
                            not given cannot enter or leave the metal
  interfacial_layer_nm,     left contact only: an interfacial layer between
  interfacial_layer_eps_r   the metal and the semiconductor (as for
                            conditions.interface_defects): the sheet charge
                            then moves the barrier (Bardeen)
  blocked_species           between layers only: bulk species that do not
                            drift or diffuse across the boundary (the mesh
                            face from the boundary node to the next node);
                            they cross only by the reactions of the
                            interface, e.g. X@front -> X@back (default none:
                            every species crosses by drift and diffusion)

Rates per area: R = kf prod(a_reactants^nu) - kb prod(a_products^nu), with the
activity a of a bulk species its density at the face node (cm^-3), of a sheet
species its sheet density, of an empty site the site density minus the
densities of its occupants, and 1 for a reservoir.  With kb_mode
'DetailedBalance' kb = kf exp(dG0/kBT), dG0 = sum_products nu eta0 -
sum_reactants nu eta0, from the electrochemical potentials
eta = eta0 + kBT ln a:
  bulk species   eta0 = g - kBT ln N + kBT delta + q kBT phi   (as kinetic_species),
                 with g and ln N of the node's layer and band position
                 (conditions.layers, layer databases)
  sheet species  eta0 = g - kBT ln N_site + q kBT phi
  empty site     eta0 = -kBT ln N_site
  e^{-}@metal    eta0 = E_F,metal;  h^{+}@metal: -E_F,metal
  El@metal       eta0 = metal_mu_eV(El);  El@ambient: the ambient's mu at that
                 face (conditions.ambient_mu_function, mu_surface_extra)
so every reaction has zero net rate in equilibrium (lattice-gas statistics
on each site), also a reaction X@front -> X@back that moves a species
across a band offset or between two layer databases.  The sheet densities are unknowns z = ln(n + c0) after those
of conditions.interface_defects (d3rp.interface_states), before vR; their
charge enters the Poisson row of their node, and the net rates enter the
balances of the bulk species at that node.

The problem checker (problem_check) refuses a reaction whose elements,
charge or interface sites do not balance.  Lattice sites of the crystal are
not changed by a face reaction (a point defect at a face neither makes nor
removes lattice sites), so only the interface sites are counted.
"""

import numpy as np

from ..struct import Struct

LEFT = 'left'
RIGHT = 'right'
LOCATIONS = (LEFT, RIGHT)
RESERVOIRS = ('metal', 'ambient', 'none')
PLACES = ('face', 'sheet', 'metal', 'ambient', 'front', 'back')
BULK_PLACES = ('face', 'front', 'back')
RATE_TYPES = ('velocity', 'arrhenius', 'SRH')
KB_MODES = ('DetailedBalance', 'irreversible')
CARRIER_NAMES_ELECTRON = ('e^{-}', 'e-')
CARRIER_NAMES_HOLE = ('h^{+}', 'h+')
TINY = 1e-300

# term kinds
FACE, SHEET, EMPTY, METAL_CARRIER, ELEMENT = 0, 1, 2, 3, 4


def _field(entry, name, default=None):
    value = entry.get(name, default) if isinstance(entry, dict) else getattr(entry, name, default)
    return default if value is None else value


def _number(entry, name, default=np.nan):
    value = _field(entry, name, None)
    if value is None:
        return float(default)
    value = np.asarray(value, dtype=float).ravel()
    return float(value[0]) if value.size else float(default)


def _as_list(value):
    if value is None:
        return []
    if isinstance(value, (dict, Struct)):
        return [value]
    if isinstance(value, str):
        return [value]
    return list(value)


def interface_list(conditions):
    """The entries of conditions.interfaces as a list ([] when off)."""
    return _as_list(conditions.get('interfaces', None))


def location_of(entry, layer_count=None):
    """'left', 'right', or the boundary k (int, between layers k and k+1)."""
    value = _field(entry, 'location', '')
    if isinstance(value, str):
        location = value.strip().lower()
        if location in LOCATIONS:
            return location
        try:
            value = float(location)
        except ValueError:
            value = np.nan
    else:
        value = np.asarray(value, dtype=float).ravel()
        value = float(value[0]) if value.size == 1 else np.nan
    count = 1 if layer_count is None else int(layer_count)
    if np.isfinite(value) and value == round(value) and 1 <= value <= count - 1:
        return int(round(value))
    where = f'1 to {count - 1} for these layers' if count >= 2 else 'these conditions have one layer, so no boundary'
    raise ValueError(f"conditions.interfaces: location must be 'left', 'right' or a layer boundary k (between layers "
                     f"k and k+1; {where}), not {_field(entry, 'location', '')!r}")


def boundary_nodes(conditions, mesh, boundary):
    """The node on the boundary between layers boundary and boundary+1 (the
    last node of the front layer) and the next node (the first of the back
    layer)."""
    from .layers import layers, node_layer
    info = layers(conditions)
    x = np.asarray(mesh.x, dtype=float).ravel()
    x_boundary = info.interfaces_cm[boundary]
    node = int(np.argmin(np.abs(x - x[0] - x_boundary)))
    owner = node_layer(info, x - x[0])
    if node + 1 >= x.size or owner[node] != boundary - 1 or owner[node + 1] != boundary:
        raise ValueError(f'conditions.interfaces: the mesh has no node on the boundary between layers {boundary} and '
                         f'{boundary + 1}')
    return node, node + 1


def split_name(text):
    """'X@place' -> (X, place)."""
    text = str(text).strip()
    if '@' not in text:
        raise ValueError(f'interface reaction: the name {text!r} has no place tag (@face, @front, @back, @sheet, '
                         f'@metal, @ambient)')
    name, place = text.rsplit('@', 1)
    place = place.strip().lower()
    if place not in PLACES:
        raise ValueError(f'interface reaction: unknown place tag @{place} in {text!r}')
    return name.strip(), place


def _stoichiometry(reaction, field, count):
    values = _field(reaction, field, None)
    if values is None:
        return np.ones(count)
    values = np.atleast_1d(np.asarray(values, dtype=float)).ravel()
    if values.size != count:
        raise ValueError(f'interface reaction {_field(reaction, "name", "")}: {field} needs one number per name')
    return values


def _element_vector(mapping, element_names, label):
    out = np.zeros(len(element_names))
    if mapping is None:
        return out
    items = mapping.items() if isinstance(mapping, dict) else vars(mapping).items() if not isinstance(mapping, Struct) \
        else mapping.items()
    for element, count in items:
        if element not in element_names:
            raise ValueError(f'{label}: unknown element {element}')
        out[element_names.index(element)] = float(count)
    return out


def _element_mu(mapping, element_names):
    mu = np.full(len(element_names), np.nan)
    if mapping is None:
        return mu
    items = mapping.items() if isinstance(mapping, (dict, Struct)) else vars(mapping).items()
    for element, value in items:
        if element in element_names:
            mu[element_names.index(element)] = float(value)
    return mu


def reaction_terms_of(entry, reaction, model, sheet_names, site_names, element_names):
    """The terms of one reaction: lists (kind, index, nu, charge, elements, sites)
    for the reactants and the products; index is a species (bulk), a sheet
    species (within the entry), a site (within the entry), 0/1 for the metal
    electron/hole, or an element."""
    sides = []
    for names_field, stoich_field in (('reactant_names', 'reactant_stoichiometry'),
                                      ('product_names', 'product_stoichiometry')):
        names = [n for n in _as_list(_field(reaction, names_field, [])) if str(n).strip()]
        nu = _stoichiometry(reaction, stoich_field, len(names))
        terms = []
        for text, count in zip(names, nu):
            name, place = split_name(text)
            if place in BULK_PLACES:
                if name not in list(model.names):
                    raise ValueError(f'interface reaction {_field(reaction, "name", "")}: {name} is not a species')
                s = list(model.names).index(name)
                terms.append(Struct(kind=FACE, index=s, nu=count, charge=float(model.q[s]),
                                    elements=np.asarray(model.dm[s], dtype=float), sites=np.zeros(len(site_names)),
                                    place=place))
            elif place == 'sheet':
                if name in sheet_names:
                    k = sheet_names.index(name)
                    terms.append(Struct(kind=SHEET, index=k, nu=count, charge=np.nan, elements=None, sites=None))
                elif name in site_names:
                    k = site_names.index(name)
                    sites = np.zeros(len(site_names))
                    sites[k] = 1
                    terms.append(Struct(kind=EMPTY, index=k, nu=count, charge=0.0,
                                        elements=np.zeros(len(element_names)), sites=sites))
                else:
                    raise ValueError(f'interface reaction {_field(reaction, "name", "")}: {name}@sheet is neither a '
                                     f'sheet species nor an interface site of this interface')
            elif place == 'metal' and (name in CARRIER_NAMES_ELECTRON or name in CARRIER_NAMES_HOLE):
                is_hole = name in CARRIER_NAMES_HOLE
                terms.append(Struct(kind=METAL_CARRIER, index=int(is_hole), nu=count, charge=1.0 if is_hole else -1.0,
                                    elements=np.zeros(len(element_names)), sites=np.zeros(len(site_names)),
                                    place=place))
            else:
                if name not in element_names:
                    raise ValueError(f'interface reaction {_field(reaction, "name", "")}: {name}@{place} is not an '
                                     f'element (or a carrier at the metal)')
                k = element_names.index(name)
                elements = np.zeros(len(element_names))
                elements[k] = 1
                terms.append(Struct(kind=ELEMENT, index=k, nu=count, charge=0.0, elements=elements,
                                    sites=np.zeros(len(site_names)), place=place))
        sides.append(terms)
    return sides[0], sides[1]


def build_faces(conditions, model, mesh, bcL, bcR, element_names, first_unknown, metal_EF_eV):
    """The interfaces of a run (Struct), or None when off.

    first_unknown: index (within the interface unknowns) of the first sheet
    species unknown.  The result holds the sheet species (one unknown each),
    the sites, the reactions as flat term arrays (each term at its own node),
    and the species blocked at the boundaries between layers.
    """
    entries = interface_list(conditions)
    if not entries:
        return None
    kT = conditions.kB * conditions.T_anneal
    element_names = list(element_names)
    from .layers import layers
    layer_info = layers(conditions)
    layer_count = 1 if layer_info is None else int(layer_info.count)
    profile = model.get('band_profile', None)
    species_absent = profile.species_absent if profile is not None and 'species_absent' in profile else None
    mediated = set(int(s) for s in np.atleast_1d(model.med.sp)) if model.get('med', None) is not None \
        and model.med.n else set()
    faces = Struct()
    faces.names = []
    faces.entries = []
    s_name, s_charge, s_node, s_g, s_lnN, s_site, s_initial, s_entry = [], [], [], [], [], [], [], []
    s_dipole = []     # potential step per unit sheet density (units of kBT/q per cm^-2)
    s_left = []       # True for a sheet species at the left contact
    site_density, site_entry = [], []
    r_entry, r_node, r_lnkf, r_irreversible, r_label = [], [], [], [], []
    t_reaction, t_kind, t_index, t_nu, t_side, t_eta0, t_charge, t_node = [], [], [], [], [], [], [], []
    t_global_name = []
    blocked_species, blocked_faces = [], []
    for k, entry in enumerate(entries):
        label = str(_field(entry, 'name', f'interface {k + 1}'))
        location = location_of(entry, layer_count)
        between = not isinstance(location, str)
        if between:
            node, node_back = boundary_nodes(conditions, mesh, location)
        else:
            node = 0 if location == LEFT else mesh.J - 1
            node_back = node
        reservoir = str(_field(entry, 'reservoir', 'none')).strip().lower()
        if reservoir not in RESERVOIRS:
            raise ValueError(f'conditions.interfaces {label}: reservoir must be metal, ambient or none')
        if between and reservoir != 'none':
            raise ValueError(f'conditions.interfaces {label}: an interface between two layers has no reservoir (none)')
        bc = bcL if location == LEFT else bcR
        blocked = [str(name).strip() for name in _as_list(_field(entry, 'blocked_species', [])) if str(name).strip()]
        if blocked and not between:
            raise ValueError(f'conditions.interfaces {label}: blocked_species is for an interface between two layers')
        for name in blocked:
            if name not in list(model.names):
                raise ValueError(f'conditions.interfaces {label}: blocked_species {name} is not a species')
            s = list(model.names).index(name)
            if s in mediated:
                raise ValueError(f'conditions.interfaces {label}: blocked_species {name} moves by mediated diffusion, '
                                 f'which cannot be blocked at a boundary')
            if (s, node) not in set(zip(blocked_species, blocked_faces)):
                blocked_species.append(s)
                blocked_faces.append(node)
        sites = _as_list(_field(entry, 'sites', []))
        site_names = [str(_field(site, 'name')) for site in sites]
        first_site = len(site_density)
        for site in sites:
            site_density.append(_number(site, 'density_cm2'))
            site_entry.append(k)
        species = _as_list(_field(entry, 'sheet_species', []))
        sheet_names = [str(_field(sp, 'name')) for sp in species]
        first_sheet = len(s_name)
        sheet_elements = []
        sheet_sites = []
        for sp in species:
            name = str(_field(sp, 'name'))
            site = str(_field(sp, 'site', ''))
            if site not in site_names:
                raise ValueError(f'conditions.interfaces {label}: sheet species {name} needs one of the sites '
                                 f'{site_names}')
            s_name.append(name)
            s_charge.append(_number(sp, 'charge', 0.0))
            s_node.append(node)
            s_left.append(location == LEFT)
            s_g.append(_number(sp, 'standard_energy_eV', 0.0))
            m = site_names.index(site)
            s_site.append(first_site + m)
            s_lnN.append(np.log(site_density[first_site + m]))
            s_initial.append(_number(sp, 'initial_cm2', 0.0))
            s_entry.append(k)
            d_nm = _number(sp, 'dipole_separation_nm', 0.0)
            if between and d_nm != 0:
                raise ValueError(f'conditions.interfaces {label}: sheet species {name} is a dipole; a dipole between two '
                                 f'layers is given in the interface file (dipoles), which steps the electron affinity')
            eps_r = _number(sp, 'dipole_eps_r', conditions.eps_r)
            charge_e = _number(sp, 'dipole_charge_e', 1.0)
            # step of psi/kBT per unit sheet density: q e d / (eps0 eps_r kBT)
            s_dipole.append(charge_e * conditions.q * d_nm * 1e-7 / (conditions.eps0 * eps_r * kT))
            sheet_elements.append(_element_vector(_field(sp, 'elements', None), element_names,
                                                  f'sheet species {name}'))
            one_site = np.zeros(len(site_names))
            one_site[m] = 1
            sheet_sites.append(one_site)
        if reservoir == 'metal':
            mu_reservoir = _element_mu(_field(entry, 'metal_mu_eV', None), element_names)
        elif reservoir == 'ambient':
            mu_reservoir = np.asarray(bc.get('mu', np.full(len(element_names), np.nan)), dtype=float).ravel()
        else:
            mu_reservoir = np.full(len(element_names), np.nan)
        reactions = _as_list(_field(entry, 'reactions', []))
        checks = []
        for reaction in reactions:
            rname = str(_field(reaction, 'name', f'{label} reaction {len(r_entry) + 1}'))
            reactants, products = reaction_terms_of(entry, reaction, model, sheet_names, site_names, element_names)
            for t in reactants + products:
                if t.kind != FACE:
                    continue
                species_name = list(model.names)[t.index]
                if between and t.place == 'face':
                    raise ValueError(f'interface reaction {rname}: {species_name}@face is for a face; between two '
                                     f'layers name {species_name}@front (the front layer) or {species_name}@back (the '
                                     f'back layer)')
                if not between and t.place != 'face':
                    raise ValueError(f'interface reaction {rname}: {species_name}@{t.place} is for an interface between '
                                     f'two layers; at a face name {species_name}@face')
                t.node = node_back if t.place == 'back' else node
                if species_absent is not None and species_absent[t.index, t.node]:
                    side_label = ('the back layer' if t.place == 'back' else 'the front layer') if between else 'there'
                    raise ValueError(f'interface reaction {rname}: {species_name} is not in the database of '
                                     f'{side_label} (conditions.layers defect_database)')
            rate_type = str(_field(reaction, 'rate_type', 'arrhenius'))
            if rate_type not in RATE_TYPES:
                raise ValueError(f'interface reaction {rname}: rate_type must be one of {", ".join(RATE_TYPES)}')
            kb_mode = str(_field(reaction, 'kb_mode', 'DetailedBalance'))
            if kb_mode not in KB_MODES:
                raise ValueError(f'interface reaction {rname}: kb_mode must be DetailedBalance or irreversible')
            k0 = _number(reaction, 'k0')
            Ea = _number(reaction, 'E_activation', 0.0)
            if not (k0 > 0):
                raise ValueError(f'interface reaction {rname}: k0 must be positive')
            lnkf = np.log(k0) - Ea / kT
            if rate_type == 'velocity':
                bulk = [t for t in reactants if t.kind == FACE]
                if len(bulk) != 1 or bulk[0].nu != 1:
                    raise ValueError(f'interface reaction {rname}: rate_type velocity needs exactly one bulk reactant')
                for t in reactants:
                    if t.kind == SHEET:
                        lnkf -= t.nu * s_lnN[first_sheet + t.index]
                    elif t.kind == EMPTY:
                        lnkf -= t.nu * np.log(site_density[first_site + t.index])
            elif rate_type == 'SRH':
                band = [t for t in reactants if t.kind == FACE and model.carrier[t.index] >= 0
                        and np.isfinite(model.vth[t.index])]
                if len(band) != 1:
                    raise ValueError(f'interface reaction {rname}: rate_type SRH needs one band carrier reactant @face')
                lnkf += np.log(model.vth[band[0].index])
            if (between or (kb_mode == 'DetailedBalance' and location == RIGHT)) and any(
                    t.kind == METAL_CARRIER for t in reactants + products):
                raise ValueError(f'interface reaction {rname}: carriers at the metal are built at the left contact only')
            r = len(r_entry)
            r_entry.append(k)
            r_node.append(node)
            r_lnkf.append(lnkf)
            r_irreversible.append(kb_mode == 'irreversible')
            r_label.append(rname)
            for side, terms in ((-1, reactants), (1, products)):
                for t in terms:
                    if t.kind == FACE:
                        index = t.index
                        eta0 = float(model.g[index] - kT * model.lnN[index])
                        charge = float(model.q[index])
                        gname = list(model.names)[index]
                    elif t.kind == SHEET:
                        index = first_sheet + t.index
                        eta0 = s_g[index] - kT * s_lnN[index]
                        charge = s_charge[index]
                        gname = s_name[index]
                    elif t.kind == EMPTY:
                        index = first_site + t.index
                        eta0 = -kT * np.log(site_density[index])
                        charge = 0.0
                        gname = site_names[t.index]
                    elif t.kind == METAL_CARRIER:
                        index = t.index
                        eta0 = -metal_EF_eV if t.index == 1 else metal_EF_eV
                        charge = t.charge
                        gname = 'h+ (metal)' if t.index == 1 else 'e- (metal)'
                    else:
                        index = t.index
                        mu = mu_reservoir[index]
                        if t.place != reservoir:
                            raise ValueError(f'interface reaction {rname}: {element_names[index]}@{t.place} but the '
                                             f'reservoir of {label} is {reservoir}')
                        if not np.isfinite(mu) and kb_mode == 'DetailedBalance':
                            raise ValueError(f'interface reaction {rname}: element {element_names[index]} has no '
                                             f'chemical potential at the {t.place}')
                        eta0 = float(mu) if np.isfinite(mu) else 0.0
                        charge = 0.0
                        gname = f'{element_names[index]} ({t.place})'
                    t_reaction.append(r)
                    t_node.append(t.node if t.kind == FACE else node)
                    t_kind.append(t.kind)
                    t_index.append(index)
                    t_nu.append(t.nu)
                    t_side.append(side)
                    t_eta0.append(eta0)
                    # the electrostatic part q kBT phi of bulk and sheet species
                    t_charge.append(charge if t.kind in (FACE, SHEET) else 0.0)
                    t_global_name.append(gname)
            checks.append(Struct(name=rname, reactants=reactants, products=products))
        faces.names.append(label)
        faces.entries.append(Struct(name=label, location=location, node=node, node_back=node_back,
                                    reservoir=reservoir, blocked_species=blocked,
                                    sheet_names=sheet_names, site_names=site_names,
                                    sheet=np.arange(first_sheet, len(s_name)),
                                    sites=np.arange(first_site, len(site_density)),
                                    sheet_elements=np.array(sheet_elements).reshape(-1, len(element_names)),
                                    sheet_sites=np.array(sheet_sites).reshape(-1, len(site_names)),
                                    sheet_charges=np.array(s_charge[first_sheet:], dtype=float),
                                    reactions=checks))
    faces.n_sheet = len(s_name)
    faces.first_unknown = int(first_unknown)
    faces.sheet_names = s_name
    faces.s_charge = np.array(s_charge, dtype=float)
    faces.s_node = np.array(s_node, dtype=int)
    faces.s_site = np.array(s_site, dtype=int)
    faces.s_initial = np.array(s_initial, dtype=float)
    faces.s_entry = np.array(s_entry, dtype=int)
    faces.s_dipole = np.array(s_dipole, dtype=float)
    faces.site_density = np.array(site_density, dtype=float)
    faces.site_entry = np.array(site_entry, dtype=int)
    faces.r_entry = np.array(r_entry, dtype=int)
    faces.r_node = np.array(r_node, dtype=int)
    faces.r_lnkf = np.array(r_lnkf, dtype=float)
    faces.r_irreversible = np.array(r_irreversible, dtype=bool)
    faces.r_names = r_label
    faces.t_reaction = np.array(t_reaction, dtype=int)
    faces.t_kind = np.array(t_kind, dtype=int)
    faces.t_index = np.array(t_index, dtype=int)
    faces.t_nu = np.array(t_nu, dtype=float)
    faces.t_side = np.array(t_side, dtype=int)
    faces.t_eta0 = np.array(t_eta0, dtype=float)
    faces.t_charge = np.array(t_charge, dtype=float)
    faces.t_node = np.array(t_node, dtype=int)
    faces.t_names = t_global_name
    # species that cross a boundary between layers only by its reactions: no
    # drift or diffusion across the mesh face from the boundary node onward
    faces.blocked_species = np.array(blocked_species, dtype=int)
    faces.blocked_faces = np.array(blocked_faces, dtype=int)
    # the dipoles of each face: the step of psi/kBT across the left contact
    # (semiconductor minus metal) and across the right face (outside minus
    # semiconductor) per unit sheet density
    faces.s_left = np.array(s_left, dtype=bool)
    faces.s_dipole_left = np.where(faces.s_left, faces.s_dipole, 0.0)
    faces.s_dipole_right = np.where(faces.s_left, 0.0, faces.s_dipole)
    faces.has_dipole = bool(np.any(faces.s_dipole_left != 0))
    faces.has_dipole_right = bool(np.any(faces.s_dipole_right != 0))
    faces.has_metal_carriers = bool(np.any(faces.t_kind == METAL_CARRIER))
    return faces


def dipole_step(faces, n_sheet, dn_dz_sheet, side=LEFT):
    """Potential step (units of kBT/q) of the dipole sheet species across the
    left contact (psi of the semiconductor minus that of the metal) or across
    the right face (side 'right': psi outside minus psi of the semiconductor),
    and its derivatives with respect to their unknowns z."""
    if faces is None:
        return 0.0, np.zeros(0)
    s = faces.s_dipole_left if side == LEFT else faces.s_dipole_right
    if not np.any(s != 0):
        return 0.0, np.zeros(faces.n_sheet)
    return float(s @ n_sheet), s * dn_dz_sheet


def face_terms(faces, n_sheet, dn_dz_sheet, phi, c, dc_dw, lnc, dlnc_dw, delta, ddelta, kT, Ns, J, nv,
               need_jacobian, band_shift=None):
    """Net rates of the interface reactions at the current iterate.

    band_shift (Ns x J, or None): dg/kBT - d ln N of the band profile
    (pykroger.d3rp.layer_bands.node_shift), added to eta0 of the bulk terms.

    Returns a Struct: production (n_sheet), gross (n_sheet, for row scaling),
    species_loss (Ns x J, added to the bulk balances), species_gross (Ns x J),
    crossing (Ns x J-1: what the reactions of an interface between layers
    deliver to the node behind its boundary, per area, as a flux across the
    mesh face of the boundary; for the fluxes and currents of the results),
    rate (per reaction), forward, backward; with need_jacobian the triplets
    (rows, cols in the local numbering: 'sheet' u, 'node' (j, variable v),
    values) as three lists of (kind, row, col_kind, col_a, col_b, value)."""
    R = faces.r_lnkf.size
    nS = faces.n_sheet
    out = Struct(production=np.zeros(nS), gross=np.zeros(nS), species_loss=np.zeros((Ns, J)),
                 species_gross=np.zeros((Ns, J)), crossing=np.zeros((Ns, J - 1)), rate=np.zeros(R),
                 forward=np.zeros(R), backward=np.zeros(R), jac=None)
    if R == 0:
        return out
    tr = faces.t_reaction
    kind = faces.t_kind
    index = faces.t_index
    nu = faces.t_nu
    side = faces.t_side
    node = faces.t_node
    # activity (log) of every term and the eta0 with its electrostatic and degeneracy parts
    ln_a = np.zeros(tr.size)
    eta0 = faces.t_eta0 + faces.t_charge * kT * phi[node]
    is_face = kind == FACE
    is_sheet = kind == SHEET
    is_empty = kind == EMPTY
    ln_a[is_face] = lnc[index[is_face], node[is_face]]
    eta0[is_face] += kT * delta[index[is_face], node[is_face]]
    if band_shift is not None:
        eta0[is_face] += kT * band_shift[index[is_face], node[is_face]]
    ln_a[is_sheet] = np.log(np.maximum(n_sheet[index[is_sheet]], TINY))
    empty = np.zeros(faces.site_density.size)
    if faces.site_density.size:
        occupied = np.zeros(faces.site_density.size)
        np.add.at(occupied, faces.s_site, n_sheet)
        empty = np.maximum(faces.site_density - occupied, 0)
    ln_a[is_empty] = np.log(np.maximum(empty[index[is_empty]], TINY))
    reac = side < 0
    lnf = faces.r_lnkf.copy()
    np.add.at(lnf, tr[reac], nu[reac] * ln_a[reac])
    dG = np.zeros(R)
    np.add.at(dG, tr, side * nu * eta0)
    lnb = faces.r_lnkf + dG / kT
    np.add.at(lnb, tr[~reac], nu[~reac] * ln_a[~reac])
    forward = np.exp(np.minimum(lnf, 690))
    backward = np.where(faces.r_irreversible, 0.0, np.exp(np.minimum(lnb, 690)))
    rate = forward - backward
    out.rate = rate
    out.forward = forward
    out.backward = backward
    gross_r = forward + backward
    # production of every term: +nu R for products, -nu R for reactants
    change = side * nu * rate[tr]
    turnover = nu * gross_r[tr]
    np.add.at(out.production, index[is_sheet], change[is_sheet])
    np.add.at(out.gross, index[is_sheet], turnover[is_sheet])
    np.add.at(out.species_loss, (index[is_face], node[is_face]), -change[is_face])
    np.add.at(out.species_gross, (index[is_face], node[is_face]), turnover[is_face])
    behind = is_face & (node > faces.r_node[tr])
    np.add.at(out.crossing, (index[behind], node[behind] - 1), change[behind])
    # occupants of a site in reactions with its empty sites
    if np.any(is_empty):
        for t in np.flatnonzero(is_empty):
            members = np.flatnonzero(faces.s_site == index[t])
            out.gross[members] += turnover[t]
    if not need_jacobian:
        return out

    # derivatives of forward and backward w.r.t. the unknowns: dE/d(ln a_t) = nu_t E
    # (forward: reactant terms; backward: product terms), and the electrostatic
    # and degeneracy parts of eta0 in the backward rate
    jac = []    # (row_kind, row_a, row_b, col_kind, col_a, col_b, value); kinds 'sheet', 'node'
    reverse = ~faces.r_irreversible

    def rows_of_reaction(r, factor):
        """(row_kind, row_a, row_b, coefficient) of every unknown whose residual
        holds this reaction's rate with weight factor: sheet rows get -change
        (F = ... - production), bulk rows get the loss."""
        out_rows = []
        for t in np.flatnonzero(tr == r):
            if kind[t] == SHEET:
                out_rows.append(('sheet', index[t], 0, -side[t] * nu[t] * factor))
            elif kind[t] == FACE:
                out_rows.append(('node', node[t], 1 + index[t], -side[t] * nu[t] * factor))
        return out_rows

    for r in range(R):
        targets = rows_of_reaction(r, 1.0)
        if not targets:
            continue
        derivs = []   # (col_kind, col_a, col_b, d rate)
        for t in np.flatnonzero(tr == r):
            j = node[t]
            if side[t] < 0:
                d_forward = nu[t] * forward[r]
                d_backward = 0.0
            else:
                d_forward = 0.0
                d_backward = nu[t] * backward[r] if reverse[r] else 0.0
            if kind[t] == FACE:
                s = index[t]
                # d ln a/dw = dlnc/dw; the backward rate also holds +-nu delta (eta0)
                d_rate = (d_forward - d_backward) * dlnc_dw[s, j]
                if reverse[r]:
                    d_rate -= backward[r] * side[t] * nu[t] * ddelta[s, j] * dlnc_dw[s, j]
                derivs.append(('node', j, 1 + s, d_rate))
            elif kind[t] == SHEET:
                u = index[t]
                a = max(n_sheet[u], TINY)
                derivs.append(('sheet', u, 0, (d_forward - d_backward) * dn_dz_sheet[u] / a))
            elif kind[t] == EMPTY:
                a = max(empty[index[t]], TINY)
                for u in np.flatnonzero(faces.s_site == index[t]):
                    derivs.append(('sheet', u, 0, -(d_forward - d_backward) * dn_dz_sheet[u] / a))
        # the electrostatic part of eta0 in the backward rate: d(lnb)/d phi_j =
        # sum side nu q over the terms at node j
        if reverse[r]:
            members = np.flatnonzero(tr == r)
            for j in np.unique(node[members]):
                at_j = members[node[members] == j]
                q_sum = np.sum(side[at_j] * nu[at_j] * faces.t_charge[at_j])
                if q_sum != 0:
                    derivs.append(('node', j, 0, -backward[r] * q_sum))
        for row_kind, row_a, row_b, coefficient in targets:
            for col_kind, col_a, col_b, value in derivs:
                jac.append((row_kind, row_a, row_b, col_kind, col_a, col_b, coefficient * value))
    out.jac = jac
    return out


def initial_densities(faces):
    """Sheet densities at the start (cm^-2)."""
    return faces.s_initial.copy()


def face_outputs(faces, n_by_time, rates_by_time):
    """Result fields: sheet densities (n_sheet x nt), net rates of the
    reactions (R x nt), charge of each interface and dipole step."""
    out = Struct()
    out.names = list(faces.names)
    out.sheet_names = list(faces.sheet_names)
    out.reaction_names = list(faces.r_names)
    out.sheet_density_cm2 = np.asarray(n_by_time, dtype=float)
    out.reaction_rate_cm2_s = np.asarray(rates_by_time, dtype=float)
    out.sheet_charge_e = faces.s_charge.copy()
    return out
