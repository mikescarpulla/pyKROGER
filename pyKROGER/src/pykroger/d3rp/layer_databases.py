"""A defect database and a reaction database for each layer of a 1D wafer.

Each layer of conditions.layers may name its own databases with the fields
``defect_database`` and ``reaction_database`` (names: keys of a set of
databases, the file names in a problem file); a layer that leaves a field
out uses the problem's database.  The databases are passed to D3RP1D_TD in
place of one defect database and one reaction database, as a set
(:func:`layer_database_set`, format 'KROGER layer databases 1'):

    defects = layer_database_set({'': ga2o3_defects, 'AlGaO.json': algao_defects},
                                 {'': ga2o3_rxns, 'AlGaO_rxns.json': algao_rxns})

The set keeps the names and the databases in lists (defect_names,
defect_databases, reaction_names, reaction_databases), as in MATLAB, so that
it saves to JSON the same way in both versions.

How the layers share one model:

* The species are the union by name over the layers' defect databases: the
  database of the reference layer (the last semiconductor layer, at the back
  face) first, then the defects that only other layers have.  A defect in
  several databases must have the same charge states in each.  Every
  database must have the same elements, in the same order: the element
  chemical potentials are common to the wafer.
* Where a layer's database gives a species another formation energy,
  degeneracy or site prefactor, the difference goes into the position-
  dependent shifts of the model (shift_g, shift_lnN, d3rp.layer_bands), so
  detailed balance holds at every node with each layer's own values.  Each
  database's formation energies are referenced to its own material's
  valence-band maximum.
* A species that a layer's database does not have is absent there: its
  concentration is held at zero at the nodes of that layer and no flux of it
  crosses a face that touches such a node (as an insulator layer holds no
  species, d3rp.layers).
* A species whose diffusion differs between layers diffuses with each
  layer's diffusion coefficient; a face between two nodes with different
  values uses their harmonic mean.
* The reactions are the union by name over the layers' reaction databases,
  each active only at the nodes of the layers whose reaction database lists
  it and where all of its species are present.  A reaction in several
  databases must have the same parameters in each.
* Each layer's bulk state (the start of a layered run) is computed with its
  own databases.

The carrier, lattice and site fields are those of the run conditions in
every layer (d3rp.material_files).  Contacts and interfaces between layers
keep the problem's conditions.  Off when no layer names a database: then
every run is exactly as before.  MATLAB: D3RP/D3RP_layer_database_*.m.
"""

import copy

import numpy as np

from ..defects_db import defects_db_select
from ..kinetics.rxns import rxns_load
from ..kinetics.species import kinetic_species
from ..struct import Struct
from .layers import layers

LAYER_DATABASES_FORMAT = 'KROGER layer databases 1'
LAYER_DATABASE_FIELDS = ('defect_database', 'reaction_database')
# the parameters a reaction listed in several databases must share
_RXN_PARAMETER_FIELDS = ('rate_type', 'E_activation', 'k0', 'sigma', 'capture_radius', 'coulomb_flag', 'kb_mode',
                         'kb_k0', 'delta_G', 'open_rxns', 'frozen_rxns')


def _get(layer, name):
    value = layer.get(name) if isinstance(layer, dict) else getattr(layer, name, None)
    if value is None or (isinstance(value, str) and value == ''):
        return None
    return value


def layers_name_databases(conditions):
    """True when a layer of conditions.layers names a defect or reaction
    database, itself or through its material."""
    source = conditions.get('layers') if isinstance(conditions, dict) else None
    if not source:
        return False
    defect_names, rxns_names = layer_database_names(conditions)
    return any(defect_names) or any(rxns_names)


def layer_database_names(conditions):
    """(defect database names, reaction database names) of the layers, one per
    layer: the name a layer gives, else the name its material gives
    (conditions.layer_material_databases, d3rp.material_files), else ''
    (the problem's database)."""
    source = conditions.layers
    from_materials = conditions.get('layer_material_databases') or [['', '']] * len(source)
    defect_names = [str(_get(layer, 'defect_database') or from_materials[k][0] or '')
                    for k, layer in enumerate(source)]
    rxns_names = [str(_get(layer, 'reaction_database') or from_materials[k][1] or '')
                  for k, layer in enumerate(source)]
    return defect_names, rxns_names


def layer_database_set(defects, rxns):
    """The set of databases the layers name: defects and rxns are dicts
    {name: database}; the name '' is the problem's database, used by every
    layer that names none."""
    return Struct(format=LAYER_DATABASES_FORMAT, defect_names=[str(n) for n in defects],
                  defect_databases=list(defects.values()), reaction_names=[str(n) for n in rxns],
                  reaction_databases=list(rxns.values()))


def set_defects(database_set):
    """{name: defect database} of a set of layer databases."""
    return dict(zip([str(n) for n in database_set.defect_names], database_set.defect_databases))


def set_rxns(database_set):
    """{name: reaction database} of a set of layer databases."""
    return dict(zip([str(n) for n in database_set.reaction_names], database_set.reaction_databases))


def is_layer_database_set(value):
    """True for a set of layer databases (layer_database_set)."""
    return isinstance(value, dict) and value.get('format', '') == LAYER_DATABASES_FORMAT


def reference_layer(conditions):
    """0-based index of the reference layer: the last layer that is not an insulator."""
    layer_info = layers(conditions)
    semiconductor = np.flatnonzero(~np.asarray(layer_info.insulator, dtype=bool))
    return int(semiconductor[-1]) if semiconductor.size else layer_info.count - 1


def _check_same_elements(reference, other, name):
    if list(other.element_names) != list(reference.element_names):
        raise ValueError(f'layer databases: the defect database {name or "of the problem"} has the elements '
                         f'{list(other.element_names)}, not {list(reference.element_names)}: every layer database '
                         'needs the same elements, in the same order (the element chemical potentials are common)')


def union_defects(databases, order):
    """The union by defect name of the defect databases (a dict {name: db}),
    in the order of the names in order (the reference first): each database's
    defects that the ones before do not have."""
    union = databases[order[0]]
    for name in order[1:]:
        db = databases[name]
        _check_same_elements(union, db, name)
        known = list(union.defect_names)
        new = []
        for k, defect in enumerate(db.defect_names):
            if defect in known:
                i = known.index(defect)
                mine = list(union.cs_names)[int(union.cs_indices_lo[i]):int(union.cs_indices_hi[i]) + 1]
                theirs = list(db.cs_names)[int(db.cs_indices_lo[k]):int(db.cs_indices_hi[k]) + 1]
                if mine != theirs:
                    raise ValueError(f'layer databases: the defect {defect} has the charge states {theirs} in '
                                     f'{name or "the problem database"} and {mine} in another layer database; a defect '
                                     'needs the same charge states in each database')
            else:
                new.append(defect)
        if new:
            union = _concatenate_defects(union, defects_db_select(db, new))
    return union


def _concatenate_defects(a, b):
    """Database a followed by the defects of database b (the same elements)."""
    ncs_a, ncs_b = int(a.num_cs), int(b.num_cs)
    nd_a, nd_b = int(a.num_defects), int(b.num_defects)
    out = a.copy()
    for field, value in dict.items(a):
        if field in ('cs_indices_lo', 'cs_indices_hi', 'cs_ID', 'num_cs', 'num_defects', 'defect_num_cs_per'):
            continue
        other = b.get(field, None)
        per_defect = field.startswith('defect')
        length_a, length_b = (nd_a, nd_b) if per_defect else (ncs_a, ncs_b)
        if isinstance(value, np.ndarray) and value.ndim >= 1 and value.shape[0] == length_a:
            if other is None:
                raise ValueError(f'layer databases: the field {field} is missing from a defect database')
            out[field] = np.concatenate([value, np.asarray(other, dtype=value.dtype).reshape((length_b,) + value.shape[1:])])
        elif isinstance(value, list) and len(value) == length_a:
            if other is None:
                raise ValueError(f'layer databases: the field {field} is missing from a defect database')
            out[field] = list(value) + list(other)
    counts = np.concatenate([np.asarray(a.defect_num_cs_per, dtype=int).ravel(),
                             np.asarray(b.defect_num_cs_per, dtype=int).ravel()])
    out.cs_indices_lo = np.cumsum(np.concatenate([[0], counts[:-1]])).astype(int)
    out.cs_indices_hi = out.cs_indices_lo + counts - 1
    out.defect_num_cs_per = counts
    out.num_defects = nd_a + nd_b
    out.num_cs = ncs_a + ncs_b
    out.cs_ID = np.repeat(np.arange(nd_a + nd_b), counts)
    return out


def _reaction_values(rxns, r):
    """The parameters of reaction r (for the comparison of two databases)."""
    values = []
    for field in _RXN_PARAMETER_FIELDS:
        if field in rxns:
            value = rxns[field]
            item = value[r] if np.ndim(value) >= 1 and not isinstance(value, str) else value
            values.append((field, item))
    sides = tuple(tuple(sorted((n, float(s)) for n, s in zip(names, stoich) if n))
                  for names, stoich in ((rxns.reactant_names[r], np.atleast_2d(rxns.r_stoich)[r]),
                                        (rxns.product_names[r], np.atleast_2d(rxns.p_stoich)[r])))
    return values, sides


def _same_value(a, b):
    if isinstance(a, str) or isinstance(b, str):
        return str(a) == str(b)
    a = float(a)
    b = float(b)
    return a == b or (np.isnan(a) and np.isnan(b))


def union_rxns(loaded, order):
    """The union by reaction name of reaction databases loaded against the
    union defect database (a dict {name: rxns}), in the order of order."""
    union = loaded[order[0]]
    for name in order[1:]:
        rxns = loaded[name]
        known = list(union.rxn_names)
        keep = []
        for r, label in enumerate(rxns.rxn_names):
            if label in known:
                i = known.index(label)
                mine_values, mine_sides = _reaction_values(union, i)
                their_values, their_sides = _reaction_values(rxns, r)
                same = mine_sides == their_sides and len(mine_values) == len(their_values) and all(
                    f1 == f2 and _same_value(v1, v2) for (f1, v1), (f2, v2) in zip(mine_values, their_values))
                if not same:
                    raise ValueError(f'layer databases: the reaction {label} differs between {name or "the problem"} '
                                     'and another layer reaction database; a reaction in several databases needs the '
                                     'same species and parameters in each (give it another name in one of them)')
            else:
                keep.append(r)
        if keep:
            union = _concatenate_rxns(union, rxns, keep)
    return union


def _concatenate_rxns(a, b, rows):
    """The reactions of a followed by the reactions rows of b."""
    na, nb = int(a.num_rxns), int(b.num_rxns)
    out = Struct(a)
    for field, value in dict.items(a):
        if field == 'num_rxns':
            continue
        other = b.get(field, None)
        if isinstance(value, list) and len(value) == na:
            picked = [other[r] for r in rows]
            if value and isinstance(value[0], list):
                width = max(len(value[0]), len(picked[0]) if picked else 0)
                value = [list(row) + [''] * (width - len(row)) for row in value]
                picked = [list(row) + [''] * (width - len(row)) for row in picked]
            out[field] = list(value) + picked
        elif isinstance(value, np.ndarray) and value.ndim >= 1 and value.shape[0] == na and other is not None:
            other = np.asarray(other)
            if value.ndim == 2:
                picked = np.atleast_2d(other)[rows]
                width = max(value.shape[1], picked.shape[1])
                fill = 0
                if np.issubdtype(value.dtype, np.integer):
                    from ..io import EMPTY_CODE
                    fill = EMPTY_CODE if field in ('reactants', 'products') else 0
                value = np.pad(value, ((0, 0), (0, width - value.shape[1])), constant_values=fill)
                picked = np.pad(picked, ((0, 0), (0, width - picked.shape[1])), constant_values=fill)
                out[field] = np.vstack([value, picked.astype(value.dtype)])
            else:
                out[field] = np.concatenate([value, np.atleast_1d(other)[rows].astype(value.dtype)])
    out.num_rxns = na + len(rows)
    _ = nb
    return out


def resolve_layer_databases(conditions, defects, rxns):
    """(defects, rxns, layer_databases) for a run: with a set of layer
    databases (layer_database_set), the union defect database, the union
    reaction database (loaded against it) and a Struct of what each layer
    uses; otherwise the databases as given and None.

    layer_databases holds names (the defect and reaction database of each
    layer), defects and rxns (each database by name, the reactions loaded
    against its own defect database, for the bulk state of each layer),
    cs_names (the species of each defect database) and rxn_names (the
    reactions of each reaction database)."""
    if not is_layer_database_set(defects):
        if layers_name_databases(conditions):
            raise ValueError('the layers name their own databases (conditions.layers defect_database, '
                             'reaction_database): pass the set of databases they name (layer_database_set) as '
                             'the defects and the rxns')
        return defects, rxns, None
    if conditions.get('layers') is None or len(conditions.layers) == 0:
        raise ValueError('layer databases need conditions.layers')
    all_defects = set_defects(defects)
    all_rxns = set_rxns(rxns if is_layer_database_set(rxns) else defects)
    defect_names, rxns_names = layer_database_names(conditions)
    for name in defect_names:
        if name not in all_defects:
            raise ValueError(f'layer databases: the defect database {name or "of the problem"} named by a layer is not '
                             'in the set of databases')
    for name in rxns_names:
        if name not in all_rxns:
            raise ValueError(f'layer databases: the reaction database {name or "of the problem"} named by a layer is '
                             'not in the set of databases')
    reference = reference_layer(conditions)
    defect_order = [defect_names[reference]] + [n for k, n in enumerate(defect_names) if k != reference]
    defect_order = list(dict.fromkeys(defect_order))
    union = union_defects(all_defects, defect_order)
    rxns_order = list(dict.fromkeys([rxns_names[reference]] + [n for k, n in enumerate(rxns_names) if k != reference]))
    loaded = {name: rxns_load(copy.deepcopy(all_rxns[name]), union, conditions) for name in rxns_order}
    union_r = union_rxns(loaded, rxns_order)
    pairs = sorted(set(zip(defect_names, rxns_names)))
    own_rxns = {pair: rxns_load(copy.deepcopy(all_rxns[pair[1]]), all_defects[pair[0]], conditions)
                for pair in pairs}
    info = Struct(defect_names=defect_names, rxns_names=rxns_names,
                  defects={name: all_defects[name] for name in defect_order}, own_rxns=own_rxns,
                  cs_names={name: list(all_defects[name].cs_names) for name in defect_order},
                  rxn_names={name: set(loaded[name].rxn_names) for name in rxns_order})
    return union, union_r, info


def _species_conditions(conditions, db):
    """The conditions for the species of one layer database: the defect
    selection of the run (conditions.kinetic_defect_list) cut to the defects
    this database has."""
    selection = conditions.get('kinetic_defect_list')
    if selection is None or len(selection) == 0:
        return conditions
    out = Struct(conditions)
    out.kinetic_defect_list = [name for name in selection if name in list(db.defect_names)]
    return out


def layer_species(model, conditions, info, T):
    """Per layer (columns, 0-based layer index) values of the species of the
    model: present (Ns x n, the layer's database has the species), dg and
    dlnN (Ns x n, its g and ln N minus those of the model, 0 where absent),
    D_depth (Ns x n, its diffusion coefficient along the depth) and
    rxn_active (R x n, the layer's reaction database lists the reaction and
    all of its species are present)."""
    n = len(info.defect_names)
    Ns = model.Ns
    names = list(model.names)
    present = np.zeros((Ns, n), dtype=bool)
    dg = np.zeros((Ns, n))
    dlnN = np.zeros((Ns, n))
    D_depth = np.repeat(np.asarray(model.D_depth, dtype=float)[:, None], n, axis=1)
    carriers = np.asarray(model.carrier) >= 0
    present[carriers, :] = True
    species = {}
    for name, db in info.defects.items():
        species[name] = kinetic_species(db, _species_conditions(conditions, db), T)
    for k in range(n):
        sp = species[info.defect_names[k]]
        for i, cs_name in enumerate(sp.names):
            if cs_name not in names:
                continue
            j = names.index(cs_name)
            if carriers[j]:
                continue
            present[j, k] = True
            dg[j, k] = sp.g[i] - model.g[j]
            dlnN[j, k] = sp.lnN[i] - model.lnN[j]
            if model.D_depth[j] != 0:
                D_depth[j, k] = sp.D_depth[i]
    R = model.R
    rxn_active = np.zeros((R, n), dtype=bool)
    labels = list(model.rx.label)
    Mf = model.rx.Mf.toarray() != 0
    Mb = model.rx.Mb.toarray() != 0
    for k in range(n):
        listed = info.rxn_names[info.rxns_names[k]]
        for r in range(R):
            if labels[r] in listed:
                involved = Mf[r] | Mb[r]
                rxn_active[r, k] = bool(np.all(present[involved, k]))
    return Struct(present=present, dg=dg, dlnN=dlnN, D_depth=D_depth, rxn_active=rxn_active)


def node_values(model, node_layer):
    """The per-node arrays of the layer databases (None without them):
    species_absent (Ns x J), shift_g and shift_lnN (Ns x J, the database
    differences), D_depth (Ns x J) and rxn_active (R x J)."""
    values = model.get('layer_species', None)
    if values is None:
        return None
    node_layer = np.asarray(node_layer, dtype=int)
    return Struct(species_absent=~values.present[:, node_layer], shift_g=values.dg[:, node_layer],
                  shift_lnN=values.dlnN[:, node_layer], D_depth=values.D_depth[:, node_layer],
                  rxn_active=values.rxn_active[:, node_layer])


def face_diffusion(D_node):
    """D on the faces (Ns x (J - 1)) from D at the nodes: the harmonic mean
    of the two nodes where they differ, their value where they are equal."""
    left = D_node[:, :-1]
    right = D_node[:, 1:]
    total = left + right
    with np.errstate(divide='ignore', invalid='ignore'):
        mean = np.where(total > 0, 2 * left * right / np.where(total > 0, total, 1.0), 0.0)
    return np.where(left == right, left, mean)
