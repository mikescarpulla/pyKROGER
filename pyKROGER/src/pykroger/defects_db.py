"""Building and editing defect databases.

MATLAB: core/defects_db_load.m, defects_db_new.m, defects_db_add_defect.m,
defects_db_finalize.m, defects_db_insert_intermediates.m,
defects_db_check_vibrational_entropy.m, defects_db_set_vibrational_entropy.m.

Indices are 0-based (cs_indices_lo/hi inclusive, cs_ID);
cs_diffusion_mediator_index uses -1 for "none".
"""

import numpy as np

from .io import load_defects
from .struct import Struct


def defects_db_check_vibrational_entropy(table, label):
    """Checks one table [T (K), dS_vib (kB)] (n x 2, T positive and increasing); None stays None."""
    if table is None:
        return None
    table = np.asarray(table, dtype=float)
    if table.size == 0:
        return None
    if table.ndim != 2 or table.shape[1] != 2:
        raise ValueError(f'{label}: the vibrational entropy table must be n x 2, [T (K), dS_vib (kB)]')
    if not np.all(np.isfinite(table)):
        raise ValueError(f'{label}: the vibrational entropy table must be finite')
    if not (np.all(table[:, 0] > 0) and np.all(np.diff(table[:, 0]) > 0)):
        raise ValueError(f'{label}: the temperatures of the vibrational entropy table must be positive and strictly increasing')
    return table


def defects_db_set_vibrational_entropy(defects, names, tables):
    """Stores tables of formation vibrational entropy vs T (cs_formation_vibrational_entropy).

    names: a chargestate or defect name (all its chargestates), or a list;
    tables: one n x 2 table [T (K), dS_vib (kB)] for all names, or a list
    with one per name; None removes a table.  Returns the database.
    """
    if isinstance(names, str):
        names = [names]
    if tables is None or isinstance(tables, np.ndarray) or (isinstance(tables, list) and tables and np.isscalar(tables[0])):
        tables = [tables] * len(names)
    elif isinstance(tables, list) and len(tables) and isinstance(tables[0], (list, tuple)) and len(names) == 1 and \
            np.asarray(tables).ndim == 2:
        tables = [np.asarray(tables)]
    if len(tables) != len(names):
        raise ValueError('defects_db_set_vibrational_entropy: give one table, or one table per name')
    if 'cs_formation_vibrational_entropy' not in defects:
        defects.cs_formation_vibrational_entropy = [None] * int(defects.num_cs)
    else:
        defects.cs_formation_vibrational_entropy = list(defects.cs_formation_vibrational_entropy)
    cs_names = list(defects.cs_names)
    defect_names = list(defects.defect_names)
    for name, table in zip(names, tables):
        if name in cs_names:
            indices = [cs_names.index(name)]
        elif name in defect_names:
            d = defect_names.index(name)
            indices = range(int(defects.cs_indices_lo[d]), int(defects.cs_indices_hi[d]) + 1)
        else:
            raise ValueError(f'defects_db_set_vibrational_entropy: {name} is neither a chargestate nor a defect of the database')
        checked = defects_db_check_vibrational_entropy(table, name)
        for j in indices:
            defects.cs_formation_vibrational_entropy[j] = checked
    return defects


def _get(d, names, default=None):
    for name in names:
        if name in d:
            return d[name]
    return default


def _column(value, n, default):
    if value is None or np.size(value) == 0:
        return np.full(n, float(default))
    return np.asarray(value, dtype=float).ravel()


def defects_db_load(source):
    """Loads a defect database (file name or Struct) with the current field names only.

    Older names (cs_dHo, cs_charge, chargestate_names, ...) and the earlier
    kinetic names are accepted; kinetic fields are created with defaults if
    missing (cs_Do 1e-3, cs_Emigration 1.5, isotropic diffusion tensors, no
    vibrational tables, no mediators, defect_is_complex False, ...).
    """
    d = load_defects(source) if isinstance(source, str) else source
    out = Struct()
    out.cs_names = list(_get(d, ['cs_names', 'chargestate_names', 'chargestatenames']))
    out.defect_names = list(_get(d, ['defect_names', 'defectnames']))
    out.element_names = list(_get(d, ['element_names', 'elementnames']))
    if 'mu_names' in d:
        out.mu_names = list(d.mu_names)
    if 'mu_names_with_units' in d:
        out.mu_names_with_units = list(d.mu_names_with_units)
    out.cs_q = np.asarray(_get(d, ['cs_q', 'cs_charge', 'charge']), dtype=float).ravel()
    out.cs_Eform = np.asarray(_get(d, ['cs_Eform', 'cs_dHo', 'dHo']), dtype=float).ravel()
    out.cs_dm = np.atleast_2d(np.asarray(_get(d, ['cs_dm', 'dm']), dtype=float))
    out.cs_num_each_site = np.atleast_2d(np.asarray(_get(d, ['cs_num_each_site', 'cs_num_sites_used', 'sites']), dtype=float))
    ncs = out.cs_q.size
    ndef = len(out.defect_names)
    out.num_cs = ncs
    out.num_defects = ndef
    out.num_elements = out.cs_dm.shape[1]
    out.cs_indices_lo = np.asarray(_get(d, ['cs_indices_lo', 'defects_cs_lo', 'defect_cs_lo']), dtype=int).ravel()
    out.cs_indices_hi = np.asarray(_get(d, ['cs_indices_hi', 'defects_cs_hi', 'defect_cs_hi']), dtype=int).ravel()
    cs_ID = np.zeros(ncs, dtype=int)
    for k in range(ndef):
        cs_ID[out.cs_indices_lo[k]:out.cs_indices_hi[k] + 1] = k
    out.cs_ID = cs_ID
    out.cs_degen_factor_elec = _column(_get(d, ['cs_degen_factor_elec']), ncs, 1)
    out.cs_degen_factor_config = _column(_get(d, ['cs_degen_factor_config']), ncs, 1)
    out.cs_site_prefactor = _column(_get(d, ['cs_site_prefactor']), ncs, 1.91e22)
    prefactor = _get(d, ['cs_tot_prefactor', 'cs_prefactor', 'pre'])
    if prefactor is None:
        prefactor = out.cs_degen_factor_elec * out.cs_degen_factor_config * out.cs_site_prefactor
    out.cs_tot_prefactor = np.asarray(prefactor, dtype=float).ravel()

    def expand(value, default):
        if value is None or np.size(value) == 0:
            return np.full(ncs, float(default))
        value = np.asarray(value, dtype=float).ravel()
        if value.size == ncs:
            return value
        if value.size == ndef:
            return value[cs_ID]
        raise ValueError('diffusion parameters must have one entry per chargestate or per defect')

    out.cs_Do = expand(_get(d, ['cs_Do', 'cs_D_Doo']), 1e-3)
    out.cs_Emigration = expand(_get(d, ['cs_Emigration', 'cs_D_Emig']), 1.5)
    directions = _get(d, ['cs_D_reference_direction'])
    out.cs_D_reference_direction = list(directions) if directions is not None and len(directions) else [''] * ncs
    prefactor = _get(d, ['cs_D_axes_prefactor'])
    out.cs_D_axes_prefactor = np.atleast_2d(np.asarray(prefactor, dtype=float)) if prefactor is not None and np.size(prefactor) else np.ones((ncs, 3))
    Eact = _get(d, ['cs_D_axes_Eact'])
    out.cs_D_axes_Eact = np.atleast_2d(np.asarray(Eact, dtype=float)) if Eact is not None and np.size(Eact) else np.zeros((ncs, 3))
    tables = _get(d, ['cs_formation_vibrational_entropy'])
    if tables is None or len(tables) == 0:
        tables = [None] * ncs
    if len(tables) != ncs:
        raise ValueError('defects_db_load: cs_formation_vibrational_entropy must have one entry per chargestate')
    out.cs_formation_vibrational_entropy = [defects_db_check_vibrational_entropy(t, out.cs_names[k]) for k, t in enumerate(tables)]
    mediator_names = _get(d, ['cs_diffusion_mediator_name'])
    if mediator_names is not None and len(mediator_names):
        out.cs_diffusion_mediator_name = list(mediator_names)
    else:
        out.cs_diffusion_mediator_name = [''] * ncs
        mediator_index = _get(d, ['cs_diffusion_mediator_index'])
        if mediator_index is not None and np.size(mediator_index):
            for k, m in enumerate(np.asarray(mediator_index, dtype=int).ravel()):
                if m >= 0:
                    out.cs_diffusion_mediator_name[k] = out.cs_names[m]
    out.cs_is_placeholder = _column(_get(d, ['cs_is_placeholder']), ncs, 0).astype(bool)
    out.defect_is_complex = _column(_get(d, ['defect_is_complex']), ndef, 0).astype(bool)
    constituents = _get(d, ['defect_constituents'])
    if constituents is None or len(constituents) == 0:
        constituents = [['', ''] for _ in range(ndef)]
    out.defect_constituents = [list(row) for row in constituents]
    parents = _get(d, ['defect_relax_parent'])
    out.defect_relax_parent = list(parents) if parents is not None and len(parents) else [''] * ndef
    if 'defect_source_names' in d:
        out.defect_source_names = list(d.defect_source_names)
    return out


def defects_db_new(src):
    """Starts an empty defect database that inherits the elements and mu names of src."""
    db = Struct()
    db.element_names = list(src.element_names)
    db.num_elements = len(db.element_names)
    if 'mu_names' in src:
        db.mu_names = list(src.mu_names)
    if 'mu_names_with_units' in src:
        db.mu_names_with_units = list(src.mu_names_with_units)
    db.cs_names = []
    db.cs_source_names = []
    db.cs_q = []
    db.cs_Eform = []
    db.cs_dm = []
    db.cs_num_each_site = []
    db.num_site_types = np.atleast_2d(src.cs_num_each_site).shape[1]
    db.cs_degen_factor_elec = []
    db.cs_degen_factor_config = []
    db.cs_site_prefactor = []
    db.cs_tot_prefactor = []
    db.cs_Do = []
    db.cs_Emigration = []
    db.cs_D_reference_direction = []
    db.cs_D_axes_prefactor = []
    db.cs_D_axes_Eact = []
    db.cs_formation_vibrational_entropy = []
    db.cs_diffusion_mediator_name = []
    db.cs_is_placeholder = []
    db.defect_names = []
    db.defect_source_names = []
    db.cs_indices_lo = []
    db.cs_indices_hi = []
    db.defect_is_complex = []
    db.defect_constituents = []
    db.defect_relax_parent = []
    db.defect_notes = []
    return db


def _charge_suffix(q):
    return '^{0}' if q == 0 else f'^{{{int(q):+d}}}'


def defects_db_add_defect(db, src, new_name, src_name, q_list, opt=None):
    """Appends one defect (the chargestates q_list) copied from the source database src.

    opt (dict) keys as in MATLAB: Eform_offset, ph_q, ph_Eform, degen_elec_q,
    degen_elec_val, D0, Em, D_reference_direction, D_axes_prefactor,
    D_axes_Eact, vibrational_entropy, is_complex, constituents, relax_parent,
    mediator, placeholder_all, note.
    """
    opt = dict(opt or {})
    offset = opt.get('Eform_offset', 0)
    ph_q = list(np.atleast_1d(opt.get('ph_q', [])))
    ph_E = list(np.atleast_1d(opt.get('ph_Eform', [])))
    dg_q = list(np.atleast_1d(opt.get('degen_elec_q', [])))
    dg_v = list(np.atleast_1d(opt.get('degen_elec_val', [])))
    q_list = list(np.atleast_1d(q_list))
    nq = len(q_list)
    D0 = np.broadcast_to(np.atleast_1d(np.asarray(opt.get('D0', 1e-3), dtype=float)), (nq,)) if np.size(opt.get('D0', 1e-3)) == 1 else np.asarray(opt['D0'], dtype=float)
    Em = np.broadcast_to(np.atleast_1d(np.asarray(opt.get('Em', 1.5), dtype=float)), (nq,)) if np.size(opt.get('Em', 1.5)) == 1 else np.asarray(opt['Em'], dtype=float)
    direction = opt.get('D_reference_direction', '')
    axes_prefactor = np.atleast_2d(np.asarray(opt.get('D_axes_prefactor', [1, 1, 1]), dtype=float))
    axes_Eact = np.atleast_2d(np.asarray(opt.get('D_axes_Eact', [0, 0, 0]), dtype=float))
    if axes_prefactor.shape[0] == 1:
        axes_prefactor = np.repeat(axes_prefactor, nq, axis=0)
    if axes_Eact.shape[0] == 1:
        axes_Eact = np.repeat(axes_Eact, nq, axis=0)
    vibrational = opt.get('vibrational_entropy')
    if not isinstance(vibrational, (list, tuple)):
        vibrational = [vibrational] * nq
    if len(vibrational) != nq:
        raise ValueError(f'defects_db_add_defect: vibrational_entropy of {new_name} needs one table per charge state')
    if np.any(axes_prefactor <= 0):
        raise ValueError(f'defects_db_add_defect: D_axes_prefactor of {new_name} must be positive')
    source_names = list(src.defect_names)
    if src_name not in source_names:
        raise ValueError(f'defects_db_add_defect: {src_name} not found in source database')
    isrc = source_names.index(src_name)
    cs_src = np.arange(int(src.cs_indices_lo[isrc]), int(src.cs_indices_hi[isrc]) + 1)
    ref_cs = int(cs_src[0])
    lo = len(db.cs_q)
    src_q = np.asarray(src.cs_q)
    for kq, q in enumerate(q_list):
        matches = cs_src[src_q[cs_src] == q]
        if q in ph_q:
            E = ph_E[ph_q.index(q)]
            placeholder = True
            kcopy = ref_cs
            copied_name = 'placeholder'
        elif matches.size:
            kcopy = int(matches[0])
            E = src.cs_Eform[kcopy] + offset
            placeholder = (offset != 0) or bool(opt.get('placeholder_all', False))
            copied_name = src.cs_names[kcopy]
        else:
            raise ValueError(f'defects_db_add_defect: charge {q} of {new_name} is neither in the source nor given as a placeholder')
        ge = src.cs_degen_factor_elec[kcopy]
        gc = src.cs_degen_factor_config[kcopy]
        site = src.cs_site_prefactor[kcopy]
        if q in dg_q:
            ge = dg_v[dg_q.index(q)]
        name = new_name + _charge_suffix(q)
        db.cs_names.append(name)
        db.cs_source_names.append(copied_name)
        db.cs_q.append(float(q))
        db.cs_Eform.append(float(E))
        db.cs_dm.append(np.asarray(src.cs_dm)[kcopy].copy())
        db.cs_num_each_site.append(np.asarray(src.cs_num_each_site)[kcopy].copy())
        db.cs_degen_factor_elec.append(float(ge))
        db.cs_degen_factor_config.append(float(gc))
        db.cs_site_prefactor.append(float(site))
        db.cs_tot_prefactor.append(float(ge * gc * site))
        db.cs_Do.append(float(D0[kq]))
        db.cs_Emigration.append(float(Em[kq]))
        db.cs_D_reference_direction.append(direction)
        db.cs_D_axes_prefactor.append(axes_prefactor[kq].copy())
        db.cs_D_axes_Eact.append(axes_Eact[kq].copy())
        db.cs_formation_vibrational_entropy.append(defects_db_check_vibrational_entropy(vibrational[kq], name))
        db.cs_diffusion_mediator_name.append(opt.get('mediator', ''))
        db.cs_is_placeholder.append(bool(placeholder))
    db.defect_names.append(new_name)
    db.defect_source_names.append(src_name)
    db.cs_indices_lo.append(lo)
    db.cs_indices_hi.append(len(db.cs_q) - 1)
    db.defect_is_complex.append(bool(opt.get('is_complex', False)))
    db.defect_constituents.append(list(opt.get('constituents', ['', ''])))
    db.defect_relax_parent.append(opt.get('relax_parent', ''))
    db.defect_notes.append(opt.get('note', ''))
    return db


def defects_db_finalize(db):
    """Counts and index fields of a database built with defects_db_new/add_defect (arrays)."""
    num_sites = db.pop('num_site_types', None)
    for field in ('cs_q', 'cs_Eform', 'cs_degen_factor_elec', 'cs_degen_factor_config', 'cs_site_prefactor',
                  'cs_tot_prefactor', 'cs_Do', 'cs_Emigration'):
        db[field] = np.asarray(db[field], dtype=float)
    db.cs_dm = np.asarray(db.cs_dm, dtype=float).reshape(-1, db.num_elements)
    db.cs_num_each_site = np.asarray(db.cs_num_each_site, dtype=float).reshape(len(db.cs_q), -1) if len(db.cs_q) else \
        np.zeros((0, num_sites or 0))
    db.cs_D_axes_prefactor = np.asarray(db.cs_D_axes_prefactor, dtype=float).reshape(-1, 3)
    db.cs_D_axes_Eact = np.asarray(db.cs_D_axes_Eact, dtype=float).reshape(-1, 3)
    db.cs_is_placeholder = np.asarray(db.cs_is_placeholder, dtype=bool)
    db.cs_indices_lo = np.asarray(db.cs_indices_lo, dtype=int)
    db.cs_indices_hi = np.asarray(db.cs_indices_hi, dtype=int)
    db.defect_is_complex = np.asarray(db.defect_is_complex, dtype=bool)
    db.num_cs = int(db.cs_q.size)
    db.num_defects = len(db.defect_names)
    db.num_elements = len(db.element_names)
    db.defect_num_cs_per = db.cs_indices_hi - db.cs_indices_lo + 1
    db.cs_ID = np.zeros(db.num_cs, dtype=int)
    for k in range(db.num_defects):
        db.cs_ID[db.cs_indices_lo[k]:db.cs_indices_hi[k] + 1] = k
    return db


def _rename_charge(name, q):
    qs = '0' if q == 0 else f'{int(q):+d}'
    k = name.rfind('^{')
    if k < 0:
        return name + '^{' + qs + '}'
    e = name.find('}', k)
    if e < 0:
        return name[:k + 2] + qs + '}'
    return name[:k + 2] + qs + name[e:]


_NOT_PER_CS = {'cs_indices_lo', 'cs_indices_hi', 'element_names', 'elementnames', 'mu_names', 'mu_names_with_units',
               'num_sites'}


def defects_db_insert_intermediates(defects, defect_list, U, degen_elec=2):
    """Inserts the missing intermediate chargestates of negative-U centers.

    For a gap qa > qb (energies Ea, Eb at EF = 0, m = qa - qb >= 2) the
    intermediates q = qa - j get E = Ea + (j/m)(Eb - Ea) - U/2, electronic
    degeneracy degen_elec, cs_is_placeholder = True; every per-chargestate
    field gets a row copied from the higher-charge neighbour.
    defect_list: list of defect names or 'all'; U scalar or one per name.
    """
    for field in ('cs_names', 'cs_q', 'cs_Eform', 'cs_indices_lo', 'cs_indices_hi', 'defect_names'):
        if field not in defects:
            raise ValueError(f'defects_db_insert_intermediates: field {field} is missing - convert the database to the current names first')
    cs_q = np.asarray(defects.cs_q, dtype=float)
    cs_E = np.asarray(defects.cs_Eform, dtype=float)
    ncs = cs_q.size
    names = list(defects.defect_names)
    ndef = len(names)
    U = np.atleast_1d(np.asarray(U, dtype=float))
    Uv = np.zeros(ndef)
    if isinstance(defect_list, str) and defect_list == 'all':
        selected = set(range(ndef))
        Uv[:] = U[0]
    else:
        selected = set()
        for k, name in enumerate(defect_list):
            if name not in names:
                raise ValueError(f'defects_db_insert_intermediates: defect {name} is not in the database')
            f = names.index(name)
            selected.add(f)
            Uv[f] = U[0] if U.size == 1 else U[k]
    if np.any(Uv[list(selected)] >= 0):
        import warnings
        warnings.warn('defects_db_insert_intermediates: U >= 0 makes the inserted intermediate stable somewhere in the gap; '
                      'a negative-U center needs U < 0')
    src, new_q, new_E, is_new = [], [], [], []
    lo = np.asarray(defects.cs_indices_lo, dtype=int)
    hi = np.asarray(defects.cs_indices_hi, dtype=int)
    new_lo = np.zeros(ndef, dtype=int)
    new_hi = np.zeros(ndef, dtype=int)
    for d in range(ndef):
        idx = np.arange(lo[d], hi[d] + 1)
        qd = cs_q[idx]
        Ed = cs_E[idx]
        new_lo[d] = len(src)
        for m, i in enumerate(idx):
            src.append(i)
            new_q.append(cs_q[i])
            new_E.append(cs_E[i])
            is_new.append(False)
            if d not in selected:
                continue
            lower = qd[qd < qd[m]]
            if lower.size == 0:
                continue
            qb = lower.max()
            gap = int(round(qd[m] - qb))
            if gap < 2:
                continue
            Eb = Ed[np.flatnonzero(qd == qb)[0]]
            for j in range(1, gap):
                src.append(i)
                new_q.append(qd[m] - j)
                new_E.append(Ed[m] + (j / gap) * (Eb - Ed[m]) - Uv[d] / 2)
                is_new.append(True)
        new_hi[d] = len(src) - 1
    src = np.array(src, dtype=int)
    is_new = np.array(is_new, dtype=bool)
    nnew = src.size
    old_to_new = -np.ones(ncs, dtype=int)
    old_to_new[src[~is_new]] = np.flatnonzero(~is_new)
    out = defects.copy()
    for field, value in dict.items(defects):
        if field.startswith('defect') or field in _NOT_PER_CS:
            continue
        if isinstance(value, np.ndarray) and value.ndim >= 1 and value.shape[0] == ncs and ncs > 1:
            out[field] = value[src].copy()
        elif isinstance(value, list) and len(value) == ncs and ncs > 1:
            out[field] = [value[i] for i in src]
    out.cs_names = list(out.cs_names)
    for r in np.flatnonzero(is_new):
        out.cs_names[r] = _rename_charge(defects.cs_names[src[r]], new_q[r])
    out.cs_q = np.asarray(out.cs_q, dtype=float).copy()
    out.cs_Eform = np.asarray(out.cs_Eform, dtype=float).copy()
    out.cs_q[is_new] = np.array(new_q)[is_new]
    out.cs_Eform[is_new] = np.array(new_E)[is_new]
    if 'cs_degen_factor_elec' in out:
        out.cs_degen_factor_elec = np.asarray(out.cs_degen_factor_elec, dtype=float).copy()
        out.cs_degen_factor_elec[is_new] = degen_elec
    if all(f in out for f in ('cs_degen_factor_elec', 'cs_degen_factor_config', 'cs_site_prefactor', 'cs_tot_prefactor')):
        out.cs_tot_prefactor = np.asarray(out.cs_tot_prefactor, dtype=float).copy()
        out.cs_tot_prefactor[is_new] = (out.cs_degen_factor_elec[is_new] * np.asarray(out.cs_degen_factor_config)[is_new] *
                                        np.asarray(out.cs_site_prefactor)[is_new])
    placeholder = np.zeros(nnew, dtype=bool)
    if 'cs_is_placeholder' in defects:
        placeholder = np.asarray(defects.cs_is_placeholder, dtype=bool)[src]
    placeholder[is_new] = True
    out.cs_is_placeholder = placeholder
    if 'cs_diffusion_mediator_index' in out:
        v = np.asarray(out.cs_diffusion_mediator_index, dtype=int).copy()
        has = v >= 0
        v[has] = old_to_new[v[has]]
        out.cs_diffusion_mediator_index = v
    out.num_cs = nnew
    out.cs_indices_lo = new_lo
    out.cs_indices_hi = new_hi
    out.defect_num_cs_per = new_hi - new_lo + 1
    out.cs_ID = np.zeros(nnew, dtype=int)
    for d in range(ndef):
        out.cs_ID[new_lo[d]:new_hi[d] + 1] = d
    for r in np.flatnonzero(is_new):
        print(f'defects_db_insert_intermediates: added {out.cs_names[r]} (E_form = {out.cs_Eform[r]:.3f} eV at EF = 0)')
    return out



def defects_db_select(defects, defect_names):
    """A database with only the named defects (in the given order) and their chargestates.

    Every per-chargestate and per-defect field is subset consistently and the
    index fields are rebuilt (the MATLAB workflow_helpers scripts
    manipulate_mat_data_file_script.m and modify_defects_db_script.m did
    this by hand).  defect_names: names or 0-based defect indices.
    """
    names = list(defects.defect_names)
    indices = [names.index(d) if isinstance(d, str) else int(d) for d in defect_names]
    ncs = int(defects.num_cs)
    ndef = int(defects.num_defects)
    cs_rows = np.concatenate([np.arange(int(defects.cs_indices_lo[k]), int(defects.cs_indices_hi[k]) + 1) for k in indices])
    out = defects.copy()
    for field, value in dict.items(defects):
        if field in _NOT_PER_CS or field in ('cs_ID',):
            continue
        per_defect = field.startswith('defect')
        rows = indices if per_defect else cs_rows
        length = ndef if per_defect else ncs
        if isinstance(value, np.ndarray) and value.ndim >= 1 and value.shape[0] == length:
            out[field] = value[rows].copy()
        elif isinstance(value, list) and len(value) == length:
            out[field] = [value[i] for i in rows]
    counts = [int(defects.cs_indices_hi[k]) - int(defects.cs_indices_lo[k]) + 1 for k in indices]
    out.cs_indices_lo = np.cumsum([0] + counts[:-1]).astype(int)
    out.cs_indices_hi = out.cs_indices_lo + np.array(counts) - 1
    out.defect_num_cs_per = np.array(counts)
    out.num_defects = len(indices)
    out.num_cs = int(cs_rows.size)
    out.cs_ID = np.repeat(np.arange(len(indices)), counts)
    return out
