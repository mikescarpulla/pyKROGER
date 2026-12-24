"""doped extract + recipe -> KROGER defect database and material file.

The *recipe* (format "KROGER doped recipe 1", a JSON file) holds every
choice and every number the user gives, each once; :func:`default_recipe`
fills it with what can be decided automatically, the converter window
(pykroger.gui.doped_window) asks for the rest, and :func:`build` turns an
extract and a recipe into

  defects   a KROGER defect database (pyKROGER Struct, 0-based indices; saved
            with pykroger.io.save_defects as KROGER JSON or .mat, read by
            KROGER's defects_db_load.m and pyKROGER's load_defects), in the
            current field names of defects_db_new / defects_db_add_defect;
  material  a KROGER material file (format "KROGER material 1",
            pykroger.d3rp.material_files.save_material, KROGER's
            D3RP_material_save.m / D3RP_material_load.m).

Conventions (KROGER: dG = cs_Eform + q*EF - dm*mu, EF from the VBM, mu
of each element relative to its elemental reference):
  cs_Eform  doped formation energy at EF = VBM with every formal chemical
            potential zero (relative to doped's el_refs), corrections
            included;
  cs_dm     doped element_changes (atoms added > 0);
  sites     one site type per inequivalent bulk site (symmetry class of the
            bulk primitive cell) and one per interstitial site label;
            num_sites (material) = multiplicity per primitive cell / volume;
  degeneracies  cs_degen_factor_elec = doped spin degeneracy;
            cs_degen_factor_config = doped orientational degeneracy x doped
            site concentration (multiplicity / volume) / density of the
            site type, so that
            cs_tot_prefactor = doped's g_spin * g_orient * multiplicity / V
            and KROGER's dilute concentrations equal doped's.
Diffusion (cs_Do, cs_Emigration) is not in doped: every defect is immobile
(D0 = 0) unless the recipe gives values.  Complexes: KROGER complexes have
two constituents (defect_constituents {A, B}); rxns_generate forms them by
A + B -> AB reactions whose back rates follow from the formation energies,
so the binding energy of each reaction is
Eform(A^qA) + Eform(B^qB) - Eform(AB^q) with qA + qB = q, defined against
the constituents chosen here (complex_binding_energies).  A complex doped
did not compute can be added from its constituents and binding energies
(recipe "added_complexes").
"""

import copy
import json
import math
import re
from itertools import combinations_with_replacement

import numpy as np

from ..defects_db import defects_db_finalize
from ..struct import Struct

RECIPE_FORMAT = 'KROGER doped recipe 1'
KB_EV = 8.617333262e-5

POINT_TYPES = ('Vacancy', 'Substitution', 'Interstitial')


# --------------------------------------------------------------------------
# names
# --------------------------------------------------------------------------

def charge_suffix(q):
    return '^{0}' if q == 0 else f'^{{{int(q):+d}}}'


def _site_name(extract, entry):
    k = entry.get('site_class')
    if k is None:
        return entry['site_element']
    return extract['host']['sites'][k]['name']


def interstitial_label(entry):
    """Label of the interstitial site of an entry from its doped group name, or ''.

    New doped names: 'Te_i_Td_Te2.83' -> 'Td_Te2.83' (point symmetry and
    nearest neighbour); older ones: 'Int_S_9' -> '9', 'inter_12_H' -> '12'.
    """
    group = entry['group']
    match = re.search(r'_i_(.+?)(?:_[a-z])?$', group)
    if match:
        return match.group(1)
    match = re.search(r'^(?:Int|inter)_[A-Z][a-z]?_(\d+)', group) or re.search(r'^inter_(\d+)_[A-Z][a-z]?', group)
    if match:
        return match.group(1)
    return ''


def _interstitial_neighbour(label):
    match = re.search(r'([A-Z][a-z]?)\d+\.\d+', label)
    return match.group(1) if match else ''


def is_point_defect(entry):
    """True when the element changes fit one vacancy, substitution or interstitial."""
    if entry.get('complex_parts'):
        return False
    changes = {k: v for k, v in entry['element_changes'].items() if v}
    values = sorted(changes.values())
    kind = entry['defect_type']
    if kind == 'Vacancy':
        return values == [-1]
    if kind == 'Interstitial':
        return values == [1]
    if kind == 'Substitution':
        return values == [-1, 1]
    return False


def _base_name(extract, entry):
    kind = entry['defect_type']
    if not is_point_defect(entry):
        return entry['group']
    if kind == 'Vacancy':
        return f'V_{{{_site_name(extract, entry)}}}'
    if kind == 'Substitution':
        added = [k for k, v in entry['element_changes'].items() if v > 0][0]
        return f'{added}_{{{_site_name(extract, entry)}}}'
    element = [k for k, v in entry['element_changes'].items() if v > 0][0]
    neighbour = _interstitial_neighbour(interstitial_label(entry))
    return f'{element}_{{i,{neighbour}}}' if neighbour else f'{element}_{{i}}'


def _distinguishing_label(entry):
    """A short label from the doped group name that tells two same-species groups apart."""
    group = entry['group']
    suffix = re.search(r'_([a-z])$', group)
    label = interstitial_label(entry)
    if entry['defect_type'] == 'Interstitial' and label and not _interstitial_neighbour(label):
        return label
    return suffix.group(1) if suffix else group


def units_of(extract):
    """doped defect groups, split by bulk site class where doped grouped two classes: {unit: [entry indices]}.

    doped clusters entries whose sites lie within dist_tol (charge states
    and metastable configurations of one defect, sometimes two inequivalent
    sites); a KROGER defect sits on one site type, so a group with entries on
    several site classes becomes one unit per class ('v_Cu_2 @Cu1').
    """
    groups = {}
    for index, entry in enumerate(extract['entries']):
        groups.setdefault(entry['group'], []).append(index)
    units = {}
    for group, indices in groups.items():
        classes = []
        for i in indices:
            k = extract['entries'][i].get('site_class')
            if k not in classes:
                classes.append(k)
        if len(classes) == 1:
            units[group] = indices
            continue
        for k in classes:
            label = 'none' if k is None else extract['host']['sites'][k]['name']
            units[f'{group} @{label}'] = [i for i in indices if extract['entries'][i].get('site_class') == k]
    return units


def proposed_names(extract):
    """{unit: KROGER-style defect name}: V_{Cd}, Cl_{Te}, Cd_{i,Te}, ...; same names made unique with doped's labels."""
    units = units_of(extract)
    base = {u: _base_name(extract, extract['entries'][idx[0]]) for u, idx in units.items()}
    out = {}
    for unit, name in base.items():
        same = [u for u, n in base.items() if n == name]
        if len(same) == 1:
            out[unit] = name
            continue
        label = _distinguishing_label(extract['entries'][units[unit][0]])
        out[unit] = name[:-1] + f',{label}}}' if name.endswith('}') else f'{name}_{label}'
    for unit, name in list(out.items()):
        same = [u for u, n in out.items() if n == name]
        if len(same) > 1:
            out[unit] = f'{name}_{same.index(unit) + 1}'
    return out


def same_species_units(extract):
    """Lists of units holding the same species (same element changes and type) on different sites."""
    units = units_of(extract)
    by_species = {}
    for unit, indices in units.items():
        entry = extract['entries'][indices[0]]
        key = (entry['defect_type'], tuple(sorted(entry['element_changes'].items())))
        by_species.setdefault(key, []).append(unit)
    return [v for v in by_species.values() if len(v) > 1]


def complex_name_hint(group):
    """Names of constituents written into a doped name, e.g. 'V_Cd+Cl_Te' -> ['V_Cd', 'Cl_Te']."""
    parts = re.split(r'\s*\+\s*|--', group)
    return [p for p in parts if p] if len(parts) > 1 else []


def default_recipe(extract, extract_file=''):
    """Every choice that can be made automatically.

    Each doped defect group (split by bulk site class, units_of) becomes one
    KROGER defect with a proposed name (proposed_names); units given the
    same KROGER name are merged, and in each defect the lowest-energy
    configuration of every charge state is kept.
    """
    host = extract['host']
    recipe = {
        'format': RECIPE_FORMAT,
        'extract_file': extract_file,
        'source_file': extract.get('source_file', ''),
        'el_refs': dict(host.get('el_refs') or {}),
        'interstitial_sites_per_cell': {},
        'groups': {},
        'defects': {},
        'complexes': {},
        'added_complexes': [],
        'metastable_configurations': 'drop',
        'reviewed_same_species': [],
        'material': default_material_inputs(extract),
    }
    names = proposed_names(extract)
    for unit, indices in units_of(extract).items():
        entry = extract['entries'][indices[0]]
        recipe['groups'][unit] = {'include': True, 'kroger_name': names[unit]}
        for i in indices:
            if extract['entries'][i]['defect_type'] == 'Interstitial' and is_point_defect(extract['entries'][i]):
                recipe['interstitial_sites_per_cell'].setdefault(interstitial_site_type(extract['entries'][i]), 1)
    for name in defect_names(recipe):
        charges = sorted({extract['entries'][i]['charge'] for i in entries_of(extract, recipe, name)}, reverse=True)
        recipe['defects'][name] = {'charges': charges, 'D0_cm2_s': 0.0, 'Em_eV': 0.0, 'mediator': '',
                                   'relax_parent': '', 'note': ''}
    for name in defect_names(recipe):
        if not all(is_point_defect(extract['entries'][i]) for i in entries_of(extract, recipe, name)):
            recipe['complexes'][name] = {'constituents': ['', '']}
    return recipe


def sync_recipe(extract, recipe):
    """Settings for every KROGER defect name in use (after renames and merges), none for names no longer used.

    A defect that gets a new name keeps its settings; a merged defect keeps
    the settings of the name it was merged into, and its kept charge states
    gain the charge states of the units merged in.
    """
    names = defect_names(recipe)
    for name in names:
        charges = sorted({extract['entries'][i]['charge'] for i in entries_of(extract, recipe, name)}, reverse=True)
        settings = recipe['defects'].setdefault(name, {'charges': charges, 'D0_cm2_s': 0.0, 'Em_eV': 0.0, 'mediator': '',
                                                       'relax_parent': '', 'note': ''})
        settings['charges'] = [q for q in settings['charges'] if q in charges] or charges
        is_complex = not all(is_point_defect(extract['entries'][i]) for i in entries_of(extract, recipe, name))
        if is_complex:
            recipe['complexes'].setdefault(name, {'constituents': ['', '']})
        else:
            recipe['complexes'].pop(name, None)
    for name in list(recipe['defects']):
        if name not in names:
            del recipe['defects'][name]
    for name in list(recipe['complexes']):
        if name not in names:
            del recipe['complexes'][name]
    return recipe


def rename_unit(extract, recipe, unit, new_name):
    """Gives a unit a new KROGER name; settings move with it when no other unit has the old name."""
    old = recipe['groups'][unit]['kroger_name']
    if new_name == old:
        return recipe
    others = [u for u, item in recipe['groups'].items() if u != unit and item['include'] and item['kroger_name'] == old]
    if not others and new_name not in defect_names(recipe) and old in recipe['defects']:
        recipe['defects'][new_name] = recipe['defects'].pop(old)
        if old in recipe['complexes']:
            recipe['complexes'][new_name] = recipe['complexes'].pop(old)
        for settings in recipe['defects'].values():
            if settings.get('relax_parent') == old:
                settings['relax_parent'] = new_name
        for item in recipe['complexes'].values():
            item['constituents'] = [new_name if c == old else c for c in item['constituents']]
        for item in recipe.get('added_complexes', []):
            item['constituents'] = [new_name if c == old else c for c in item['constituents']]
    recipe['groups'][unit]['kroger_name'] = new_name
    if new_name in recipe['defects']:
        charges = sorted({extract['entries'][i]['charge'] for i in entries_of(extract, recipe, new_name)}, reverse=True)
        kept = set(recipe['defects'][new_name]['charges'])
        kept.update(extract['entries'][i]['charge'] for i in units_of(extract)[unit])
        recipe['defects'][new_name]['charges'] = [q for q in charges if q in kept]
    return sync_recipe(extract, recipe)


def default_material_inputs(extract):
    """Material fields with the values doped gives (None where the user must give one)."""
    host = extract['host']
    dos = host.get('dos') or {}
    gap = host.get('band_gap_eV')
    eps = None
    if host.get('dielectric_tensor'):
        eps = float(np.trace(np.asarray(host['dielectric_tensor'], dtype=float)) / 3)
    inputs = {
        'name': host['formula'],
        'description': f"{host['formula']} ({host.get('space_group', '')}) from doped: {extract.get('source_file', '')}",
        'sources': '',
        'TRef': 300.0,
        'EgRef': gap,
        'EvRef': 0.0,
        'NcRef': dos.get('Nc_300K_cm3'),
        'NvRef': dos.get('Nv_300K_cm3'),
        'T_dep_bands_flag': 'Off',
        'Eg0': gap,
        'varshini_a': 0.0,
        'varshini_b': 100.0,
        'EcT_fraction': 0.5,
        'eps_r': eps,
        'vibent_T0': None,
        'lattice_constants_A': host.get('conventional_lattice_constants_A'),
        'lattice_angles_deg': host.get('conventional_lattice_angles_deg'),
        'carrier_mu300': [None, None],
        'carrier_mu_Texp': [-1.5, -1.5],
    }
    return inputs


def interstitial_site_type(entry):
    """Site type of an interstitial: shared by every element when the doped label names the site geometry
    ('i_Td_Te2.83'), else one per element and label ('i_S_9')."""
    label = interstitial_label(entry)
    element = [k for k, v in entry['element_changes'].items() if v > 0][0]
    if label and _interstitial_neighbour(label):
        return f'i_{label}'
    return f'i_{element}_{label}' if label else f'i_{element}'


def defect_names(recipe):
    """KROGER defect names in first-appearance order (included groups only)."""
    names = []
    for item in recipe['groups'].values():
        if item['include'] and item['kroger_name'] not in names:
            names.append(item['kroger_name'])
    return names


def entries_of(extract, recipe, name):
    """Entry indices of the included groups that map to a KROGER defect."""
    out = []
    for unit, indices in units_of(extract).items():
        item = recipe['groups'].get(unit)
        if item and item['include'] and item['kroger_name'] == name:
            out.extend(indices)
    return out


def formation_energy(extract, recipe, entry):
    """Formation energy at EF = VBM, formal chemical potentials zero (relative to el_refs)."""
    refs = recipe['el_refs']
    missing = [el for el in entry['element_changes'] if el not in refs]
    if missing:
        raise ValueError(f"{entry['doped_name']}: no elemental reference energy for {', '.join(missing)} "
                         '(el_refs, eV/atom)')
    return entry['E_abs_mu0_eV'] - sum(n * refs[el] for el, n in entry['element_changes'].items())


def chosen_entries(extract, recipe, name):
    """{charge: entry index} of the lowest-energy configuration of each kept charge state, and the others."""
    kept = recipe['defects'][name]['charges']
    best, others = {}, []
    for i in entries_of(extract, recipe, name):
        q = extract['entries'][i]['charge']
        if q not in kept:
            continue
        E = formation_energy(extract, recipe, extract['entries'][i])
        if q not in best or E < best[q][1]:
            if q in best:
                others.append(best[q][0])
            best[q] = (i, E)
        else:
            others.append(i)
    return {q: v[0] for q, v in best.items()}, others


# --------------------------------------------------------------------------
# sites
# --------------------------------------------------------------------------

def site_types(extract, recipe):
    """Site type names and densities (cm^-3): host site classes, then interstitial site types."""
    host = extract['host']
    volume_cm3 = host['primitive_volume_A3'] * 1e-24
    names = [s['name'] for s in host['sites']]
    densities = [s['density_cm3'] for s in host['sites']]
    multiplicities = [float(s['multiplicity']) for s in host['sites']]
    for label, per_cell in recipe['interstitial_sites_per_cell'].items():
        names.append(label)
        densities.append(float(per_cell) / volume_cm3)
        multiplicities.append(float(per_cell))
    return names, np.asarray(densities, dtype=float), np.asarray(multiplicities, dtype=float)


def _entry_sites(extract, recipe, entry, names):
    """Site use vector and the multiplicity of the site type for a point-defect entry."""
    use = np.zeros(len(names))
    if entry['defect_type'] in ('Vacancy', 'Substitution') and entry.get('site_class') is not None:
        k = int(entry['site_class'])
    elif entry['defect_type'] == 'Interstitial':
        label = interstitial_site_type(entry)
        if label not in names:
            raise ValueError(f"{entry['doped_name']}: interstitial site type {label} has no sites per primitive "
                             'cell (interstitial_sites_per_cell)')
        k = names.index(label)
    else:
        return use, None
    use[k] = 1
    return use, k


# --------------------------------------------------------------------------
# build
# --------------------------------------------------------------------------

def _mu_names(elements):
    return [f'\\mu_{{{el}}}' for el in elements], [f'\\mu_{{{el}}} (eV)' for el in elements]


def _vector(value, n, label):
    array = np.atleast_1d(np.asarray(value, dtype=float)).ravel()
    if array.size == 1:
        return np.full(n, float(array[0]))
    if array.size != n:
        raise ValueError(f'{label}: give one number, or one per charge state ({n})')
    return array


def _empty_db(elements, site_names):
    db = Struct()
    db.element_names = list(elements)
    db.num_elements = len(elements)
    db.mu_names, db.mu_names_with_units = _mu_names(elements)
    db.site_names = list(site_names)
    for field in ('cs_names', 'cs_source_names', 'cs_q', 'cs_Eform', 'cs_dm', 'cs_num_each_site', 'cs_degen_factor_elec',
                  'cs_degen_factor_config', 'cs_site_prefactor', 'cs_tot_prefactor', 'cs_Do', 'cs_Emigration',
                  'cs_D_reference_direction', 'cs_D_axes_prefactor', 'cs_D_axes_Eact',
                  'cs_formation_vibrational_entropy', 'cs_diffusion_mediator_name', 'cs_is_placeholder', 'defect_names',
                  'defect_source_names', 'cs_indices_lo', 'cs_indices_hi', 'defect_is_complex', 'defect_constituents',
                  'defect_relax_parent', 'defect_notes'):
        db[field] = []
    db.num_site_types = len(site_names)
    return db


def _append_cs(db, name, source, q, E, dm, use, g_elec, g_config, site_density, D0, Em, mediator, placeholder):
    db.cs_names.append(name + charge_suffix(q))
    db.cs_source_names.append(source)
    db.cs_q.append(float(q))
    db.cs_Eform.append(float(E))
    db.cs_dm.append(np.asarray(dm, dtype=float))
    db.cs_num_each_site.append(np.asarray(use, dtype=float))
    db.cs_degen_factor_elec.append(float(g_elec))
    db.cs_degen_factor_config.append(float(g_config))
    db.cs_site_prefactor.append(float(site_density))
    db.cs_tot_prefactor.append(float(g_elec * g_config * site_density))
    db.cs_Do.append(float(D0))
    db.cs_Emigration.append(float(Em))
    db.cs_D_reference_direction.append('')
    db.cs_D_axes_prefactor.append(np.ones(3))
    db.cs_D_axes_Eact.append(np.zeros(3))
    db.cs_formation_vibrational_entropy.append(None)
    db.cs_diffusion_mediator_name.append(mediator)
    db.cs_is_placeholder.append(bool(placeholder))


def _append_defect(db, name, source, lo, is_complex, constituents, relax_parent, note):
    db.defect_names.append(name)
    db.defect_source_names.append(source)
    db.cs_indices_lo.append(lo)
    db.cs_indices_hi.append(len(db.cs_q) - 1)
    db.defect_is_complex.append(bool(is_complex))
    db.defect_constituents.append(list(constituents))
    db.defect_relax_parent.append(relax_parent)
    db.defect_notes.append(note)


def _site_density_of_use(use, densities):
    need = np.asarray(use, dtype=float)
    used = need > 0
    if not np.any(used):
        return float(np.min(densities))
    return float(np.min(densities[used] / need[used]))


def build(extract, recipe):
    """(defects, material, log): the KROGER defect database (0-based Struct) and material dict.

    material is None while a material input is still missing (named in log).

    log: list of text lines on what was decided (kept configurations,
    dropped metastable ones, missing values).
    """
    recipe = copy.deepcopy(recipe)
    host = extract['host']
    elements = list(host['all_elements'])
    for item in recipe.get('added_complexes', []):
        for part in item['constituents']:
            if not part:
                raise ValueError(f"added complex {item['name']}: choose both constituents")
    site_names, densities, _multiplicities = site_types(extract, recipe)
    db = _empty_db(elements, site_names)
    log = []
    names = defect_names(recipe)
    metastable = []
    for name in names:
        settings = recipe['defects'][name]
        best, others = chosen_entries(extract, recipe, name)
        if not best:
            raise ValueError(f'{name}: no charge state kept')
        charges = sorted(best, reverse=True)
        D0 = _vector(settings.get('D0_cm2_s', 0.0), len(charges), f'{name} D0 (cm2/s)')
        Em = _vector(settings.get('Em_eV', 0.0), len(charges), f'{name} Em (eV)')
        complex_item = recipe['complexes'].get(name)
        groups = sorted({extract['entries'][best[q]]['group'] for q in charges})
        lo = len(db.cs_q)
        for kq, q in enumerate(charges):
            entry = extract['entries'][best[q]]
            dm = [entry['element_changes'].get(el, 0) for el in elements]
            use, site_density = _entry_site_use(extract, recipe, entry, site_names, densities)
            g_config = _clean(entry['orientational_degeneracy'] * entry['site_density_cm3'] / site_density)
            _append_cs(db, name, entry['doped_name'], q, formation_energy(extract, recipe, entry), dm, use,
                       entry['spin_degeneracy'], g_config, site_density, D0[kq], Em[kq], settings.get('mediator', ''),
                       False)
        constituents = complex_item['constituents'] if complex_item else ['', '']
        note = settings.get('note', '') or f"doped: {', '.join(groups)}"
        _append_defect(db, name, ', '.join(groups), lo, bool(complex_item), constituents, settings.get('relax_parent', ''),
                       note)
        for i in others:
            metastable.append((name, i))
    if recipe.get('metastable_configurations', 'drop') == 'separate':
        counts = {}
        for name, i in metastable:
            entry = extract['entries'][i]
            counts[(name, entry['charge'])] = counts.get((name, entry['charge']), 0) + 1
            new = f"{name}_m{counts[(name, entry['charge'])]}"
            lo = len(db.cs_q)
            dm = [entry['element_changes'].get(el, 0) for el in elements]
            use, site_density = _entry_site_use(extract, recipe, entry, site_names, densities)
            g_config = _clean(entry['orientational_degeneracy'] * entry['site_density_cm3'] / site_density)
            _append_cs(db, new, entry['doped_name'], entry['charge'], formation_energy(extract, recipe, entry), dm, use,
                       entry['spin_degeneracy'], g_config, site_density, 0.0, 0.0, '', False)
            _append_defect(db, new, entry['group'], lo, False, ['', ''], '',
                           f"metastable configuration {entry['doped_name']} of {name}")
            log.append(f"kept metastable {entry['doped_name']} as {new}")
    else:
        for name, i in metastable:
            entry = extract['entries'][i]
            log.append(f"dropped metastable {entry['doped_name']} (a higher-energy configuration of {name}"
                       f"{charge_suffix(entry['charge'])})")
    for item in recipe.get('added_complexes', []):
        _add_complex(db, item, densities, host)
    db = defects_db_finalize(db)
    _check_complexes(db, log)
    missing = missing_material_inputs(recipe)
    if missing:
        material = None
        log.append('material file not built yet: it still needs ' + ', '.join(missing))
    else:
        material = build_material(extract, recipe, site_names, densities)
    return db, material, log


def _clean(value):
    """A ratio of densities without its last-digit round-off (6.000000000000001 -> 6)."""
    return float(f'{value:.12g}')


def _entry_site_use(extract, recipe, entry, site_names, densities):
    """Site use vector of an entry and the density (cm^-3) of the sites its prefactor counts."""
    if is_point_defect(entry):
        use, k = _entry_sites(extract, recipe, entry, site_names)
        if k is not None:
            return use, float(densities[k])
    use = _complex_site_use(extract, recipe, entry, site_names)
    return use, 1.0 / (extract['host']['primitive_volume_A3'] * 1e-24)


def _complex_site_use(extract, recipe, entry, site_names):
    """Sites of a complex computed by doped: from its parts when known, else none (a warning in the window)."""
    use = np.zeros(len(site_names))
    for part in entry.get('complex_parts', []):
        if part['defect_type'] in ('Vacancy', 'Substitution'):
            matches = [k for k, s in enumerate(extract['host']['sites']) if s['element'] == part['site_element']]
            if matches:
                use[matches[0]] += 1
    return use


def _cs_index(db, name, q):
    full = name + charge_suffix(q)
    if full not in db.cs_names:
        raise ValueError(f'{full} is not in the database (constituent charge states must be kept)')
    return db.cs_names.index(full)


def _add_complex(db, item, densities, host):
    """A complex defined by its constituents and binding energies (not computed by doped)."""
    name = item['name']
    A, B = item['constituents']
    charges = list(item['charges'])
    pairs = item['constituent_charges']
    Eb = _vector(item['binding_energy_eV'], len(charges), f'{name} binding energies (eV)')
    g_elec = _vector(item.get('spin_degeneracy', 1.0), len(charges), f'{name} spin degeneracies')
    orientations = float(item.get('orientations', 1.0))
    D0 = _vector(item.get('D0_cm2_s', 0.0), len(charges), f'{name} D0 (cm2/s)')
    Em = _vector(item.get('Em_eV', 0.0), len(charges), f'{name} Em (eV)')
    if len(pairs) != len(charges):
        raise ValueError(f'{name}: give the constituent charge states [qA, qB] for every charge state')
    lo = len(db.cs_q)
    for kq, (q, (qA, qB)) in enumerate(zip(charges, pairs)):
        if qA + qB != q:
            raise ValueError(f'{name}{charge_suffix(q)}: the constituent charges {qA:+d} and {qB:+d} do not add up to {q:+d}')
        iA, iB = _cs_index(db, A, qA), _cs_index(db, B, qB)
        E = db.cs_Eform[iA] + db.cs_Eform[iB] - Eb[kq]
        dm = np.asarray(db.cs_dm[iA]) + np.asarray(db.cs_dm[iB])
        use = np.asarray(db.cs_num_each_site[iA]) + np.asarray(db.cs_num_each_site[iB])
        site_density = _site_density_of_use(use, densities)
        source = f'binding energy {Eb[kq]:g} eV vs {db.cs_names[iA]} + {db.cs_names[iB]}'
        _append_cs(db, name, source, q, E, dm, use, g_elec[kq], orientations, site_density, D0[kq], Em[kq],
                   item.get('mediator', ''), False)
    note = item.get('note', '') or f'added complex: {A} + {B} with binding energies {list(map(float, Eb))} eV'
    _append_defect(db, name, 'added complex', lo, True, [A, B], '', note)


def _check_complexes(db, log):
    D = np.asarray(db.cs_Do, dtype=float)
    for d, name in enumerate(db.defect_names):
        if not db.defect_is_complex[d]:
            continue
        A, B = db.defect_constituents[d]
        if not A or not B:
            log.append(f'{name}: no constituents chosen, so rxns_generate makes no reaction that forms it')
            continue
        mobile = []
        for part in (A, B):
            if part not in db.defect_names:
                log.append(f'{name}: constituent {part} is not in the database')
                mobile.append(False)
                continue
            k = db.defect_names.index(part)
            mobile.append(bool(np.any(D[db.cs_indices_lo[k]:db.cs_indices_hi[k] + 1] > 0)))
        if not any(mobile):
            log.append(f'{name}: neither {A} nor {B} is mobile (D0 = 0), so rxns_generate makes no reaction that forms it')


# --------------------------------------------------------------------------
# complexes: candidates and binding energies
# --------------------------------------------------------------------------

def _defect_dm(db, d):
    return np.asarray(db.cs_dm[int(db.cs_indices_lo[d])], dtype=float)


def complex_candidates(db, name):
    """Pairs [A, B] of defects in the database whose atoms add up to those of the complex.

    Sorted: pairs whose names both appear in the complex name first, then pairs
    of point defects before pairs with another complex.
    """
    names = list(db.defect_names)
    d = names.index(name)
    target = _defect_dm(db, d)
    out = []
    others = [k for k in range(len(names)) if k != d]
    for a, b in combinations_with_replacement(others, 2):
        if np.allclose(_defect_dm(db, a) + _defect_dm(db, b), target):
            out.append([names[a], names[b]])

    def score(pair):
        plain = [re.sub(r'[{}_\\ ]', '', p).lower() for p in pair]
        target_text = re.sub(r'[{}_\\ ]', '', name).lower()
        named = sum(p in target_text for p in plain)
        complexes = sum(bool(db.defect_is_complex[names.index(p)]) for p in pair)
        return (-named, complexes, pair)
    return sorted(out, key=score)


def complex_binding_energies(db, name, A, B):
    """Binding energies of a complex against chosen constituents A and B.

    Rows (q_complex, qA, qB, Eb) for every charge combination qA + qB = q
    (Eb = Eform(A^qA) + Eform(B^qB) - Eform(AB^q), the same at every Fermi
    level and chemical potential), and for each complex charge state the
    pair with the lowest constituent energy marked best.
    """
    names = list(db.defect_names)
    rows = []
    d, a, b = names.index(name), names.index(A), names.index(B)

    def members(k):
        return range(int(db.cs_indices_lo[k]), int(db.cs_indices_hi[k]) + 1)
    for iC in members(d):
        qC = db.cs_q[iC]
        options = []
        for iA in members(a):
            for iB in members(b):
                if db.cs_q[iA] + db.cs_q[iB] == qC:
                    options.append((db.cs_Eform[iA] + db.cs_Eform[iB], iA, iB))
        options.sort()
        for rank, (E, iA, iB) in enumerate(options):
            rows.append({'complex': db.cs_names[iC], 'A': db.cs_names[iA], 'B': db.cs_names[iB],
                         'binding_energy_eV': float(E - db.cs_Eform[iC]), 'lowest_pair': rank == 0})
    return rows


def lowest_constituent_pairs(db, A, B, charges):
    """For each complex charge q, the [qA, qB] with qA + qB = q of lowest Eform(A^qA) + Eform(B^qB)."""
    names = list(db.defect_names)
    a, b = names.index(A), names.index(B)
    out = []
    for q in charges:
        best = None
        for iA in range(int(db.cs_indices_lo[a]), int(db.cs_indices_hi[a]) + 1):
            for iB in range(int(db.cs_indices_lo[b]), int(db.cs_indices_hi[b]) + 1):
                if db.cs_q[iA] + db.cs_q[iB] == q:
                    E = db.cs_Eform[iA] + db.cs_Eform[iB]
                    if best is None or E < best[0]:
                        best = (E, int(db.cs_q[iA]), int(db.cs_q[iB]))
        out.append(None if best is None else [best[1], best[2]])
    return out


# --------------------------------------------------------------------------
# material
# --------------------------------------------------------------------------

MATERIAL_INPUTS = ('name', 'description', 'sources', 'TRef', 'EgRef', 'EvRef', 'NcRef', 'NvRef', 'T_dep_bands_flag', 'Eg0',
                   'varshini_a', 'varshini_b', 'EcT_fraction', 'eps_r', 'vibent_T0', 'lattice_constants_A',
                   'lattice_angles_deg', 'carrier_mu300', 'carrier_mu_Texp')


def thermal_mass(N, T=300.0):
    """Density-of-states mass (m0) from an effective density of states N (cm^-3) at T."""
    return (N / (2.50945e19 * (T / 300.0) ** 1.5)) ** (2.0 / 3.0)


def missing_material_inputs(recipe):
    """Names of the material inputs that still need a value."""
    material = recipe['material']
    out = []
    for field in MATERIAL_INPUTS:
        value = material.get(field)
        if value is None or (isinstance(value, list) and any(v is None for v in value)):
            out.append(field)
    return out


def build_material(extract, recipe, site_names=None, densities=None):
    """The KROGER material dict (format 'KROGER material 1') from the doped host and the recipe inputs."""
    if site_names is None:
        site_names, densities, _ = site_types(extract, recipe)
    inputs = recipe['material']
    missing = missing_material_inputs(recipe)
    if missing:
        raise ValueError('The material still needs: ' + ', '.join(missing))
    material = {'format': 'KROGER material 1'}
    for field in ('name', 'description', 'sources', 'TRef', 'EgRef', 'EvRef', 'NcRef', 'NvRef', 'T_dep_bands_flag', 'Eg0',
                  'varshini_a', 'varshini_b', 'EcT_fraction', 'eps_r', 'vibent_T0', 'lattice_constants_A',
                  'lattice_angles_deg'):
        material[field] = inputs[field]
    material['num_sites'] = [float(v) for v in densities]
    material['carrier_names'] = ['e^{-}', 'h^{+}']
    material['carrier_kind'] = ['band', 'band']
    material['carrier_q'] = [-1, 1]
    material['carrier_band_ref'] = ['CB', 'VB']
    material['carrier_dE'] = [0, 0]
    material['carrier_N_ratio'] = [1, 1]
    material['carrier_site_index'] = [math.nan, math.nan]
    material['carrier_degen'] = [1, 1]
    material['carrier_mstar_th'] = [thermal_mass(inputs['NcRef'], inputs['TRef']),
                                    thermal_mass(inputs['NvRef'], inputs['TRef'])]
    material['carrier_mu300'] = [float(v) for v in inputs['carrier_mu300']]
    material['carrier_mu_Texp'] = [float(v) for v in inputs['carrier_mu_Texp']]
    material['carrier_hop_D0'] = [math.nan, math.nan]
    material['carrier_hop_Em'] = [math.nan, math.nan]
    return material


# --------------------------------------------------------------------------
# check against doped
# --------------------------------------------------------------------------

def check_against_doped(extract, recipe, db):
    """Dilute concentrations of the database vs doped's, at doped's reference T, EF and each limit.

    Rows (limit, chargestate, doped name, KROGER cm^-3, doped cm^-3, ratio,
    capped): capped is True where doped's value is its cap at the site
    density (a negative formation energy at that point).
    KROGER: N = cs_tot_prefactor * exp(-(cs_Eform + q*EF - dm*mu)/kT).
    """
    reference = extract.get('reference_concentrations') or {}
    limits = reference.get('limits') or {}
    if not limits:
        return []
    T = reference['T_K']
    EF = reference['fermi_level_eV']
    kT = KB_EV * T
    elements = list(db.element_names)
    rows = []
    for limit, values in limits.items():
        mu = np.zeros(len(elements))
        chempots = extract['host']['chempot_limits'].get(limit, {})
        for k, el in enumerate(elements):
            mu[k] = chempots.get(el, 0.0)
        for i, name in enumerate(db.cs_names):
            source = db.cs_source_names[i]
            entry = next((e for e in extract['entries'] if e['doped_name'] == source), None)
            if entry is None:
                continue
            key = source
            if key not in values:
                continue
            dG = db.cs_Eform[i] + db.cs_q[i] * EF - np.dot(db.cs_dm[i], mu)
            kroger = db.cs_tot_prefactor[i] * math.exp(-dG / kT)
            doped = values[key]
            capped = doped >= 0.999 * entry['site_density_cm3'] and kroger > doped
            rows.append((limit, name, source, kroger, doped, kroger / doped if doped else math.inf, capped))
    return rows


def check_summary(rows):
    """One line on the check: the largest deviation from doped, leaving out doped's capped values."""
    if not rows:
        return 'No check against doped: the doped file has no elemental reference energies or band gap.'
    compared = [r for r in rows if not r[6]]
    capped = len(rows) - len(compared)
    worst = max((abs(math.log(r[5])) for r in compared if r[5] > 0), default=0.0)
    text = (f'{len(compared)} concentrations compared with doped at {len(set(r[0] for r in rows))} chemical potential '
            f'limit(s): largest deviation {100 * (math.exp(worst) - 1):.2g} %.')
    if capped:
        text += (f' {capped} more are above the site density, where doped caps the concentration and KROGER does not '
                 '(formation energy below zero at that limit and Fermi level).')
    return text


# --------------------------------------------------------------------------
# files
# --------------------------------------------------------------------------

def save_recipe(path, recipe):
    with open(path, 'w', encoding='utf-8') as handle:
        json.dump(recipe, handle, indent=1)
        handle.write('\n')


def load_recipe(path):
    with open(path, encoding='utf-8') as handle:
        recipe = json.load(handle)
    if recipe.get('format') != RECIPE_FORMAT:
        raise ValueError(f'{path} is not a {RECIPE_FORMAT} file')
    return recipe
