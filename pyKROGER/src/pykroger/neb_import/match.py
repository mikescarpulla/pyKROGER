"""Matching NEB hops to the defects of a converter recipe and filling Em from their barriers.

The converters (doped, DASP and the other point-defect programs) keep each
defect's diffusion inputs in recipe['defects'][name] as D0_cm2_s and Em_eV
(one number, or one per kept charge state).  This module adds one section
to the recipe, recipe['migration']:

  neb_extract_file  the NEB extract (pykroger.neb_import.read) the hops come
                    from, saved beside the recipe;
  barrier_source    'tool' (the barrier the tool recorded; emmet's comes from
                    a cubic spline through the image energies) or
                    'highest_image' (highest image energy minus the endpoint);
  assignments       one item per (hop, defect): hop_id, defect (KROGER name),
                    charges (the kept charge states the hop's barrier is for)
                    and direction ('max': transition state minus the lower
                    endpoint, the barrier of long-range motion back and forth
                    along the hop; 'forward' or 'reverse': from the first or
                    the last image).

:func:`apply_migration` writes Em_eV of every assigned (defect, charge
state) from these choices; Em of a charge state with several hops assigned
is the highest of their barriers (a long-range path that needs every one of
those hops is limited by the highest).  Charge states with no hop keep the
Em typed on the Defects tab, and D0 is never set here: an NEB run gives no
prefactor.  So the NEB choices are stored once (assignments) and Em_eV holds
what the build uses.

A hop is matched to a defect by its element changes (:func:`element_change_options`:
the supercell composition minus a whole number of host formula units, or one
added atom of a MigrationGraph's migrating species) and assigned without a
question only when exactly one defect of the recipe has those element changes
and the hop's charge is known (a nonzero structure charge) and is one of the
defect's kept charge states.  Every other hop waits for the user.
"""

import copy

import numpy as np

from ..defect_import.common import formula_counts
from ..doped_import import convert
from .read import BARRIER_SOURCES, DIRECTIONS, hop_barrier


def default_migration():
    return {'neb_extract_file': '', 'barrier_source': 'tool', 'assignments': []}


def migration_of(recipe):
    """recipe['migration'], made when missing."""
    section = recipe.setdefault('migration', default_migration())
    for key, value in default_migration().items():
        section.setdefault(key, value)
    return section


# --------------------------------------------------------------------------
# element changes and candidate defects
# --------------------------------------------------------------------------

MAX_ATOMS_CHANGED = 6          # a point defect or a small complex; more reads as another material


def element_change_options(hop, host_formula):
    """Every reading [(element changes {element: atoms added}, origin text)] of a hop's supercell; [] when unknown.

    The supercell composition minus n host formula units, for each whole n
    within one atom of the closest fit (so a Cd vacancy in CdTe, 31 Cd + 32
    Te, reads as Cd -1 against 32 units or Te +1 against 31); readings with
    no change are left out, and when the moving atom's element changes in
    some readings, only those are kept (a Cd that moves is a Cd vacancy or a
    Cd interstitial, not a Te interstitial).  In an elemental host a vacancy
    and an interstitial both stay, so the user chooses.  A supercell that
    lacks a host element, or differs from whole units by more than
    MAX_ATOMS_CHANGED atoms, does not read as this host.
    """
    if hop.get('element_changes'):
        return [(dict(hop['element_changes']), hop.get('element_changes_origin', ''))]
    counts = hop.get('supercell_composition')
    host = formula_counts(host_formula)
    if not counts or not host or not all(counts.get(e, 0) > 0 for e in host):
        return []
    ratios = [counts.get(e, 0) / n for e, n in host.items()]
    readings = []
    for units in range(max(1, int(np.floor(min(ratios))) - 1), int(np.ceil(max(ratios))) + 2):
        changes = {e: int(round(counts.get(e, 0) - units * n)) for e, n in host.items()}
        for element, n in counts.items():
            if element not in host:
                changes[element] = int(n)
        changes = {e: v for e, v in changes.items() if v}
        readings.append((sum(abs(v) for v in changes.values()), units, changes))
    if not readings:
        return []
    limit = max(1, min(r[0] for r in readings))
    if limit > MAX_ATOMS_CHANGED:
        return []
    options = [(changes, f'supercell composition minus {units} {host_formula} units')
               for cost, units, changes in readings if cost <= limit and changes]
    moving = hop.get('moving_element')
    if moving and any(moving in changes for changes, _o in options):
        options = [(changes, origin) for changes, origin in options if moving in changes]
    return options


def hop_element_changes(hop, host_formula):
    """(element changes, origin) when the hop reads one way; (None, reason) otherwise."""
    options = element_change_options(hop, host_formula)
    if len(options) == 1:
        return options[0]
    if not options:
        if not hop.get('supercell_composition'):
            return None, 'the file has no image structures'
        return None, f'the supercell does not read as {host_formula} with a defect'
    texts = [' '.join(f'{e}{v:+d}' for e, v in sorted(c.items())) for c, _o in options]
    return None, 'reads as ' + ' or '.join(texts) + ' (choose the defect)'


def _entry_changes(entry):
    return {e: int(v) for e, v in (entry.get('element_changes') or {}).items() if v}


def defect_element_changes(extract, recipe):
    """{KROGER defect name: element changes} of the recipe's defects (None when its entries disagree)."""
    out = {}
    for name in convert.defect_names(recipe):
        changes = [_entry_changes(extract['entries'][i]) for i in convert.entries_of(extract, recipe, name)]
        out[name] = changes[0] if changes and all(c == changes[0] for c in changes) else None
    return out


def candidates(extract, recipe, hop):
    """Names of the recipe's defects whose element changes are the hop's ([] when the hop's are not known)."""
    options = [changes for changes, _origin in element_change_options(hop, extract['host']['formula'])]
    return [name for name, dm in defect_element_changes(extract, recipe).items() if dm is not None and dm in options]


def kept_charges(recipe, name):
    return [int(q) for q in recipe['defects'][name]['charges']]


def propose_assignments(extract, recipe, neb_extract):
    """Adds an assignment for every hop that matches one defect and one kept charge state; returns log lines."""
    section = migration_of(recipe)
    assigned = {a['hop_id'] for a in section['assignments']}
    log = []
    for hop in neb_extract['hops']:
        if hop['hop_id'] in assigned:
            continue
        names = candidates(extract, recipe, hop)
        q = hop.get('structure_charge')
        if len(names) == 1 and q is not None and q in kept_charges(recipe, names[0]) and \
                hop_barrier(hop, 'max', section['barrier_source']) is not None:
            section['assignments'].append({'hop_id': hop['hop_id'], 'defect': names[0], 'charges': [q],
                                           'direction': 'max'})
            log.append(f"{hop['hop_id']}: {names[0]} charge {q:+d} (the only defect with these element changes; "
                       'charge from the structures)')
    return log


def hop_status(extract, recipe, neb_extract, hop):
    """One line on what a hop still needs ('' when assigned and usable)."""
    section = migration_of(recipe)
    mine = [a for a in section['assignments'] if a['hop_id'] == hop['hop_id']]
    if hop_barrier(hop, 'max', section['barrier_source']) is None:
        return 'no barrier in the file'
    if not mine:
        names = candidates(extract, recipe, hop)
        if not names:
            return 'choose the defect (no defect has its element changes)' if \
                element_change_options(hop, extract['host']['formula']) else 'choose the defect'
        if len(names) > 1:
            return 'choose the defect: ' + ', '.join(names)
        return f'choose the charge states of {names[0]}'
    for a in mine:
        if a['defect'] not in recipe['defects']:
            return f"{a['defect']} is no longer a defect of the database"
        missing = [q for q in a['charges'] if q not in kept_charges(recipe, a['defect'])]
        if missing:
            return f"charge {missing[0]:+d} is not kept for {a['defect']}"
    return ''


# --------------------------------------------------------------------------
# Em from the assignments
# --------------------------------------------------------------------------

def em_from_neb(recipe, neb_extract):
    """{(defect, charge): (Em in eV, [hop ids])} of the assignments (charge states not kept are left out)."""
    section = migration_of(recipe)
    hops = {hop['hop_id']: hop for hop in neb_extract['hops']}
    out = {}
    for a in section['assignments']:
        hop = hops.get(a['hop_id'])
        if hop is None or a['defect'] not in recipe['defects']:
            continue
        barrier = hop_barrier(hop, a.get('direction', 'max'), section['barrier_source'])
        if barrier is None:
            continue
        for q in a['charges']:
            if q not in kept_charges(recipe, a['defect']):
                continue
            Em, ids = out.get((a['defect'], q), (-np.inf, []))
            out[(a['defect'], q)] = (max(Em, barrier), ids + [a['hop_id']])
    return out


def apply_migration(recipe, neb_extract):
    """Writes Em_eV of every assigned charge state into recipe['defects'] (in place); returns log lines."""
    values = em_from_neb(recipe, neb_extract)
    log = []
    for name in sorted({d for d, _q in values}):
        settings = recipe['defects'][name]
        charges = kept_charges(recipe, name)
        Em = list(convert._vector(settings.get('Em_eV', 0.0), len(charges), f'{name} Em (eV)'))
        for k, q in enumerate(charges):
            if (name, q) in values:
                Em[k], ids = values[(name, q)][0], values[(name, q)][1]
                log.append(f'{name}{convert.charge_suffix(q)}: Em = {Em[k]:.4f} eV from ' + ', '.join(ids))
        settings['Em_eV'] = float(Em[0]) if len(set(Em)) == 1 else [float(v) for v in Em]
        if not np.any(np.asarray(settings.get('D0_cm2_s', 0.0), dtype=float) > 0):
            log.append(f'{name}: D0 is still 0, so it stays immobile; give D0 on the Defects tab')
    return log


def hand_edited(recipe, neb_extract, tolerance=1e-9):
    """[(defect, charge)] whose Em_eV differs from what the NEB assignments give (edited on the Defects tab)."""
    out = []
    for (name, q), (Em, _ids) in em_from_neb(recipe, neb_extract).items():
        charges = kept_charges(recipe, name)
        typed = convert._vector(recipe['defects'][name].get('Em_eV', 0.0), len(charges), name)
        if abs(typed[charges.index(q)] - Em) > tolerance:
            out.append((name, q))
    return out


def set_assignments(recipe, hop_id, items):
    """Replaces the assignments of one hop with items [(defect, charges, direction)]."""
    section = migration_of(recipe)
    section['assignments'] = [a for a in section['assignments'] if a['hop_id'] != hop_id]
    for defect, charges, direction in items:
        if direction not in DIRECTIONS:
            raise ValueError(f'direction must be one of {DIRECTIONS}')
        section['assignments'].append({'hop_id': hop_id, 'defect': defect, 'charges': [int(q) for q in charges],
                                       'direction': direction})
    return recipe


def set_barrier_source(recipe, source):
    if source not in BARRIER_SOURCES:
        raise ValueError(f'barrier_source must be one of {BARRIER_SOURCES}')
    migration_of(recipe)['barrier_source'] = source
    return recipe


def with_migration(extract, recipe, neb_extract, propose=True):
    """A copy of recipe with the NEB section, the proposed assignments and Em applied; and the log."""
    recipe = copy.deepcopy(recipe)
    log = propose_assignments(extract, recipe, neb_extract) if propose else []
    log += apply_migration(recipe, neb_extract)
    return recipe, log
