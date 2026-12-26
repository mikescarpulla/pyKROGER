"""Reading NEB migration barriers from atomate2 / emmet and pymatgen-analysis-diffusion files.

:func:`read_neb` opens one file (JSON, also .json.gz) or a VASP NEB folder and
returns a plain *NEB extract* (format "KROGER NEB extract 1"): a dict with a
list of *hops*, each a dict of numbers, text and lists, with no pymatgen or
emmet objects, which :func:`save_neb_extract` writes as JSON and
:func:`load_neb_extract` reads back.  JSON files are read without pymatgen;
only a VASP NEB folder needs pymatgen (pymatgen.analysis.transition_state).

What each tool records (and so what a hop holds)
------------------------------------------------
atomate2 / emmet-core (emmet.core.neb), saved with monty's dumpfn, as a
jobflow job document (the NEB job's output under "output"), or as a list of
either (a maggma JSONStore file):
  NebResult         ASE and machine-learned-potential NEB (atomate2.ase.neb,
                    atomate2.forcefields.neb) and one ApproxNEB hop: the
                    images (pymatgen Structures, endpoints included), their
                    energies (eV, endpoints included), forward_barrier and
                    reverse_barrier (eV; emmet takes them from a cubic spline
                    through the energies clamped flat at the endpoints,
                    BarrierAnalysis), state, neb_method, tags, identifier,
                    dir_name;
  NebTaskDoc        VASP NEB (atomate2.vasp.jobs.neb): the same, plus the
                    VASP calculations (their parameters give NELECT);
  NebIntermediateImagesDoc  VASP NEB run without endpoint calculations: the
                    energies of the intermediate images only, so no barrier;
  NebPathwayResult  ApproxNEB (atomate2 approx_neb flows): a dict of hops
                    ("0+1", ...) of NebResult, forward_barriers and
                    reverse_barriers per hop, the host structure and the
                    active (working-ion) species.
  None of these records which defect or which charge state a hop belongs
  to.  The defect is worked out here from the images: the moving atom is
  the one displaced most between the two endpoints, and the element
  changes of the defect are the supercell composition minus a whole number
  of host formula units.  The charge is read from the images' structure
  charge when it is not zero (pymatgen sets it from NELECT and the POTCARs
  when it can); a zero charge is also what an uncharged or unset structure
  shows, so a zero is not taken as the charge.
pymatgen (pymatgen.analysis.transition_state.NEBAnalysis), the analysis
pymatgen-analysis-diffusion's VASP NEB sets (MVLCINEBSet) are read back with:
  saved as JSON (as_dict / dumpfn): cumulative distance r, energies,
  forces, structures; or read here from a VASP NEB folder (00, 01, ...,
  with OUTCARs) by NEBAnalysis.from_dir.  Barriers are taken from the
  highest image.
pymatgen-analysis-diffusion (pymatgen.analysis.diffusion.neb.full_path_mapper):
  MigrationGraph (as_dict / dumpfn) or its get_summary_dict: the migrating
  species, the unique hops (hop_label, hop_distance, start and end
  positions) and any data added to the hops.  It computes no barrier
  itself: a hop has one only when the user added it
  (add_data_to_similar_edges with a key such as "barrier") or when emmet's
  MigrationGraphDoc matched NEB results to it (edge "energy_struct_info"
  with "max_barrier").  A "cost" key is not read as a barrier, because
  MigrationGraph.assign_cost_to_graph sets it to the hop distance by
  default.  The migrating species sits on its own sites in the graph's
  structure (a working ion), so the element changes of a hop are taken as
  one added atom of that species (an interstitial-type mechanism) and the
  user confirms the defect.

Per hop, the barrier used for Em (pykroger.neb_import.match) is the
transition-state energy minus the lower endpoint, max(forward, reverse),
unless the user picks the forward or reverse barrier.
"""

import gzip
import json
import math
import os

import numpy as np

NEB_EXTRACT_FORMAT = 'KROGER NEB extract 1'

BARRIER_KEYS = ('barrier', 'barrier_eV', 'migration_barrier', 'E_barrier', 'Ea', 'max_barrier', 'activation_energy')

EMMET_CLASSES = ('NebResult', 'NebTaskDoc', 'NebIntermediateImagesDoc', 'NebPathwayResult')


# --------------------------------------------------------------------------
# files
# --------------------------------------------------------------------------

def _load_json(path):
    opener = gzip.open if path.endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as handle:
        return json.load(handle)


def save_neb_extract(path, extract):
    with open(path, 'w', encoding='utf-8') as handle:
        json.dump(extract, handle, indent=1)


def load_neb_extract(path):
    extract = _load_json(path)
    if extract.get('format') != NEB_EXTRACT_FORMAT:
        raise ValueError(f'{path} is not a KROGER NEB extract')
    return extract


def merge_neb_extracts(extracts):
    """One extract with the hops of several (hop ids are unique because each holds its file name)."""
    hops, files = [], []
    seen = set()
    for extract in extracts:
        files += [f for f in extract.get('source_files', []) if f not in files]
        for hop in extract['hops']:
            if hop['hop_id'] not in seen:
                seen.add(hop['hop_id'])
                hops.append(hop)
    return {'format': NEB_EXTRACT_FORMAT, 'source_files': files, 'hops': hops}


def read_neb(path):
    """The NEB extract of one file or VASP NEB folder."""
    name = os.path.basename(os.path.normpath(path))
    if os.path.isdir(path):
        hops = _read_vasp_folder(path, name)
    else:
        if os.path.basename(path).startswith(('OUTCAR', 'vasprun')):
            raise ValueError('give the NEB folder (with 00, 01, ...), not one of its files')
        hops = _read_object(_load_json(path), name, '')
    if not hops:
        raise ValueError(f'{path}: no NEB result found (atomate2 / emmet NebResult, NebTaskDoc, NebPathwayResult, '
                         'pymatgen NEBAnalysis, or a pymatgen-analysis-diffusion MigrationGraph)')
    return {'format': NEB_EXTRACT_FORMAT, 'source_files': [os.path.abspath(path)], 'hops': hops}


# --------------------------------------------------------------------------
# what kind of document
# --------------------------------------------------------------------------

def _class_of(item):
    if not isinstance(item, dict):
        return None
    name = item.get('@class')
    if name:
        return name
    if 'hops' in item and isinstance(item['hops'], dict) and ('forward_barriers' in item or 'active_species' in item):
        return 'NebPathwayResult'
    if 'hops' in item and 'unique_hops' in item and 'migrating_specie' in item:
        return 'MigrationGraphSummary'
    if {'r', 'energies', 'structures'} <= set(item):
        return 'NEBAnalysis'
    if 'energies' in item and 'forward_barrier' in item:
        return 'NebTaskDoc' if 'calculations' in item and 'last_updated' in item else 'NebResult'
    if 'energies' in item and 'calculations' in item:
        return 'NebIntermediateImagesDoc'
    return None


def _read_object(item, file_name, label):
    """Hops in a decoded JSON object (recursing into job documents, lists and dicts of documents)."""
    if isinstance(item, list):
        hops = []
        for k, part in enumerate(item):
            hops += _read_object(part, file_name, f'{label}[{k}]' if label else f'[{k}]')
        return hops
    if not isinstance(item, dict):
        return []
    kind = _class_of(item)
    if kind in ('Job', 'JobStoreDocument') or (kind is None and 'output' in item and 'uuid' in item):
        job_label = item.get('name') or label
        return _read_object(item['output'], file_name, job_label if not label else f'{label} {job_label}')
    if kind in ('NebResult', 'NebTaskDoc', 'NebIntermediateImagesDoc'):
        return [_emmet_hop(item, kind, file_name, label)]
    if kind == 'NebPathwayResult':
        return _pathway_hops(item, file_name, label)
    if kind == 'NEBAnalysis':
        return [_nebanalysis_hop(item, file_name, label)]
    if kind == 'MigrationGraph':
        return _graph_hops(item, file_name, label)
    if kind == 'MigrationGraphSummary':
        return _summary_hops(item, file_name, label)
    if kind == 'MigrationGraphDoc':
        graph = item.get('migration_graph_w_cost') or item.get('migration_graph')
        return _graph_hops(graph, file_name, label or str(item.get('battery_id') or '')) if graph else []
    if kind is None:
        hops = []
        for key, part in item.items():
            if isinstance(part, (dict, list)) and not key.startswith('@'):
                hops += _read_object(part, file_name, f'{label} {key}'.strip())
        return hops
    return []


# --------------------------------------------------------------------------
# structures (pymatgen Structure dicts, read without pymatgen)
# --------------------------------------------------------------------------

def _structure(item):
    """(lattice 3x3, element per site, fractional coordinates, charge) of a pymatgen Structure dict, or None."""
    if not isinstance(item, dict) or 'sites' not in item or 'lattice' not in item:
        return None
    lattice = np.asarray(item['lattice']['matrix'], dtype=float)
    elements, coordinates = [], []
    for site in item['sites']:
        species = site['species']
        top = max(species, key=lambda s: s.get('occu', 1.0))
        elements.append(top['element'])
        coordinates.append(site['abc'])
    return lattice, elements, np.asarray(coordinates, dtype=float), item.get('charge')


def _composition(structure):
    counts = {}
    for element in structure[1]:
        counts[element] = counts.get(element, 0) + 1
    return counts


def _moving_atom(first, last):
    """(element, displacement in A) of the atom displaced most between two images with the same sites, or None."""
    if first is None or last is None or first[1] != last[1]:
        return None
    shift = last[2] - first[2]
    shift -= np.round(shift)
    distances = np.linalg.norm(shift @ first[0], axis=1)
    k = int(np.argmax(distances))
    return first[1][k], float(distances[k])


def _charge(structures):
    charges = {s[3] for s in structures if s is not None and s[3] is not None}
    if len(charges) == 1:
        q = charges.pop()
        if q and abs(q - round(q)) < 1e-6:
            return int(round(q))
    return None


# --------------------------------------------------------------------------
# hops
# --------------------------------------------------------------------------

def _number(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _new_hop(file_name, label, tool, document_class):
    return {
        'hop_id': f'{file_name}: {label}' if label else file_name,
        'source_file': file_name, 'label': label, 'tool': tool, 'document_class': document_class,
        'state': '', 'neb_method': '', 'identifier': '', 'tags': [], 'directory': '',
        'energies_eV': None, 'energies_include_endpoints': None,
        'forward_barrier_eV': None, 'reverse_barrier_eV': None, 'barrier_origin': '',
        'highest_image_forward_eV': None, 'highest_image_reverse_eV': None,
        'moving_element': '', 'moving_distance_A': None, 'hop_distance_A': None,
        'supercell_composition': None, 'host_formula_of_file': '', 'structure_charge': None, 'nelect': None,
        'element_changes': None, 'element_changes_origin': '', 'notes': [],
    }


def _fill_from_energies(hop, energies, include_endpoints=True):
    energies = [_number(e) for e in (energies or [])]
    if not energies or any(e is None for e in energies):
        if energies:
            hop['notes'].append('some image energies are missing')
        return
    hop['energies_eV'] = energies
    hop['energies_include_endpoints'] = include_endpoints
    if include_endpoints and len(energies) >= 3:
        top = max(energies)
        hop['highest_image_forward_eV'] = top - energies[0]
        hop['highest_image_reverse_eV'] = top - energies[-1]
    elif not include_endpoints:
        hop['notes'].append('energies of the intermediate images only (no endpoint calculations), so no barrier')


def _fill_from_images(hop, images):
    structures = [_structure(image) for image in (images or [])]
    structures = [s for s in structures if s is not None]
    if not structures:
        hop['notes'].append('no image structures in the file (the moving atom and the defect cannot be worked out '
                            'here; choose the defect)')
        return
    hop['supercell_composition'] = _composition(structures[0])
    if any(_composition(s) != hop['supercell_composition'] for s in structures):
        hop['notes'].append('the images do not all have the same atoms')
    moving = _moving_atom(structures[0], structures[-1])
    if moving:
        hop['moving_element'], hop['moving_distance_A'] = moving
    hop['structure_charge'] = _charge(structures)


def _emmet_hop(item, kind, file_name, label):
    tool = {'NebResult': 'atomate2 (ASE / machine-learned potential NEB or ApproxNEB hop)',
            'NebTaskDoc': 'atomate2 VASP NEB', 'NebIntermediateImagesDoc': 'atomate2 VASP NEB (images only)'}[kind]
    hop = _new_hop(file_name, label or kind, tool, f'emmet {kind}')
    hop['state'] = str(item.get('state') or '')
    hop['neb_method'] = str(item.get('neb_method') or item.get('method') or '')
    hop['identifier'] = str(item.get('identifier') or '')
    hop['tags'] = [str(t) for t in (item.get('tags') or [])]
    hop['directory'] = str(item.get('dir_name') or '')
    if item.get('failure_reasons'):
        hop['notes'].append('failure reasons: ' + '; '.join(str(r) for r in item['failure_reasons']))
    if hop['state'] and hop['state'].lower() not in ('successful', 'success'):
        hop['notes'].append(f"the calculation's state is {hop['state']}")
    _fill_from_energies(hop, item.get('energies'), include_endpoints=kind != 'NebIntermediateImagesDoc')
    forward, reverse = _number(item.get('forward_barrier')), _number(item.get('reverse_barrier'))
    if forward is not None or reverse is not None:
        hop['forward_barrier_eV'], hop['reverse_barrier_eV'] = forward, reverse
        hop['barrier_origin'] = 'recorded by emmet (cubic spline through the image energies)'
    hop['hop_distance_A'] = _number(item.get('hop_distance'))
    _fill_from_images(hop, item.get('images') or item.get('initial_images'))
    nelect = set()
    for calculation in item.get('calculations') or []:
        if isinstance(calculation, dict):
            value = ((calculation.get('input') or {}).get('parameters') or {}).get('NELECT')
            if value is None:
                value = ((calculation.get('input') or {}).get('incar') or {}).get('NELECT')
            if _number(value) is not None:
                nelect.add(float(value))
    if len(nelect) == 1:
        hop['nelect'] = nelect.pop()
    return hop


def _pathway_hops(item, file_name, label):
    hops = []
    host = _structure(item.get('host_structure'))
    distances = item.get('hop_distances') or {}
    for key, part in (item.get('hops') or {}).items():
        hop = _emmet_hop(part or {}, 'NebResult', file_name, f'{label} hop {key}'.strip())
        hop['tool'] = 'atomate2 ApproxNEB'
        hop['document_class'] = 'emmet NebPathwayResult hop'
        hop['identifier'] = hop['identifier'] or str(item.get('identifier') or '')
        if hop['forward_barrier_eV'] is None:
            hop['forward_barrier_eV'] = _number((item.get('forward_barriers') or {}).get(key))
            hop['reverse_barrier_eV'] = _number((item.get('reverse_barriers') or {}).get(key))
            if hop['forward_barrier_eV'] is not None:
                hop['barrier_origin'] = 'recorded by emmet (NebPathwayResult forward_barriers / reverse_barriers)'
        if hop['hop_distance_A'] is None:
            hop['hop_distance_A'] = _number(distances.get(key))
        if host is not None:
            hop['host_formula_of_file'] = str(item.get('host_formula') or '')
        if item.get('active_species') and not hop['moving_element']:
            hop['moving_element'] = str(item['active_species'])
        hops.append(hop)
    return hops


def _nebanalysis_hop(item, file_name, label):
    hop = _new_hop(file_name, label or 'NEBAnalysis', 'pymatgen NEBAnalysis', 'pymatgen NEBAnalysis')
    energies = item.get('energies')
    if isinstance(energies, dict):            # numpy array as monty writes it
        energies = energies.get('data')
    _fill_from_energies(hop, energies)
    if hop['highest_image_forward_eV'] is not None:
        hop['barrier_origin'] = 'highest image (pymatgen NEBAnalysis records energies, not barriers)'
    _fill_from_images(hop, item.get('structures'))
    return hop


def _read_vasp_folder(path, file_name):
    try:
        from pymatgen.analysis.transition_state import NEBAnalysis
    except ImportError as error:
        raise ValueError('reading a VASP NEB folder needs pymatgen (pip install pymatgen)') from error
    analysis = NEBAnalysis.from_dir(path)
    item = json.loads(json.dumps(analysis.as_dict(), default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))
    hop = _nebanalysis_hop(item, file_name, 'VASP NEB folder')
    hop['tool'] = 'VASP NEB folder (read with pymatgen NEBAnalysis.from_dir)'
    hop['directory'] = os.path.abspath(path)
    return [hop]


def _array(value):
    if isinstance(value, dict) and 'data' in value:
        return np.asarray(value['data'], dtype=float)
    return None if value is None else np.asarray(value, dtype=float)


def _graph_hop(file_name, label, data, species, tool):
    hop = _new_hop(file_name, f"{label} hop {data.get('hop_label')}".strip(), tool,
                   'pymatgen-analysis-diffusion MigrationGraph hop')
    hop['moving_element'] = species
    hop['hop_distance_A'] = _number(data.get('hop_distance'))
    if hop['hop_distance_A'] is None:
        start, end = _array(data.get('ipos_cart')), _array(data.get('epos_cart'))
        if start is not None and end is not None:
            hop['hop_distance_A'] = float(np.linalg.norm(end - start))
    hop['moving_distance_A'] = hop['hop_distance_A']
    info = data.get('energy_struct_info')
    barrier, origin = None, ''
    if isinstance(info, dict) and _number(info.get('max_barrier')) is not None:
        barrier, origin = _number(info['max_barrier']), 'emmet MigrationGraphDoc match (max_barrier)'
        _fill_from_energies(hop, info.get('energies'))
        hop['state'] = str(info.get('state') or '')
    else:
        for key in BARRIER_KEYS:
            if _number(data.get(key)) is not None:
                barrier, origin = _number(data[key]), f'added to the hop by the user (key "{key}")'
                break
    if barrier is not None:
        hop['forward_barrier_eV'] = hop['reverse_barrier_eV'] = barrier
        hop['barrier_origin'] = origin + '; one number, taken for both directions'
    else:
        note = 'no barrier on this hop (MigrationGraph computes none; add one with add_data_to_similar_edges)'
        if 'cost' in data:
            note += f"; its cost ({data['cost']}) is not read as a barrier"
        hop['notes'].append(note)
    if species:
        hop['element_changes'] = {species: 1}
        hop['element_changes_origin'] = ('one added atom of the migrating species (a working ion on its own '
                                         'sites; confirm the defect)')
    return hop


def _graph_hops(item, file_name, label):
    species = ''
    structure = _structure(item.get('structure'))
    graphs = ((item.get('m_graph') or {}).get('graphs') or {})
    by_label = {}
    for edges in graphs.get('adjacency') or []:
        for data in edges:
            if isinstance(data, dict) and data.get('hop_label') is not None:
                by_label.setdefault(data['hop_label'], data)
    nodes = graphs.get('nodes') or []
    names = {str(n.get('specie')) for n in nodes if n.get('specie')}
    if len(names) == 1:
        species = names.pop()
    elif structure is not None and len(set(structure[1])) == 1:
        species = structure[1][0]
    return [_graph_hop(file_name, label, data, species, 'pymatgen-analysis-diffusion MigrationGraph')
            for _key, data in sorted(by_label.items())]


def _summary_hops(item, file_name, label):
    species = item.get('migrating_specie') or []
    species = species[0] if len(species) == 1 else ''
    return [_graph_hop(file_name, label, data, species, 'pymatgen-analysis-diffusion MigrationGraph summary')
            for data in item.get('unique_hops') or []]


# --------------------------------------------------------------------------
# the barrier of a hop
# --------------------------------------------------------------------------

BARRIER_SOURCES = ('tool', 'highest_image')
DIRECTIONS = ('max', 'forward', 'reverse')


def hop_barriers(hop, barrier_source='tool'):
    """(forward, reverse) barrier of a hop in eV (None where not known).

    barrier_source 'tool' takes what the tool recorded and falls back on the
    highest image; 'highest_image' takes the highest image energy minus each
    endpoint and falls back on what the tool recorded.
    """
    recorded = (hop.get('forward_barrier_eV'), hop.get('reverse_barrier_eV'))
    images = (hop.get('highest_image_forward_eV'), hop.get('highest_image_reverse_eV'))
    first, second = (recorded, images) if barrier_source == 'tool' else (images, recorded)
    return tuple(a if a is not None else b for a, b in zip(first, second))


def hop_barrier(hop, direction='max', barrier_source='tool'):
    """The barrier used for Em: max(forward, reverse) (transition state minus the lower endpoint), or one direction."""
    forward, reverse = hop_barriers(hop, barrier_source)
    if direction == 'forward':
        return forward
    if direction == 'reverse':
        return reverse
    known = [b for b in (forward, reverse) if b is not None]
    return max(known) if known else None
