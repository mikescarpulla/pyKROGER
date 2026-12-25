"""Reading pymatgen-analysis-defects output (Shen et al., J. Open Source Softw. 9, 5941 (2024),
https://github.com/materialsproject/pymatgen-analysis-defects; also the defect
workflows of atomate2, which store these objects).

Files: a JSON file (monty dumpfn, .json or .json.gz) holding a
FormationEnergyDiagram, a MultiFormationEnergyDiagram, or a list or dict of
them.  Reading it needs pymatgen-analysis-defects (pip install
pymatgen-analysis-defects); the saved extract does not.

What it gives: for each DefectEntry the defect (Vacancy, Substitution,
Interstitial or DefectComplex with its parts), charge state, supercell
energy, corrections, the defect's multiplicity in the bulk cell; for each
diagram the VBM, band gap, phase-diagram entries (from which pymatgen takes
the elemental reference energies and the chemical potential limits of the
bulk phase).  The converter takes the formation energy at EF = VBM with
every element at its reference (FormationEnergyDiagram._vbm_formation_energy
with all chemical potentials zero), the sites from the bulk cell, the limits
as KROGER chemical potential conditions.
What it does not give: spin or orientational degeneracies (pymatgen's
concentration is multiplicity x Fermi-Dirac of the formation energy), the
dielectric constant used in the corrections (asked on the Host material
tab), migration (pymatgen-analysis-defects has none; the separate package
pymatgen-analysis-diffusion finds paths for NEB but computes no barriers).
"""

import contextlib
import io
import warnings

import numpy as np

from .common import (dilute_reference, new_entry, new_extract, new_host, site_class_of, sites_from_structure)

PROGRAM = {
    'key': 'pymatgen_defects',
    'title': 'pymatgen-analysis-defects (and atomate2)',
    'url': 'https://github.com/materialsproject/pymatgen-analysis-defects',
    'patterns': ('*.json', '*.json.gz'),
    'file_kind': 'JSON of FormationEnergyDiagram / MultiFormationEnergyDiagram objects (monty dumpfn)',
    'needs': 'pymatgen-analysis-defects',
    'energy_reference': 'elemental',
    'gives': ('defects with their sites and parts (DefectComplex), charge states, formation energies relative to the '
              'elemental references (from the phase diagram entries) with corrections, multiplicities, VBM, band '
              'gap, chemical potential limits of the bulk phase, the bulk cell'),
    'migration': ('No.  pymatgen-analysis-defects computes formation energies, corrections and configuration '
                  'coordinate diagrams; migration paths are in the separate pymatgen-analysis-diffusion, which '
                  'makes NEB start paths but computes no barriers.'),
    'complexes': ('Yes, when the defect is a DefectComplex: it keeps the list of its point defects, and the '
                  'converter matches them to the defects of the database.  With more or fewer than two parts, or '
                  'parts not in the database, you choose the two constituents.'),
}


def _diagrams(obj):
    """FormationEnergyDiagrams of whatever the file holds."""
    from pymatgen.analysis.defects.thermo import FormationEnergyDiagram, MultiFormationEnergyDiagram
    if isinstance(obj, FormationEnergyDiagram):
        return [obj]
    if isinstance(obj, MultiFormationEnergyDiagram):
        return list(obj.formation_energy_diagrams)
    if isinstance(obj, dict):
        obj = list(obj.values())
    if isinstance(obj, (list, tuple)):
        out = []
        for item in obj:
            out.extend(_diagrams(item))
        return out
    raise ValueError(f'expected FormationEnergyDiagram objects, found {type(obj).__name__}')


def _element_changes(defect):
    return {str(getattr(k, 'symbol', k)): int(v) for k, v in defect.element_changes.items() if int(v) != 0}


def _kind(defect):
    """'Vacancy', 'Substitution', 'Interstitial' or 'Complex' (DefectComplex has no DefectType of its own)."""
    if getattr(defect, 'defects', None):
        return 'Complex'
    return defect.defect_type.name


def _multiplicity(defect):
    """The defect's multiplicity in the bulk cell (a DefectComplex read back from JSON may not store it)."""
    value = getattr(defect, 'multiplicity', None)
    if value is None:
        try:
            value = defect.get_multiplicity()
        except Exception:  # pymatgen cannot count it: 1, reported in the notes
            value = 1
    return float(value)


def _parts(defect):
    out = []
    for part in getattr(defect, 'defects', None) or []:
        kind = _kind(part)
        site = part.site.specie.symbol if kind != 'Interstitial' else ''
        if kind == 'Vacancy':
            site = [el for el, n in _element_changes(part).items() if n < 0][0]
        elif kind == 'Substitution':
            site = [el for el, n in _element_changes(part).items() if n < 0][0]
        out.append({'defect_type': kind, 'site_element': site, 'element_changes': _element_changes(part),
                    'name': part.name})
    return out


def read(path, reference_T=1000.0, reference_fermi_level=None):
    """The extract of a JSON file of pymatgen-analysis-defects formation energy diagrams."""
    from monty.serialization import loadfn
    try:
        import pymatgen.analysis.defects  # noqa: F401
    except ImportError as error:
        raise ImportError('Reading pymatgen-analysis-defects files needs it: pip install pymatgen-analysis-defects; a '
                          'saved extract needs only pyKROGER.') from error
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter('ignore')
        diagrams = _diagrams(loadfn(path))
    if not diagrams:
        raise ValueError(f'{path} holds no formation energy diagrams')
    bulk = diagrams[0].defect_entries[0].defect.structure
    sites, classes, space_group, conventional = sites_from_structure(bulk)
    volume = bulk.volume
    for site in sites:
        site['density_cm3'] = site['multiplicity'] / (volume * 1e-24)
    entries = []
    names_seen = {}
    limits = {}
    for d, fed in enumerate(diagrams):
        zero = {el: 0.0 for el in fed.chempot_diagram.elements}
        for limit in fed.chempot_limits:
            values = {str(el): round(float(v), 10) for el, v in limit.items()}
            if values not in limits.values():
                limits[f'limit {len(limits) + 1}'] = values
        defect = fed.defect_entries[0].defect
        base = defect.name
        names_seen[base] = names_seen.get(base, 0) + 1
        group = base if names_seen[base] == 1 else f'{base}_{names_seen[base]}'
        kind = _kind(defect)
        changes = _element_changes(defect)
        site_class = None
        site_element = ''
        if kind in ('Vacancy', 'Substitution'):
            site_class, _distance = site_class_of(bulk, classes, defect.site.frac_coords)
            site_element = sites[site_class]['element'] if site_class is not None else ''
        if kind == 'Interstitial':
            element = [el for el, n in changes.items() if n > 0][0]
            group = f'{element}_i_{names_seen[base]}' if names_seen[base] > 1 else f'{element}_i'
        for entry in fed.defect_entries:
            with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
                warnings.simplefilter('ignore')
                E = float(fed._vbm_formation_energy(entry, zero))
            entries.append(new_entry(
                f'{group} q={entry.charge_state:+d}', group, entry.charge_state, E, defect_type=kind,
                element_changes=changes, site_element=site_element, site_class=site_class,
                multiplicity=_multiplicity(entry.defect), sites_per_cell=_multiplicity(entry.defect),
                complex_parts=_parts(entry.defect), corrections=entry.corrections, diagram=d))
    first = diagrams[0]
    gap = first.band_gap
    host = new_host(bulk.composition.reduced_formula, [el.symbol for el in bulk.composition.elements], 'elemental',
                    volume, gap, 0.0, chempot_limits=limits, sites=sites, space_group=space_group,
                    lattice_constants=list(conventional.lattice.abc), lattice_angles=list(conventional.lattice.angles))
    host['el_refs_dft'] = {str(el): float(v) for el, v in first.dft_energies.items()}
    reference = None
    if gap is not None:
        EF = 0.5 * gap if reference_fermi_level is None else float(reference_fermi_level)
        reference = dilute_reference(
            entries, reference_T, EF, list(limits),
            lambda e, limit: e['E_abs_mu0_eV'] - sum(n * limits[limit].get(el, 0.0)
                                                     for el, n in e['element_changes'].items()),
            lambda e: e['multiplicity'] / (volume * 1e-24))
    notes = [f'{len(diagrams)} formation energy diagrams, {len(entries)} charge states; bulk cell {volume:.4g} A^3 '
             f'({bulk.composition.reduced_formula}, {space_group}).',
             'pymatgen-analysis-defects gives no spin or orientational degeneracy: both are 1 (multiplicity only).']
    return new_extract('pymatgen-analysis-defects', path, host, entries, reference=reference,
                       version=_version(), answers={'migration': PROGRAM['migration'],
                                                    'complexes': PROGRAM['complexes']}, notes=notes)


def _version():
    try:
        from importlib.metadata import version
        return version('pymatgen-analysis-defects')
    except Exception:
        return ''


def check_with_pymatgen(path, extract, T=None, EF=None):
    """pymatgen's own total concentration of each defect (lowest charge state, Fermi-Dirac) at the first limit.

    For tests: {group: cm^-3}; compare with the sum over the converted charge
    states only where one charge state dominates.
    """
    from monty.serialization import loadfn
    diagrams = _diagrams(loadfn(path))
    reference = extract['reference_concentrations']
    T = T or reference['T_K']
    EF = reference['fermi_level_eV'] if EF is None else EF
    volume = extract['host']['primitive_volume_A3'] * 1e-24
    out = {}
    for fed in diagrams:
        if _kind(fed.defect_entries[0].defect) == 'Complex':
            continue
        limit = fed.chempot_limits[0]
        out[fed.defect_entries[0].defect.name] = float(np.asarray(fed.get_concentration(EF, limit, T))) / volume
    return out
