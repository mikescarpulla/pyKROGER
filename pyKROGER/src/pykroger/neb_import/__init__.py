"""NEB migration barriers (atomate2 / emmet, pymatgen NEBAnalysis, pymatgen-analysis-diffusion) for the converters.

read   :func:`read_neb` turns a file or a VASP NEB folder into a plain NEB extract (a list of hops with their
       energies, barriers, moving atom and supercell composition), readable without pymatgen.
match  matches hops to the defects of a converter recipe (doped, DASP, other point-defect programs) and fills
       Em_eV from the barriers (recipe['migration']).
"""

from .match import (apply_migration, candidates, default_migration, element_change_options, em_from_neb, hand_edited,
                    hop_element_changes, hop_status, migration_of, propose_assignments, set_assignments, set_barrier_source,
                    with_migration)
from .read import (BARRIER_SOURCES, DIRECTIONS, NEB_EXTRACT_FORMAT, hop_barrier, hop_barriers, load_neb_extract,
                   merge_neb_extracts, read_neb, save_neb_extract)

__all__ = ['BARRIER_SOURCES', 'DIRECTIONS', 'NEB_EXTRACT_FORMAT', 'apply_migration', 'candidates',
           'default_migration', 'element_change_options', 'em_from_neb', 'hand_edited', 'hop_barrier', 'hop_barriers', 'hop_element_changes',
           'hop_status', 'load_neb_extract', 'merge_neb_extracts', 'migration_of', 'propose_assignments', 'read_neb',
           'save_neb_extract', 'set_assignments', 'set_barrier_source', 'with_migration']
