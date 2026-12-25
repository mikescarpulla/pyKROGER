"""Converting the output of point-defect programs into KROGER files.

One reader per program turns its files into an extract (pykroger.defect_import.common), and the doped converter's
mapping (pykroger.doped_import.convert) makes the KROGER defect database and material file from it:

    from pykroger.defect_import import PROGRAMS, read_file, common
    extract = read_file('pydefect', 'defect_energy_summary.json')
    recipe = common.default_recipe(extract)        # every automatic choice
    recipe['defects']['V_{O}']['D0_cm2_s'] = 1e-3  # ... the user's inputs
    defects, material, log = common.build(extract, recipe)

The window pykroger.gui.defect_import_window (python -m pykroger.gui.defect_import) asks for every input the
program does not give; ``python -m pykroger.defect_import recipe.json [folder]`` rebuilds the files of a saved
recipe.  PROGRAMS says, for each program, what its files give, whether it computes migration paths or barriers,
and whether it records the constituents of complexes (from each program's own documentation and source).
doped has its own converter (pykroger.doped_import); DASP has a separate one.
"""

from . import (aiida_defects_reader, common, defap, pydef_reader, pydefect_reader, pymatgen_defects,  # noqa: F401
               pymatgen_legacy, sc_fermi, spinney_reader)

_MODULES = (pymatgen_defects, pydefect_reader, sc_fermi, spinney_reader, defap, pydef_reader, pymatgen_legacy,
            aiida_defects_reader)

PROGRAMS = {module.PROGRAM['key']: dict(module.PROGRAM, reader=module) for module in _MODULES}

#: options each reader takes besides the file (asked for by the window before reading)
READ_OPTIONS = {
    'sc_fermi': ('formula',),
    'spinney': ('formula', 'structure_file'),
    'pydef': ('formula', 'structure_file'),
    'aiida_defects': ('formula',),
}


def read_file(program, path, **options):
    """The extract of a program's file (program: a key of PROGRAMS)."""
    if program not in PROGRAMS:
        raise ValueError(f'unknown program {program}; one of {", ".join(PROGRAMS)}')
    extract = PROGRAMS[program]['reader'].read(path, **options)
    extract['reader'] = program
    extract['read_options'] = {k: v for k, v in options.items() if v not in (None, '')}
    return extract


def guess_program(path):
    """The program whose file this most likely is (from the name and the first bytes), or ''."""
    import gzip
    import os
    name = os.path.basename(str(path)).lower()
    if name.endswith('.input') or name.endswith('.defects'):
        return 'defap'
    if name == 'defect_energy_summary.json':
        return 'pydefect'
    if name.startswith('input-fermi') or name.endswith(('.yaml', '.yml')):
        return 'sc_fermi'
    try:
        opener = gzip.open if name.endswith('.gz') else open
        with opener(path, 'rt', encoding='utf-8', errors='replace') as handle:
            head = handle.read(20000)
    except OSError:
        return ''
    if 'FormationEnergyDiagram' in head or 'pymatgen.analysis.defects.thermo' in head:
        return 'pymatgen_defects'
    if '"uncorrected_energy"' in head or 'DefectPhaseDiagram' in head:
        return 'pymatgen_legacy'
    if '"defect_energies"' in head and '"rel_chem_pots"' in head:
        return 'pydefect'
    if '"defect_formation_energy"' in head and '"defect_info"' in head:
        return 'aiida_defects'
    if 'DEFECT CELLS' in head:
        return 'pydef'
    if 'Form Ene' in head:
        return 'spinney'
    return ''
