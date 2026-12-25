"""python -m pykroger.gui.defect_import [file] [--program KEY] [--formula F] [--structure FILE]: the converter window
for point-defect programs other than doped (pykroger.gui.defect_import_window).

KEY is one of pymatgen_defects, pydefect, sc_fermi, spinney, defap, pydef, pymatgen_legacy, aiida_defects; without it
the window guesses the program from the file and asks.
"""

import argparse

from .defect_import_window import main


def run(argv=None):
    parser = argparse.ArgumentParser(prog='python -m pykroger.gui.defect_import', description=__doc__.split('\n\n')[0])
    parser.add_argument('file', nargs='?', default=None, help='the program\'s output file (or a saved recipe)')
    parser.add_argument('--program', default=None, help='which program wrote the file')
    parser.add_argument('--formula', default='', help='the host formula (SC-Fermi, Spinney, PyDEF, AiiDA-defects)')
    parser.add_argument('--structure', default='', help='a structure file of the host cell (Spinney, PyDEF)')
    args = parser.parse_args(argv)
    options = None
    if args.program:
        from ..defect_import import READ_OPTIONS
        wanted = READ_OPTIONS.get(args.program, ())
        options = {k: v for k, v in (('formula', args.formula), ('structure_file', args.structure))
                   if k in wanted and v}
    main(args.file, args.program, options)


if __name__ == '__main__':
    run()
