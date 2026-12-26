"""python -m pykroger.neb_import FILE [FILE ...] [--host FORMULA] [--extract OUT.json]: lists the NEB hops of files.

FILE is an atomate2 / emmet JSON (NebResult, NebTaskDoc, NebPathwayResult, a jobflow job document or a JSONStore
list of them), a pymatgen NEBAnalysis JSON, a pymatgen-analysis-diffusion MigrationGraph JSON or summary, or a VASP
NEB folder (needs pymatgen).  With --host the element changes of each hop are worked out against that host formula;
--extract writes the NEB extract (JSON, format "KROGER NEB extract 1") that the converter windows and KROGER's
KROGER_NEB_barriers.m read.
"""

import argparse
import sys

from .match import hop_element_changes
from .read import hop_barriers, merge_neb_extracts, read_neb, save_neb_extract


def _text(value, form='{:.4f}'):
    return '-' if value is None else form.format(value)


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m pykroger.neb_import', description=__doc__.split('\n\n')[0])
    parser.add_argument('files', nargs='+', help='NEB files or VASP NEB folders')
    parser.add_argument('--host', default='', help='host formula, e.g. CdTe, for the element changes of each hop')
    parser.add_argument('--extract', default='', help='write the NEB extract (JSON) here')
    args = parser.parse_args(argv)
    extract = merge_neb_extracts([read_neb(path) for path in args.files])
    for hop in extract['hops']:
        forward, reverse = hop_barriers(hop)
        print(hop['hop_id'])
        print(f"  {hop['document_class']} ({hop['tool']})")
        print(f"  moving atom {hop['moving_element'] or '-'}, moved {_text(hop['moving_distance_A'], '{:.3f}')} A; "
              f"supercell {hop['supercell_composition'] or '-'}; charge "
              f"{'-' if hop['structure_charge'] is None else hop['structure_charge']}")
        print(f'  barrier forward {_text(forward)} eV, reverse {_text(reverse)} eV'
              + (f" ({hop['barrier_origin']})" if hop['barrier_origin'] else ''))
        if args.host:
            changes, origin = hop_element_changes(hop, args.host)
            print(f'  element changes {changes if changes is not None else "-"} ({origin})')
        for note in hop['notes']:
            print(f'  note: {note}')
    if args.extract:
        save_neb_extract(args.extract, extract)
        print(f"wrote {args.extract} ({len(extract['hops'])} hops)")
    return 0


if __name__ == '__main__':
    sys.exit(main())
