"""python -m pykroger.gui.dasp [DASP run folder, DefectParams.txt or recipe]: the DASP to KROGER converter window
(pykroger.gui.dasp_window)."""

import sys

from .dasp_window import main

if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else None)
