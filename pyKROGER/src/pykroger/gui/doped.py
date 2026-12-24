"""python -m pykroger.gui.doped [doped file or recipe]: the doped to KROGER converter window (pykroger.gui.doped_window)."""

import sys

from .doped_window import main

if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else None)
