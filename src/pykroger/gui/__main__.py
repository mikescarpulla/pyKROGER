"""python -m pykroger.gui [results file]: the KROGER main window, or the analysis window of a results file."""

import sys

from . import main, open_results

if len(sys.argv) > 1:
    open_results(sys.argv[1])
else:
    main()
