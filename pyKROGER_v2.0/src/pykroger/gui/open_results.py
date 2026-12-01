"""Opens a results file saved by a KROGER window in the window that analyzes it
(MATLAB: core/KROGER_gui_open_results.m):
  results   (loops.loop_calculation: KROGER.EQ, KROGER.FQ, sweeps)  -> LoopViewer
  sol       (KROGER.SQ, KROGER.DK)                                  -> KineticsWindow
  D3RP_sol  (KROGER.D3RP1D)                                         -> D3RPWindow
"""

from ..io import load_json


def open_results(path, parent=None):
    """The analysis window of a results file (.json); returns the window or None."""
    from .d3rp_window import D3RPWindow
    from .kinetics_window import KineticsWindow
    from .loop_viewer import LoopViewer
    loaded = load_json(path)
    if 'dimension_names' in loaded or 'results' in loaded:
        return LoopViewer(path)
    if 'D3RP_sol' in loaded:
        return D3RPWindow(None, path)
    if 'sol' in loaded:
        return KineticsWindow(None, loaded.sol.get('problem', 'SQ'), path)
    message = f'{path} holds no KROGER results (results, sol or D3RP_sol).'
    if parent is not None:
        parent.error(message)
    else:
        print(message)
    return None
