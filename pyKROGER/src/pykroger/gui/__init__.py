"""The KROGER windows (MATLAB: core/KROGER_gui*.m, KROGER_loop_viewer.m,
KROGER_plot_extracted.m, D3RP/KROGER_gui_D3RP.m), in tkinter and matplotlib.

    python -m pykroger.gui          (or the command pykroger-gui)

opens the main window, from which every calculation window is opened.  From
Python, ``pykroger.gui.main()`` does the same; the analysis windows can also be
opened on their own: ``open_results('KROGER_results.json')``,
``LoopViewer(results)``.  ``pykroger.gui.workspace`` stands in for the MATLAB
base workspace ("To workspace", "From workspace").  plot_extracted draws any
extracted data set on a matplotlib figure without a window.
"""

from .plot_extracted import plot_extracted  # noqa: F401
from .values import gui_values  # noqa: F401
from .data import workspace  # noqa: F401


def main():
    """Opens the KROGER main window and runs until it is closed."""
    from .main_window import main as run
    run()


def open_results(path):
    """Opens a results file in its analysis window (and runs the window loop when none runs)."""
    import tkinter as tk
    from .open_results import open_results as open_window
    from .widgets import tk_root
    root = tk_root()
    window = open_window(path)
    if window is not None and not getattr(root, 'kroger_mainloop', False):
        window.top.protocol('WM_DELETE_WINDOW', root.destroy)
        root.kroger_mainloop = True
        try:
            root.mainloop()
        except tk.TclError:
            pass
    return window
