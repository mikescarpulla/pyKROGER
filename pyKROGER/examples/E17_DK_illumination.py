"""E17: illumination of CdTe at 300 K (trap photoionization and band-to-band generation).

Needs the dbt optics package (a Python version importable as ``dbt``), which
is not part of pyKROGER.  (MATLAB: examples/E17_DK_illumination.m)"""

import numpy as np

import _setup  # noqa: F401
from pykroger.kinetics import DK, DK_light_rates, kinetic_network
from pykroger.loops import report_check
from pykroger.materials import cdte

try:
    import dbt  # noqa: F401
except ImportError:
    raise SystemExit('E17 needs the dbt optics package (Python version importable as dbt)')

conditions, defects, rxns, _ = cdte.kinetic_setup(True)
params = cdte.dbt_params()
params.light.gauss_tot_flux = 1e12
params.light.gauss_center = 2.0
conditions.DK_time = [0, 1e7]
conditions.DK_T = 300
conditions.DK_mu_T = 300
conditions.DK_mu = [-0.9, 0]
conditions.DK_slab_thickness = np.inf
conditions.DK_init = 'equilibrium'
conditions.DK_equilibrium_flag = 'Off'
conditions.DK_band_to_band = 'On'
conditions.DK_optical_transitions = [dict(occupied='V_{Cd}^{-2}', empty='V_{Cd}^{-1}'), dict(occupied='Te_{Cd}^{0}', empty='Te_{Cd}^{+1}')]
conditions.DK_light_time = [0, 100, 100 + 1e-6]
conditions.DK_light_intensity = [1, 1, 0]
conditions.DK_t_out = np.concatenate([[0], np.logspace(-6, 1.9, 32), [100], 100 + np.logspace(-6, np.log10(1e7 - 100), 40)])
sol = DK(conditions, defects, rxns, None, params)
direct = DK_light_rates(kinetic_network(defects, conditions, 300, rxns), conditions, 300, params, conditions.DK_optical_transitions, True)
report_check('(1) G_band_to_band / DK_light_rates - 1', abs(sol.optical.G_band_to_band[0] / direct.G_band_to_band - 1), 1e-12)
ie, ih = sol.names.index('e^{-}'), sol.names.index('h^{+}')
lit = np.flatnonzero(sol.t <= 100)
i_half = int(np.argmin(np.abs(sol.t - 50)))
report_check('(2) steady state: rel. change of n from t = 50 s to 100 s', abs(sol.c[ie, lit[-1]] / sol.c[ie, i_half] - 1), 1e-6)
report_check('(3) max |net charge| / (n + p)', np.max(np.abs(sol.q @ sol.c) / (sol.c[ie] + sol.c[ih])), 1e-6)
report_check('(4) photoconductivity: n(dark)/n(lit) (must be < 1)', sol.c[ie, 0] / sol.c[ie, lit[-1]], 1)
relevant = sol.c[:, 0] > 1e-2
report_check('(5) 1e7 s after the light: max |ln(c/c_dark)|', np.max(np.abs(np.log(sol.c[relevant, -1] / sol.c[relevant, 0]))), 1e-2)
