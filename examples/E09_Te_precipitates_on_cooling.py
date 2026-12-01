"""E09: Te precipitates in CdTe on cooling 1173 -> 300 K in 873 s (Te-rich): a 2 um
film loses its excess Te to the surfaces; a 2 mm wafer precipitates it.
(MATLAB: examples/E09_Te_precipitates_on_cooling.m; a few minutes)"""

import numpy as np

import _setup  # noqa: F401
from pykroger.kinetics import SQ
from pykroger.loops import report_check
from pykroger.materials import cdte

conditions, defects, rxns, precips = cdte.kinetic_setup(False)
conditions.SQ_mu_T = 300
conditions.SQ_mu = [-0.9, 0]
Te_i_end, units_end = [], []
for label, L, with_precips in (('L = 2 um, precipitation on', 2e-4, True), ('L = 2 mm, precipitation on', 0.2, True),
                               ('L = 2 mm, precipitation off', 0.2, False)):
    c = conditions.copy()
    c.SQ_time = [0, 873]
    c.SQ_T = [1173, 300]
    c.SQ_slab_thickness = L
    c.SQ_t_out = np.linspace(0, 873, 98)
    c.DK_equilibrium_flag = 'On'
    s = SQ(c, defects, rxns, precips if with_precips else None)
    iTi = s.fam_names.index('Te_{I,split}')
    Te_i_end.append(s.Cfam[iTi, -1])
    units_end.append(s.precips_units[0, -1] if with_precips else 0.0)
    print(f'\n{label}: {s.nsteps} steps, {s.nrejected} rejected; at 300 K Te_i {s.Cfam[iTi, -1]:.3e} cm^-3')
    if with_precips:
        print(f'   precipitates {s.precips_number[0, -1]:.3e} cm^-3, mean radius {s.precips_mean_radius_nm[0, -1]:.2f} nm')
report_check('2 um film: Te in precipitates / Te_i quenched in a 2 mm wafer', units_end[0] / Te_i_end[2], 1e-3)
report_check('2 mm wafer: Te_i(with precipitates)/Te_i(without) must be < 0.99', Te_i_end[1] / Te_i_end[2], 0.99)
