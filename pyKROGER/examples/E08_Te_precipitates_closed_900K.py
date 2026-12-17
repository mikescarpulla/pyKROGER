"""E08: Te precipitates in a closed CdTe crystal held at 900 K after a jump from 1173 K.

Seeds of 1000 atoms; checks Te conservation, the Gibbs-Thomson solubility of
the ripened precipitates and ripening.  (MATLAB: examples/E08_Te_precipitates_closed_900K.m)"""

import time

import numpy as np

import _setup  # noqa: F401
from pykroger.kinetics import DK, kinetic_equilibrium, kinetic_network, precips_at_T, precips_setup
from pykroger.loops import report_check
from pykroger.materials import cdte

conditions, defects, rxns, precips = cdte.kinetic_setup(False)
conditions.DK_mu_T = 300
conditions.DK_mu = [-0.9, 0]             # Te-rich ambient [mu_Cd mu_Te] (placeholder)
m0 = kinetic_network(defects, conditions, 1173, rxns)
eq0 = kinetic_equilibrium(m0, conditions, 1173, conditions.DK_mu, [], [])
cells0 = precips_setup(precips, m0, defects)
seed = np.zeros(cells0[0].nz)
seed[np.flatnonzero((cells0[0].cell_a <= 1000) & (cells0[0].cell_b >= 1000))] = 1e12
conditions.DK_init = 'user'
conditions.DK_init_c = eq0.c
conditions.DK_init_precips = seed
conditions.DK_time = [0, 1e-6, 1e5]
conditions.DK_T = [1173, 900, 900]
conditions.DK_slab_thickness = np.inf
conditions.DK_t_out = np.concatenate([[0], np.logspace(-6, 5, 45)])
conditions.DK_dT_max = 20
t = time.time()
s = DK(conditions, defects, rxns, precips)
print(f'closed 900 K hold with seeds: {time.time() - t:.1f} s, {s.nsteps} steps, {s.nrejected} rejected')
iTe = s.element_names.index('Te')
Te_total = s.element_totals_defects[iTe] + s.element_totals_precips[iTe]
report_check('Te (defects + precipitates): max rel. change', np.max(np.abs(Te_total - Te_total[0])) / abs(Te_total[0]), 1e-7)
iTi = s.fam_names.index('Te_{I,split}')
Teq = s.c_equilibrium[[n.startswith('Te_{I') for n in s.names], -1].sum()
data = precips_at_T(cells0, precips, kinetic_network(defects, conditions, 900, rxns), conditions, 900)
Nm = s.precips_mean_size[0, -1]
GT = np.exp((2 / 3) * data[0].A1g * Nm ** (-1 / 3) / (conditions.kB * 900))
print(f'Te_i: start {s.Cfam[iTi, 0]:.3e}, end {s.Cfam[iTi, -1]:.3e} cm^-3; solubility {Teq:.3e}, x Gibbs-Thomson at <N> = {Nm:.3g}: {Teq * GT:.3e}')
report_check('|ln(Te_i / (solubility x Gibbs-Thomson))|', abs(np.log(s.Cfam[iTi, -1] / (Teq * GT))), 0.1)
print(f'precipitates: {s.precips_number[0, 1]:.3e} -> {s.precips_number[0, -1]:.3e} cm^-3, mean radius {s.precips_mean_radius_nm[0, -1]:.2f} nm at 1e5 s')
report_check('ripening: N(end)/N(start) (must be < 0.1)', s.precips_number[0, -1] / s.precips_number[0, 1], 0.1)
