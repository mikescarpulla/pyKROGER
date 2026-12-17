"""CdTe cooled at 1 K/s from 1173 K (Te-rich): Te interstitials and Te precipitates for a
2 mm wafer and a 2 um film, with and without precipitation and seeds.
(MATLAB: examples/KROGER_SQ_CdTe_Te_precipitates_script.m)"""

import matplotlib.pyplot as plt
import numpy as np

import _setup  # noqa: F401
from pykroger.kinetics import SQ, kinetic_network, precips_setup
from pykroger.materials import cdte

conditions, defects, rxns, precips = cdte.kinetic_setup(True)
conditions.SQ_time = [0, 873]
conditions.SQ_T = [1173, 300]
conditions.SQ_t_out = np.linspace(0, 873, 98)
conditions.SQ_mu_T = 300
conditions.SQ_mu = [-0.9, 0]
cells0 = precips_setup(precips, kinetic_network(defects, conditions, 1173, rxns), defects)
seed = np.zeros(cells0[0].nz)
seed[np.flatnonzero((cells0[0].cell_a <= 1000) & (cells0[0].cell_b >= 1000))] = 1e10
cases = [('2 mm wafer, no precipitates', 0.2, False, None), ('2 mm wafer, homogeneous nucleation', 0.2, True, None),
         ('2 mm wafer, 1e10 cm^-3 seeds', 0.2, True, seed), ('2 um film, 1e10 cm^-3 seeds', 2e-4, True, seed)]
results = []
for label, L, with_precips, init in cases:
    c = conditions.copy()
    c.SQ_slab_thickness = L
    c.SQ_init_precips = init
    s = SQ(c, defects, rxns, precips if with_precips else None)
    iTi = s.fam_names.index('Te_{I,split}')
    line = f'{label:<36s} final Te_i {s.Cfam[iTi, -1]:.3e} cm^-3'
    if with_precips:
        line += (f', precipitates {s.precips_number[0, -1]:.3e} cm^-3, <r> {s.precips_mean_radius_nm[0, -1]:.2f} nm, '
                 f'Te in precipitates {s.precips_units[0, -1]:.3e} cm^-3')
    print(line)
    results.append(s)
fig, ax = plt.subplots()
for (label, _, with_precips, _), s in zip(cases, results):
    ax.semilogy(s.T, s.Cfam[s.fam_names.index('Te_{I,split}')], linewidth=1.5, label='Te_i: ' + label)
    if with_precips:
        ax.semilogy(s.T, np.maximum(s.precips_units[0], 1), '--', linewidth=1.5, label='Te in precipitates: ' + label)
iTeq = [k for k, n in enumerate(results[0].names) if n.startswith('Te_{I')]
ax.semilogy(results[0].T, results[0].c_equilibrium[iTeq].sum(axis=0), 'k:', linewidth=1.5, label='Te_i solubility (equilibrium)')
ax.invert_xaxis()
ax.set_xlabel('T (K)')
ax.set_ylabel('cm$^{-3}$')
ax.legend(fontsize='x-small', loc='lower left')
ax.set_title('CdTe cooled at 1 K/s from 1173 K, Te-rich')
plt.show()
