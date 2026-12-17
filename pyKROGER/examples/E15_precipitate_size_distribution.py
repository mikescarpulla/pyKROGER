"""E15: size distribution of Te precipitates in CdTe cooled 1173 -> 900 K in 27.3 s,
exported as a histogram.  (MATLAB: examples/E15_precipitate_size_distribution.m)"""

import os
import tempfile

import numpy as np

import _setup  # noqa: F401
from pykroger.kinetics import SQ, ambient_mu_table, kinetic_network, precips_setup, precips_size_distribution
from pykroger.loops import loop_export, report_check
from pykroger.materials import cdte
from pykroger.struct import Struct

conditions, defects, rxns, precips = cdte.kinetic_setup(True)
conditions.SQ_time = [0, 27.3]
conditions.SQ_T = [1173, 900]
conditions.SQ_t_out = np.linspace(0, 27.3, 28)
conditions.ambient_mu_function = 'D3RP_constant_ambient_mu'
conditions.SQ_mu_T = [900, 1173]
conditions.SQ_mu = ambient_mu_table(conditions.SQ_mu_T, [-0.9, 0], conditions, defects)
conditions.SQ_slab_thickness = 0.2
cells = precips_setup(precips, kinetic_network(defects, conditions, 1173, rxns), defects)
seed = np.zeros(cells[0].nz)
seed[np.flatnonzero((cells[0].cell_a <= 1000) & (cells[0].cell_b >= 1000))[0]] = 1e10
conditions.SQ_init_precips = seed
sol = SQ(conditions, defects, rxns, precips)
print(f'{sol.nsteps} steps; at {sol.T[-1]:.0f} K: {sol.precips_number[0, -1]:.3e} precipitates/cm^3, mean radius {sol.precips_mean_radius_nm[0, -1]:.3f} nm')
dist = precips_size_distribution(sol.precips_size_grid, sol.z[:, -1])
report_check('(1) histogram total / precips_number - 1', abs(dist.number_total / sol.precips_number[0, -1] - 1), 1e-12)
report_check('(2) atoms in the histogram / precips_units - 1', abs(dist.units_total / sol.precips_units[0, -1] - 1), 1e-12)
widths = dist.radius_upper_nm - dist.radius_lower_nm
report_check('(3) integral of number per nm / number - 1', abs(np.sum(dist.number_per_nm * widths) / dist.number_total - 1), 1e-12)
histogram = Struct(data=dist.number_per_cell, axis_names=['radius'], axis_units=['nm'], axis_values=[dist.radius_center_nm],
                   bin_lower=dist.radius_lower_nm, bin_upper=dist.radius_upper_nm, fixed_names=['T'], fixed_values=[sol.T[-1]],
                   separate_items=False, label='Te precipitates per size cell', units='cm^-3')
histogram['items'] = [dist.name]
text_file = os.path.join(tempfile.gettempdir(), 'KROGER_Te_precipitate_histogram.txt')
loop_export(histogram, text_file)
lines = [line for line in open(text_file).read().splitlines() if line and not line.startswith('%')]
report_check('(4) exported bins (missing)', dist.number_per_cell.size - len(lines), 0)
print(f'Histogram written to {text_file}')
