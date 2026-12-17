"""E12: KROGER.D3RP1D with precipitates.  A 200 um CdTe wafer, quenched from
equilibrium at 1173 K (Te-rich), annealed at 900 K for 1000 s with 1e12
cm^-3 seed Te precipitates of ~1000 atoms.  Near the surfaces Te_i escape and
the precipitates dissolve (a denuded zone); in the interior the
precipitates take up the excess Te_i.  Placeholder CdTe parameters.
Expected: precipitates dissolved within ~10 um of the surface, coarsened but
kept in the interior.
(MATLAB: examples/E12_D3RP_CdTe_denuded_zone.m)
"""

import time

import numpy as np

import _setup  # noqa: F401
from pykroger.d3rp import D3RP1D
from pykroger.d3rp.common import set_solver_defaults
from pykroger.kinetics import kinetic_network, precips_setup
from pykroger.loops import report_check
from pykroger.materials import cdte

conditions, defects, rxns, precips = cdte.kinetic_setup(False)
set_solver_defaults(conditions)
conditions.thickness_um = 200
conditions.mesh_h0_nm = 1
conditions.mesh_ratio = 1.15
conditions.mesh_hmax_um = 5
conditions.symmetry_flag = 'On'
conditions.EFs_ref = 'bulk'
conditions.EFs_left_eV = 0
conditions.EFs_right_eV = 0
conditions.surface_exchange_flag = 'Dirichlet'
conditions.surface_velocity_cm_s = 1
conditions.surface_growth_flag = 'Off'
conditions.t_out = np.logspace(-6, 3, 19)
conditions.solver.verbose = 0
conditions.T_anneal = 900
conditions.ambient_mu_function = 'D3RP_constant_ambient_mu'
conditions.ambient_left = [-0.9, 0]
conditions.ambient_right = [-0.9, 0]
conditions.ambient_init = [-0.9, 0]
conditions.init_mode = 'fullquench'
conditions.T_init = 1173
conditions.fixed_element_names = []
conditions.fixed_element_concs = []
precips.N_explicit = 20
precips.N_max = 1e7
precips.bin_ratio = 1.5
m0 = kinetic_network(defects, conditions, 900, rxns)
cells0 = precips_setup(precips, m0, defects)[0]
seed = np.zeros(cells0.nz)
seed[(cells0.cell_a <= 1000) & (cells0.cell_b >= 1000)] = 1e12
conditions.precips_init_cells = seed
tic = time.time()
sol = D3RP1D(conditions, defects, rxns, precips)
print(f'1D CdTe at 900 K with Te precipitates: {time.time() - tic:.0f} s, {sol.nsteps} steps')
P = sol.prof[-1]
iTi = m0.fam_names.index('Te_{I,split}')
d = P.depth_um
for depth in (0, 1, 5, 10, 20, 40, 60, 100):
    j = int(np.argmin(np.abs(d - depth)))
    print(f'  depth {d[j]:6.2f} um: Te_i {P.Cfam[j, iTi]:.3e}  precipitates {P.precips_number[j, 0]:.3e} cm^-3  '
          f'<r> {P.precips_mean_radius_nm[j, 0]:.2f} nm  Te in precipitates {P.precips_units[j, 0]:.3e}')
js = int(np.argmin(np.abs(d - 0)))
jc = int(np.argmin(np.abs(d - 100)))
report_check('denuded: Te in precipitate at the surface / at the centre', P.precips_units[js, 0] / P.precips_units[jc, 0], 1e-2)
report_check('interior keeps precipitates: |ln(N_precips(centre)/1e12)| < ln 10', abs(np.log(P.precips_number[jc, 0] / 1e12)), np.log(10))
