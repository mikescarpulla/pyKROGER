"""1D isothermal anneal of a CdTe wafer with Te precipitates (solved at every
node): the wafer is equilibrated at 1173 K (Te-rich), quenched to 900 K
(defect totals frozen) and annealed with Te-rich surfaces.  Te interstitials
near the surfaces escape to them and the precipitates there dissolve
(denuded zone); deeper in the wafer the supersaturated Te_i are absorbed by
the precipitates, which coarsen.  Seed precipitates (1e12 cm^-3 of ~1000
atoms) stand in for heterogeneous nucleation sites; homogeneous nucleation
is included as well.  All reaction and precipitate parameters are placeholders.
(MATLAB: D3RP/D3RP_CdTe_Te_precipitates_example.m)
"""

import matplotlib.pyplot as plt
import numpy as np

import _setup  # noqa: F401
from pykroger.d3rp import D3RP1D
from pykroger.d3rp.common import set_solver_defaults
from pykroger.io import save_json
from pykroger.kinetics import kinetic_network, precips_setup
from pykroger.materials import cdte
from pykroger.struct import Struct

# CdTe: native defects with the negative-U intermediates, material and carrier
# parameters, standard reaction network and the Te precipitate definition
conditions, defects, rxns, precips = cdte.kinetic_setup(True)

# anneal, initial state and surfaces: Te-rich ambient with fixed chemical
# potentials [mu_Cd, mu_Te] during growth and at both faces
conditions.T_anneal = 900
conditions.init_mode = 'fullquench'
conditions.T_init = 1173
conditions.ambient_mu_function = 'D3RP_constant_ambient_mu'
conditions.ambient_init = [-0.9, 0]
conditions.ambient_left = [-0.9, 0]
conditions.ambient_right = [-0.9, 0]
conditions.fixed_element_names = []
conditions.fixed_element_concs = []

# geometry, surfaces and solver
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

# Te precipitates: a coarser size grid than the 0D example keeps the 1D run fast
precips.N_explicit = 20
precips.N_max = 1e7
precips.bin_ratio = 1.5
m0 = kinetic_network(defects, conditions, conditions.T_anneal, rxns)
cells0 = precips_setup(precips, m0, defects)[0]
seed = np.zeros(cells0.nz)
seed[(cells0.cell_a <= 1000) & (cells0.cell_b >= 1000)] = 1e12
conditions.precips_init_cells = seed
conditions.precips_k2_other = 0              # other sinks (dislocations), cm^-2

# run
result = D3RP1D(conditions, defects, rxns, precips)
P = result.prof[-1]
iTi = m0.fam_names.index('Te_{I,split}')
for depth in (0, 1, 5, 10, 20, 40, 100):
    j = int(np.argmin(np.abs(P.depth_um - depth)))
    print(f'depth {P.depth_um[j]:6.2f} um: Te_i {P.Cfam[j, iTi]:.3e}  precipitates {P.precips_number[j, 0]:.3e} cm^-3  '
          f'<r> {P.precips_mean_radius_nm[j, 0]:.2f} nm  Te in precipitates {P.precips_units[j, 0]:.3e} cm^-3')
fig, ax = plt.subplots()
ax.semilogy(P.depth_um, P.Cfam[:, iTi], linewidth=1.5, label='Te_i')
ax.semilogy(P.depth_um, np.maximum(P.precips_units[:, 0], 1), '--', linewidth=1.5, label='Te in precipitates')
ax.semilogy(P.depth_um, np.maximum(P.precips_number[:, 0], 1), ':', linewidth=1.5, label='precipitates')
ax.set_xlabel('depth (µm)')
ax.set_ylabel('cm$^{-3}$')
ax.legend(loc='lower right')
ax.set_title(f'CdTe, {conditions.t_out[-1]:g} s at {conditions.T_anneal:g} K after a quench from {conditions.T_init:g} K')
save_json('D3RP_CdTe_Te_precipitates_result.json', Struct(D3RP_sol=result, conditions=conditions, defects=defects, rxns=rxns, precips=precips))
plt.show()
