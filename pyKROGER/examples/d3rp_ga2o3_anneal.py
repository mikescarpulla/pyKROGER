"""KROGER.D3RP1D: drift-diffusion-reaction simulation of point defects, electrons,
holes and self-trapped holes in a beta-Ga2O3 wafer during an isothermal anneal
(the default scenario of pykroger.d3rp.ga2o3: a 650 um (001) wafer, full
quench from 2073 K in 0.02 atm O2, then 1 h at 1273 K in 1 atm O2).

  - every defect chargestate, e-, h+, STH is a species with its own
    electrochemical potential eta = g + kBT ln(c/N) + q*psi; fluxes are driven
    by grad(eta)
  - Poisson's equation solved fully coupled with all continuity equations
  - reaction network from the rxns database; mass action, reverse rates by
    detailed balance with the KROGER formation energies
  - surfaces: pinned Fermi level + equilibrium with O2 at pO2; Sn cannot leave
  - floating wafer: no external bias or current
Edit the set_* functions of pykroger.d3rp.ga2o3 (or the fields below) to change
the scenario.  Needs the G functions; a few minutes.
(MATLAB: D3RP/D3RP_Ga2O3_Master_Script.m)
"""

import matplotlib.pyplot as plt

import _setup  # noqa: F401
from pykroger.d3rp import D3RP1D, ga2o3
from pykroger.d3rp.plots import plot_results
from pykroger.io import save_json
from pykroger.struct import Struct

# constants, databases and conditions
conditions, defects, rxns = ga2o3.setup()

# run the anneal
result = D3RP1D(conditions, defects, rxns)

# save (results, conditions, defects and rxns kept separately) and plot
save_name = f'D3RP_Ga2O3_T{round(conditions.T_anneal)}K_pO2_{conditions.ambient_left:g}_t{conditions.t_out[-1]:g}s.json'
save_json(save_name, Struct(D3RP_sol=result, conditions=conditions, defects=defects, rxns=rxns))
print(f'Saved results to {save_name}')
plot_results(result, defects, conditions)
plt.show()
