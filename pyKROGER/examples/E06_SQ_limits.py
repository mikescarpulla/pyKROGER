"""E06: two limits of kinetic sequential quenching (KROGER.SQ) in beta-Ga2O3.

(A) no sinks and only carrier reactions: family totals are conserved and the
end state is the full quench of the starting totals; (B) dense sinks (L = 10 nm):
the crystal follows the equilibrium with the ambient.  Needs the G functions.
(MATLAB: examples/E06_SQ_limits.m)"""

import numpy as np

import _setup  # noqa: F401
from pykroger.d3rp import ga2o3
from pykroger.kinetics import SQ, ambient_mu_table, kinetic_fullquench, kinetic_network
from pykroger.loops import report_check

conditions, defects, rxns = ga2o3.setup()
conditions.SQ_mu_T = np.linspace(400, 1300, 46)
conditions.SQ_mu = ambient_mu_table(conditions.SQ_mu_T, 1, conditions, defects)   # O2 at 1 atm, Sn conserved

rA = rxns.copy()
carrier_categories = ('SRH_e', 'SRH_h', 'band_to_band', 'self_trapping', 'polaron_recombination')
rA.open_rxns = rA.open_rxns & np.array([c in carrier_categories for c in rA.rxn_category])
cA = conditions.copy()
cA.SQ_time = [0, 1000]
cA.SQ_T = [1273.15, 700]
cA.SQ_t_out = np.linspace(0, 1000, 11)
cA.SQ_slab_thickness = np.inf
s = SQ(cA, defects, rA, None)
print(f'(A) no sinks, carrier reactions only: {s.nsteps} steps, {s.nrejected} rejected')
fq = kinetic_fullquench(kinetic_network(defects, cA, 700, rA), cA, 700, s.Cfam[:, 0])
big = fq.c > 1e5
report_check('family totals conserved: max rel. change', np.max(np.abs(s.Cfam[:, -1] - s.Cfam[:, 0]) / np.maximum(s.Cfam[:, 0], 1)), 1e-9)
report_check('end state vs full quench at 700 K: max rel. diff (c > 1e5)', np.max(np.abs(s.c[big, -1] - fq.c[big]) / fq.c[big]), 1e-4)
report_check('|EF - EF(full quench)| (eV)', abs(s.EF[-1] - fq.EF), 1e-5)

cB = conditions.copy()
cB.SQ_time = [0, 1000]
cB.SQ_T = [1273.15, 1000]
cB.SQ_t_out = [0, 1, 10, 100, 1000]
cB.SQ_slab_thickness = 1e-6
s = SQ(cB, defects, rxns, None)
print(f'\n(B) L = 10 nm: {s.nsteps} steps, {s.nrejected} rejected')
m = kinetic_network(defects, cB, 1000, rxns)
report_check('|EF - EF(equilibrium)| at 1000 K (eV)', abs(s.EF[-1] - s.EF_equilibrium[-1]), 1e-3)
d = np.abs(np.log(s.c[:, -1] / s.c_equilibrium[:, -1]))
d[~(s.c_equilibrium[:, -1] > 1e8)] = 0
mobile = np.zeros(m.Ns, dtype=bool)
for members in m.fam_members:
    mobile[members] = np.any(m.D[members] > 0)
report_check('mobile species: max |ln(c/c_eq)| (c_eq > 1e8)', np.max(d[mobile]), 0.05)
