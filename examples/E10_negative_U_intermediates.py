"""E10: negative-U centers (V_Te, Te_Cd in CdTe) need their metastable middle chargestate
for one-carrier capture/emission (defects_db_insert_intermediates).
(MATLAB: examples/E10_negative_U_intermediates.m)"""

import numpy as np

import _setup  # noqa: F401
from pykroger.kinetics import SQ, kinetic_equilibrium, kinetic_fullquench, kinetic_network
from pykroger.loops import report_check
from pykroger.materials import cdte

conditions, d0, r0, _ = cdte.kinetic_setup(False)
_, d1, r1, _ = cdte.kinetic_setup(True)
new = sorted(set(d1.cs_names) - set(d0.cs_names))
print('(1) inserted chargestates (U = -0.3 eV)')
for name in new:
    j = d1.cs_names.index(name)
    print(f'    {name:<16s} q = {int(d1.cs_q[j]):+d}, E_form(EF = 0) = {d1.cs_Eform[j]:.3f} eV')
print(f'    reactions: {r0.num_rxns} without, {r1.num_rxns} with intermediates')
report_check('two chargestates inserted (|count - 2|)', abs(len(new) - 2), 0)
print('\n(2) equilibrium, Te-rich ambient')
for T in (600, 900, 1173):
    e0 = kinetic_equilibrium(kinetic_network(d0, conditions, T, r0), conditions, T, [-0.9, 0], [], [])
    e1 = kinetic_equilibrium(kinetic_network(d1, conditions, T, r1), conditions, T, [-0.9, 0], [], [])
    report_check(f'|dEF| at {T} K (eV)', abs(e1.EF - e0.EF), 2e-3)
print('\n(3) cooling 1173 -> 673 K in 500 s, Cd-rich')
deviations = []
for label, d, r in (('without intermediates', d0, r0), ('with intermediates', d1, r1)):
    c = conditions.copy()
    c.SQ_mu_T = 300
    c.SQ_mu = [0, -0.9]
    c.SQ_time = [0, 500]
    c.SQ_T = [1173, 673]
    c.SQ_slab_thickness = 0.2
    c.SQ_t_out = [0, 500]
    s = SQ(c, d, r, None)
    m = kinetic_network(d, c, 673, r)
    fq = kinetic_fullquench(m, c, 673, s.Cfam[:, -1])
    members = m.fam_members[m.fam_names.index('V_{Te}')]
    big = fq.c[members] > 1e-6 * fq.c[members].sum()
    deviations.append(np.max(np.abs(s.c[members[big], -1] / fq.c[members[big]] - 1)))
    print(f'    {label}: EF {s.EF[-1]:.3f} eV (quasi-equilibrium {fq.EF:.3f})')
report_check('with intermediates: max |c/c_quasi-eq - 1| of V_Te states', deviations[1], 1e-3)
print(f'    (without intermediates the largest deviation is {100 * deviations[0]:.0f} %)')
