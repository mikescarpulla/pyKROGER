"""E07: checks of the precipitate rate model for Te precipitates in CdTe: detailed
balance at equilibrium, conservation of Te units and charge, and the analytic
Jacobian vs finite differences.  (MATLAB: examples/E07_precipitate_rates_checks.m)"""

import numpy as np

import _setup  # noqa: F401
from pykroger.carriers import carrier_degeneracy
from pykroger.kinetics import kinetic_equilibrium, kinetic_network, precips_at_T, precips_initial, precips_rates, precips_setup
from pykroger.loops import report_check
from pykroger.materials import cdte


def degeneracy(lnc, m, conditions):
    d, dd = carrier_degeneracy((lnc[m.icar] - m.lnN[m.icar])[:, None], m.car_is_band, m.car_degen, conditions)
    return d[:, 0], dd[:, 0]


conditions, defects, rxns, precips = cdte.kinetic_setup(False)
T = 900
m = kinetic_network(defects, conditions, T, rxns)
mu = np.array([-0.9, 0]) + np.array([0.1, -0.1])
eq = kinetic_equilibrium(m, conditions, T, mu, [], [])
cells = precips_setup(precips, m, defects)
data = precips_at_T(cells, precips, m, conditions, T)
e = cells[0]
print(f'{e.nz} size cells ({e.nexp} of width 1), largest cell {e.cell_a[-1]:g}..{e.cell_b[-1]:g} atoms')
kbb = 1e3
z = precips_initial(cells, precips, m, conditions, T, eq.c)
lnc = np.log(eq.c)
d, dd = degeneracy(lnc, m, conditions)
aux = precips_rates(cells, data, m, lnc, d, dd, z, kbb, False)[6]
ok = (z[:-1] > 1e-200) & (z[1:] > 1e-200)
unit = ok & (e.face_h == 1)
report_check('(1) unit-width faces at equilibrium: max |net|/gross', np.max(np.abs(aux[0].J_net[unit]) / aux[0].J_gross[unit]), 1e-12)
z2 = 1e8 * np.exp(0.3 * np.sin(1.7 * np.arange(1, e.nz + 1)))
lnc2 = lnc + 0.2 * np.sin(2.3 * np.arange(1, lnc.size + 1))
d2, dd2 = degeneracy(lnc2, m, conditions)
Fc, Fz, Jcc, Jcz, Jzc, Jzz, _, Gc, Gz = precips_rates(cells, data, m, lnc2, d2, dd2, z2, kbb, True)
report_check('(2) Te units: |rate of change| / max|units*Fz|', abs(e.units @ Fz + np.sum(Fc[e.mono] * e.mono_sgn)) / np.max(np.abs(Fz * e.units)), 1e-12)
report_check('(2) charge: |sum q*Fc| / max|Fc|', abs(m.q @ Fc) / np.max(np.abs(Fc)), 1e-12)
rows = np.concatenate([np.arange(m.Ns), m.Ns + np.flatnonzero(e.cell_b - e.cell_a == 0)])
G = np.concatenate([Gc, Gz]) + 1e-300
errc = 0.0
for j in list(e.mono) + [m.ih]:
    h = 1e-3
    lp, lm = lnc2.copy(), lnc2.copy()
    lp[j] += h
    lm[j] -= h
    Fcp, Fzp = precips_rates(cells, data, m, lp, degeneracy(lp, m, conditions)[0], dd2, z2, kbb, False)[:2]
    Fcm, Fzm = precips_rates(cells, data, m, lm, degeneracy(lm, m, conditions)[0], dd2, z2, kbb, False)[:2]
    numeric = np.concatenate([Fcp - Fcm, Fzp - Fzm]) / (2 * h)
    analytic = np.concatenate([Jcc[:, j].toarray().ravel(), Jzc[:, j].toarray().ravel()])
    errc = max(errc, np.max(np.abs(numeric[rows] - analytic[rows]) / G[rows]))
errz = 0.0
for j in (0, 1, 9, e.nexp - 1, e.nexp, e.nexp + 4, e.nz - 2, e.nz - 1):
    z3 = z2.copy()
    z3[j] += z2[j]
    Fc3, Fz3 = precips_rates(cells, data, m, lnc2, d2, dd2, z3, kbb, False)[:2]
    numeric = np.concatenate([Fc3 - Fc, Fz3 - Fz]) / z2[j]
    analytic = np.concatenate([Jcz[:, j].toarray().ravel(), Jzz[:, j].toarray().ravel()])
    errz = max(errz, np.max(np.abs(numeric - analytic)) / max(np.max(np.abs(analytic)), 1e-300))
report_check('(3) ln c columns (monomers, holes): max |error|/gross', errc, 1e-5)
report_check('(3) z columns', errz, 1e-10)
