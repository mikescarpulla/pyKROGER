"""E05: kinetic_network_at_T re-evaluates a reaction network at a new temperature;
it must equal a fresh build (beta-Ga2O3 D3RP databases; needs the G functions).
(MATLAB: examples/E05_kinetic_network_at_T.m)"""

import time

import numpy as np

import _setup  # noqa: F401
from pykroger.d3rp import ga2o3
from pykroger.kinetics import kinetic_network, kinetic_network_at_T
from pykroger.loops import report_check

conditions, defects, rxns = ga2o3.setup()
model0 = kinetic_network(defects, conditions, 1273.15, rxns)
for T in (500, 900, 1700):
    t = time.time()
    m1 = kinetic_network_at_T(model0, defects, conditions, T)
    t1 = time.time() - t
    t = time.time()
    m2 = kinetic_network(defects, conditions, T, rxns)
    t2 = time.time() - t
    worst, worst_name, compared = 0.0, 'none', 0
    for level, (a, b) in (('model', (m1, m2)), ('model.rx', (m1.rx, m2.rx))):
        for key, value in b.items():
            if not (isinstance(value, np.ndarray) and value.dtype.kind == 'f' and key in a and np.shape(a[key]) == value.shape):
                continue
            compared += 1
            ok = np.isfinite(value) & np.isfinite(a[key])
            d = np.max(np.abs(value[ok] - a[key][ok]) / np.maximum(np.abs(value[ok]), 1e-300)) if ok.any() else 0.0
            if not np.array_equal(np.isfinite(value), np.isfinite(a[key])):
                d = np.inf
            if d > worst:
                worst, worst_name = d, f'{level}.{key}'
    print(f'\nT = {T} K: re-evaluation {t1:.3f} s, fresh build {t2:.3f} s ({compared} numeric fields; largest difference in "{worst_name}")')
    report_check('max relative difference over all numeric fields', worst, 1e-12)
