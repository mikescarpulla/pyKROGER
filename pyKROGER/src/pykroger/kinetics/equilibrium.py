"""Equilibrium and full quench of a kinetic model (MATLAB: core/kinetic_equilibrium.m,
kinetic_fullquench.m, ambient_mu_table.m, KROGER_kinetic_defects_left_out.m)."""

import numpy as np

from ..carriers import carrier_concentrations
from ..functions import resolve
from ..struct import Struct
from .network import kinetic_qe_concentrations


def _log_sum_exp(v):
    v = np.ravel(v)
    if v.size == 0:
        return -np.inf
    m = np.max(v)
    if np.isinf(m):
        return m
    return m + np.log(np.sum(np.exp(v - m)))


def _fixed_mu(lnc, dmf, totals, kT):
    nf = totals.size
    muf = np.zeros(nf)
    for k in range(nf):
        sel = dmf[:, k] > 0
        muf[k] = kT * (np.log(totals[k]) - _log_sum_exp(lnc[sel] + np.log(dmf[sel, k])))
    for _ in range(50):
        c = np.exp(np.minimum(lnc + dmf @ muf / kT, 690))
        tots = dmf.T @ c
        F = np.log(tots) - np.log(totals)
        Jm = np.array([[np.sum(dmf[:, k] * dmf[:, m] * c) / (kT * tots[k]) for m in range(nf)] for k in range(nf)])
        dmu = np.clip(-np.linalg.solve(Jm, F), -1, 1)
        muf = muf + dmu
        if np.max(np.abs(dmu)) < 1e-12:
            break
    return muf


def kinetic_equilibrium(model, conditions, T, mu, fixed_el=(), fixed_tot=(), fixed_charge=0.0):
    """Full (KROGER-type) defect equilibrium in the bulk at the model temperature.

    mu: element chemical potentials (eV), NaN for elements with fixed totals,
    -inf for absent elements; fixed_el: 0-based indices of the fixed
    elements, fixed_tot their totals (cm^-3).  EF by bisection with the
    fixed mu solved by Newton at each EF.  fixed_charge: net fixed ionized
    doping N_D - N_A (cm^-3) added to the charge balance (a layer of a layered
    wafer, pykroger.d3rp.layers).  Returns a Struct with EF, c (species
    concentrations), mu and charge_residual.
    """
    kT = conditions.kB * T
    b = model.bands
    fixed_el = [int(i) for i in np.atleast_1d(fixed_el)] if np.size(fixed_el) else []
    fixed_tot = np.atleast_1d(np.asarray(fixed_tot, dtype=float)) if np.size(fixed_tot) else np.zeros(0)
    mu = np.asarray(mu, dtype=float).ravel()
    is_defect = model.carrier < 0
    mu_known = mu.copy()
    mu_known[fixed_el] = 0
    absent = np.isinf(mu_known) & (mu_known < 0)
    mu_known[absent] = 0
    has_absent = np.any(np.abs(model.dm[:, absent]) > 0, axis=1)
    base = model.lnN - (model.g - model.dm @ mu_known) / kT
    base[has_absent] = -np.inf
    base[~is_defect] = -np.inf
    dmf = model.dm[:, fixed_el]

    def charge(EF):
        lnc = base - model.q * EF / kT
        muf = np.zeros(len(fixed_el))
        if fixed_el:
            muf = _fixed_mu(lnc, dmf, fixed_tot, kT)
            lnc = lnc + dmf @ muf / kT
        c = np.exp(np.minimum(lnc, 690))
        c[model.icar] = carrier_concentrations(EF, kT, b.Ec, b.Ev, b.Nc, b.Nv, conditions)[0][:, 0]
        return np.sum(model.q * c) + fixed_charge, c, muf

    lo = b.Ev - 2.5
    hi = b.Ec + 2.5
    if not (charge(lo)[0] > 0 and charge(hi)[0] < 0):
        raise RuntimeError('kinetic_equilibrium: charge balance is not bracketed between Ev-2.5 and Ec+2.5 eV')
    for _ in range(200):
        EF = 0.5 * (lo + hi)
        if charge(EF)[0] > 0:
            lo = EF
        else:
            hi = EF
        if hi - lo < 1e-13:
            break
    EF = 0.5 * (lo + hi)
    Q, c, muf = charge(EF)
    eq = Struct(EF=EF, c=c, mu=mu.copy(), charge_residual=Q)
    eq.mu[fixed_el] = muf
    return eq


def kinetic_fullquench(model, conditions, T, Cfam, fixed_charge=0.0):
    """KROGER-type full quench: family totals frozen at Cfam, chargestates and
    carriers re-equilibrate with a common EF at the model temperature;
    fixed_charge: net fixed ionized doping N_D - N_A (cm^-3) in the charge
    balance."""
    b = model.bands
    Cfam = np.asarray(Cfam, dtype=float).ravel()

    def charge(EF):
        c = kinetic_qe_concentrations(model, conditions, T, EF, Cfam)[0][:, 0]
        return np.sum(model.q * c) + fixed_charge, c

    lo = b.Ev - 2.5
    hi = b.Ec + 2.5
    if not (charge(lo)[0] > 0 and charge(hi)[0] < 0):
        raise RuntimeError('kinetic_fullquench: charge balance is not bracketed')
    for _ in range(200):
        EF = 0.5 * (lo + hi)
        if charge(EF)[0] > 0:
            lo = EF
        else:
            hi = EF
        if hi - lo < 1e-13:
            break
    EF = 0.5 * (lo + hi)
    Q, c = charge(EF)
    return Struct(EF=EF, c=c, charge_residual=Q)


def ambient_mu_table(T_grid, ambient, conditions, defects):
    """Ambient element chemical potentials vs T (rows of T_grid), from
    conditions.ambient_mu_function(T, ambient, conditions, defects) (a
    function); elements not set are -inf, elements of
    conditions.fixed_element_names NaN."""
    T_grid = np.atleast_1d(np.asarray(T_grid, dtype=float))
    table = np.full((T_grid.size, int(defects.num_elements)), -np.inf)
    function = resolve(conditions.ambient_mu_function)
    for k, T in enumerate(T_grid):
        mu = np.asarray(function(T, ambient, conditions, defects), dtype=float).reshape(-1)
        set_by_ambient = ~np.isnan(mu)
        table[k, set_by_ambient] = mu[set_by_ambient]
    names = list(defects.element_names)
    for name in conditions.get('fixed_element_names', []):
        table[:, names.index(name)] = np.nan
    return table


def kinetic_defects_left_out(kinetic_defects, excluded_defect_names):
    """Boolean array: the defects of a kinetic database whose own name or 0D source
    name (defect_source_names) is in excluded_defect_names."""
    excluded = set(excluded_defect_names)
    left_out = np.array([name in excluded for name in kinetic_defects.defect_names], dtype=bool)
    if 'defect_source_names' in kinetic_defects:
        left_out |= np.array([name in excluded for name in kinetic_defects.defect_source_names], dtype=bool)
    return left_out
