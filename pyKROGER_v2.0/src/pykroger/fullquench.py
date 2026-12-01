"""KROGER.FQ: full quench of frozen defect totals (MATLAB: core/+KROGER/FQ.m
and core/defect_fullquench_from_totals.m)."""

import numpy as np

from .carriers import carrier_concentrations, carrier_legacy_totals, carrier_list
from .equilibrium import _fzero
from .struct import Struct
from .vibrational import defect_vibrational_TdS


def defect_fullquench_from_totals(defect_totals, conditions, defects):
    """Full quench of frozen defect totals to ``conditions.T_fullquench``.

    For every row of ``defect_totals`` (num_rows x num_defects, cm^-3) each
    defect keeps its total; its chargestates, the electrons, holes and other
    carriers re-equilibrate with a common Fermi level at T_fullquench
    (kBT_fullquench, EcT/EvT/NcT/NvT_fullquench).
    Returns a Struct with EF, n, p, sth1, sth2, charge_bal_err, EF_iterations
    (num_rows), cs (num_rows x num_cs), carrier_conc and carrier_names.
    """
    defect_totals = np.atleast_2d(np.asarray(defect_totals, dtype=float))
    num_rows = defect_totals.shape[0]
    num_cs = int(defects.num_cs)
    num_defects = int(defects.num_defects)
    cs_q = np.asarray(defects.cs_q, dtype=float).ravel()
    cs_Eform = np.asarray(defects.cs_Eform, dtype=float).ravel()
    cs_ID = np.asarray(defects.cs_ID, dtype=int).ravel()
    groups = [np.flatnonzero(cs_ID == i) for i in range(num_defects)]
    kT = conditions.kBT_fullquench
    Ec = conditions.EcT_fullquench
    Ev = conditions.EvT_fullquench
    Nc = conditions.NcT_fullquench
    Nv = conditions.NvT_fullquench
    TdS = defect_vibrational_TdS(defects, conditions, kT, conditions.T_fullquench)

    quench = Struct()
    quench.carrier_names = list(carrier_list(0, 0, 1, 1, conditions).names)
    quench.EF = np.zeros(num_rows)
    quench.n = np.zeros(num_rows)
    quench.p = np.zeros(num_rows)
    quench.sth1 = np.zeros(num_rows)
    quench.sth2 = np.zeros(num_rows)
    quench.carrier_conc = np.zeros((num_rows, len(quench.carrier_names)))
    quench.cs = np.zeros((num_rows, num_cs))
    quench.charge_bal_err = np.zeros(num_rows)
    quench.EF_iterations = np.zeros(num_rows)
    EF_solver = conditions.get('EF_solver_flag', 'bracketed_newton')

    def dG_cs_rel(EF):
        return cs_Eform + cs_q * EF - TdS

    def carriers_at(EF):
        c_car, cl = carrier_concentrations(EF, kT, Ec, Ev, Nc, Nv, conditions)
        carrier_charge = float(np.sum(cl.q * c_car[:, 0]))
        n, p, sth1, sth2 = carrier_legacy_totals(c_car, cl)
        return n[0], p[0], sth1[0], sth2[0], carrier_charge, c_car[:, 0]

    def chargestates_at(EF, j):
        N = np.zeros(num_cs)
        with np.errstate(over='ignore'):
            boltzmann = np.exp(-dG_cs_rel(EF) / kT)
        for i, idx in enumerate(groups):
            N[idx] = boltzmann[idx] / np.sum(boltzmann[idx]) * defect_totals[j, i]
        return N

    def charge_balance(EF, j):
        carrier_charge = carriers_at(EF)[4]
        return float(np.sum(cs_q * chargestates_at(EF, j)) + carrier_charge + conditions.Nd - conditions.Na)

    def log_balance(EF, j):
        lw = -dG_cs_rel(EF) / kT
        N = np.zeros(num_cs)
        dN = np.zeros(num_cs)
        for i, idx in enumerate(groups):
            w = np.exp(lw[idx] - np.max(lw[idx]))
            w = w / np.sum(w)
            N[idx] = w * defect_totals[j, i]
            q_mean = np.sum(cs_q[idx] * w)
            dN[idx] = -N[idx] * (cs_q[idx] - q_mean) / kT
        c, cl, dc = carrier_concentrations(EF, kT, Ec, Ev, Nc, Nv, conditions, derivative=True)
        qc = cl.q
        c = c[:, 0]
        dc = dc[:, 0]
        pos = cs_q > 0
        neg = cs_q < 0
        Qp = np.sum(cs_q[pos] * N[pos]) + np.sum(qc[qc > 0] * c[qc > 0]) + conditions.Nd
        Qn = np.sum(-cs_q[neg] * N[neg]) + np.sum(-qc[qc < 0] * c[qc < 0]) + conditions.Na
        dQp = np.sum(cs_q[pos] * dN[pos]) + np.sum(qc[qc > 0] * dc[qc > 0])
        dQn = np.sum(-cs_q[neg] * dN[neg]) + np.sum(-qc[qc < 0] * dc[qc < 0])
        with np.errstate(divide='ignore'):
            r = np.log(Qp) - np.log(Qn)
        return r, dQp / Qp - dQn / Qn

    def EF_bracketed(EF, j):
        lo = Ev - 3
        hi = Ec + 3
        for _ in range(10):
            if log_balance(lo, j)[0] > 0:
                break
            lo = lo - 2
        for _ in range(10):
            if log_balance(hi, j)[0] < 0:
                break
            hi = hi + 2
        if not (log_balance(lo, j)[0] > 0 and log_balance(hi, j)[0] < 0):
            raise RuntimeError('defect_fullquench_from_totals: the charge balance could not be bracketed')
        EF = min(max(EF, lo), hi)
        iters = 0
        for i_it in range(1, 201):
            iters = i_it
            r, dr = log_balance(EF, j)
            if abs(r) < 1e-12:
                break
            if r > 0:
                lo = EF
            else:
                hi = EF
            EF_new = EF - r / dr
            if not (dr < 0) or not (lo < EF_new < hi):
                EF_new = 0.5 * (lo + hi)
            if hi - lo < 1e-14:
                EF = EF_new
                break
            EF = EF_new
        return EF, iters

    def EF_guess_grid(j):
        step = kT / conditions.fullquench_EF_search_step_divisor
        start = Ev - 5 * kT
        stop = np.ceil(conditions.EgT_fullquench / step) * step + 5 * kT
        num = int(np.floor((stop - start) / step + 1e-10)) + 1
        grid = start + step * np.arange(num)
        errs = np.array([charge_balance(EF, j) for EF in grid])
        edge = np.flatnonzero(np.diff(np.sign(errs)) != 0)
        if edge.size == 1:
            return grid[[edge[0], edge[0] + 1]]
        if edge.size == 2:
            return grid[edge]
        raise RuntimeError('something strange about charge balance error vs EF - solutions may not be valid')

    for j in range(num_rows):
        if EF_solver == 'grid_fzero':
            guess = EF_guess_grid(j)
            EF = _fzero(lambda e: charge_balance(e, j), guess)
            EF = _fzero(lambda e: charge_balance(e, j), EF)
        elif EF_solver == 'bracketed_newton':
            guess = 0.5 * (Ev + Ec) if j == 0 else quench.EF[j - 1]
            EF, quench.EF_iterations[j] = EF_bracketed(guess, j)
        else:
            raise ValueError('EF_solver_flag must be bracketed_newton or grid_fzero')
        quench.EF[j] = EF
        quench.n[j], quench.p[j], quench.sth1[j], quench.sth2[j], _, quench.carrier_conc[j, :] = carriers_at(EF)
        quench.cs[j, :] = chargestates_at(EF, j)
        quench.charge_bal_err[j] = charge_balance(EF, j)
    return quench


def FQ(equilib_sol, conditions, defects):
    """Full quench of an equilibrium solution (:func:`pykroger.EQ`) to T_fullquench.

    Defect totals stay as at each equilibrium temperature; chargestates and
    carriers re-equilibrate at T_fullquench.  Returns a Struct with the
    fields of the equilibrium solution (EFn, EFp, n, p, sth1, sth2,
    carrier_conc, cs, defects, dG_cs, dG_defects, charge_bal_err) plus
    EF_iterations.
    """
    sol = Struct()
    sol.T_equilibrium = equilib_sol.T_equilibrium
    sol.Nd = equilib_sol.Nd
    sol.Na = equilib_sol.Na
    sol.defect_names = equilib_sol.defect_names
    sol.cs_names = equilib_sol.cs_names
    sol.defects = equilib_sol.defects
    sol.dG_defects = equilib_sol.dG_defects
    quench = defect_fullquench_from_totals(equilib_sol.defects, conditions, defects)
    sol.n = quench.n
    sol.p = quench.p
    sol.sth1 = quench.sth1
    sol.sth2 = quench.sth2
    sol.carrier_names = quench.carrier_names
    sol.carrier_conc = quench.carrier_conc
    sol.EFn = quench.EF
    sol.EFp = quench.EF.copy()
    sol.cs = quench.cs
    sol.charge_bal_err = quench.charge_bal_err
    sol.EF_iterations = quench.EF_iterations
    kBT = np.atleast_1d(np.asarray(conditions.kBT_equilibrium, dtype=float))
    prefactor = np.asarray(defects.cs_tot_prefactor, dtype=float).ravel()
    with np.errstate(divide='ignore'):
        sol.dG_cs = -kBT[:, None] * np.log(sol.cs / prefactor[None, :])
    return sol
