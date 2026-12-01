"""KROGER.EQ: defect equilibrium in the dark (MATLAB: core/+KROGER/EQ.m).

Energies in eV, concentrations in cm^-3.  The formation free energy of a
chargestate is ``dG = Eform + q*EF - dm*mu - T*dS_vib``.

Calculation methods (chosen from the conditions, as in KROGER):
  1  nothing fixed: EF from the charge balance at the given chemical potentials
  2  some defect totals fixed
  3  some element totals (or host-composition combinations) fixed
  4  both
Methods 1 and 2 use a bracketed safeguarded Newton iteration on the
log charge balance (``EF_solver_flag = 'bracketed_newton'``, default) or the
legacy grid search plus root finding (``'grid_fzero'``).  Methods 3 and 4 use
Newton's method on the composition constraints (``search_method_flag =
'Newton'``, default) with a guaranteed nested-bisection fallback; the
legacy global searches ('grid_fminsearch', 'particleswarm_pattern',
'particleswarm_pattern_simplex') are available with SciPy stand-ins for
MATLAB's fminsearch/particleswarm/patternsearch (see :func:`EQ`).

All indices are 0-based (``fixed_defects``/``fixed_conc_flag`` are 0/1
masks; ``indices_of_fixed_elements`` lists 0-based element indices).
"""

import itertools
import warnings

import numpy as np
from scipy import optimize

from .carriers import carrier_concentrations, carrier_legacy_totals, carrier_list, carrier_potential
from .stoichiometry import calc_stoich
from .struct import Struct
from .vibrational import defect_vibrational_TdS


def _vector(value):
    return np.atleast_1d(np.asarray(value, dtype=float)).ravel()


def _flag_on(conditions, name, value='On'):
    return name in conditions and conditions[name] == value


def _cs_slice(defects, k):
    """Chargestate indices of defect k (cs_indices_hi is inclusive)."""
    return np.arange(int(defects.cs_indices_lo[k]), int(defects.cs_indices_hi[k]) + 1)


def _fzero(fun, x0):
    """Root of a scalar function from a starting point, like MATLAB fzero(fun, x0).

    Expands an interval around x0 (steps of x0/50, growing by sqrt(2)) until
    the function changes sign, then uses Brent's method.  A two-element x0
    is taken as the bracket.
    """
    x0 = np.atleast_1d(np.asarray(x0, dtype=float))
    if x0.size == 2:
        return optimize.brentq(fun, x0[0], x0[1], xtol=1e-15, rtol=4 * np.finfo(float).eps, maxiter=500)
    x0 = float(x0[0])
    f0 = fun(x0)
    if f0 == 0:
        return x0
    dx = x0 / 50 if x0 != 0 else 1 / 50
    a = b = x0
    fa = fb = f0
    for _ in range(200):
        dx = dx * np.sqrt(2)
        a = x0 - dx
        fa = fun(a)
        if np.isfinite(fa) and np.sign(fa) != np.sign(f0):
            b = x0
            fb = f0
            break
        b = x0 + dx
        fb = fun(b)
        if np.isfinite(fb) and np.sign(fb) != np.sign(f0):
            a = x0
            fa = f0
            break
    else:
        raise RuntimeError('fzero: no sign change found around the starting point')
    lo, hi = (a, b) if a < b else (b, a)
    return optimize.brentq(fun, lo, hi, xtol=1e-15, rtol=4 * np.finfo(float).eps, maxiter=500)


def _nelder_mead(fun, x0, conditions):
    """Nelder-Mead simplex search, the counterpart of MATLAB fminsearch."""
    options = {'maxfev': int(conditions.get('fixed_elements_fmin_MaxFunEvals', 200 * len(x0))),
               'maxiter': int(conditions.get('fixed_elements_fmin_MaxIter', 200 * len(x0))),
               'xatol': conditions.get('fixed_elements_fmin_TolX', 1e-4),
               'fatol': conditions.get('fixed_elements_fmin_TolFun', 1e-4)}
    result = optimize.minimize(fun, np.asarray(x0, dtype=float), method='Nelder-Mead', options=options)
    return result.x, (1 if result.success else 0)


def EQ(conditions, defects):
    """Defect equilibrium at every temperature of ``conditions.T_equilibrium``.

    Returns a Struct with (num_T rows each): EFn, EFp, n, p, sth1, sth2,
    carrier_conc (one column per carrier, names in carrier_names), cs
    (chargestates), defects (defect totals), dG_cs, dG_defects, mu,
    charge_bal_err, element_bal_err, tot_bal_err, newton_iterations,
    newton_fallbacks, stoich, element_totals, and T_equilibrium, Nd, Na,
    defect_names, cs_names.

    Legacy global searches for methods 3 and 4 (``search_method_flag``):
    'grid_fminsearch' (grid search, then SciPy Nelder-Mead, which uses the
    same initial simplex and stopping tests as fminsearch);
    'particleswarm_pattern' and 'particleswarm_pattern_simplex' (SciPy
    differential evolution in place of particleswarm, polished with
    Nelder-Mead in place of patternsearch; stochastic, like the originals).
    The default 'Newton' is deterministic and converges from any start.
    """
    T_list = _vector(conditions.T_equilibrium)
    num_T = int(conditions.num_T_equilibrium)
    if T_list.size == 0 or num_T == 0:
        raise ValueError('KROGER.EQ: conditions.T_equilibrium holds no temperatures. A range such as '
                         'np.arange(2100, 500, 100) is empty: use np.arange(2100, 499, -100).')
    kBT_list = _vector(conditions.kBT_equilibrium)
    num_cs = int(defects.num_cs)
    num_defects = int(defects.num_defects)
    num_elements = int(defects.num_elements)
    cs_q = _vector(defects.cs_q)
    cs_Eform = _vector(defects.cs_Eform)
    cs_dm = np.atleast_2d(np.asarray(defects.cs_dm, dtype=float))
    cs_prefactor = _vector(defects.cs_tot_prefactor)
    cs_ID = np.asarray(defects.cs_ID, dtype=int).ravel()
    muT_all = np.atleast_2d(np.asarray(conditions.muT_equilibrium, dtype=float))

    # output holders
    N_cs_out = np.zeros((num_T, num_cs))
    dG_cs_out = np.zeros((num_T, num_cs))
    N_defects_out = np.zeros((num_T, num_defects))
    n_out = np.zeros(num_T)
    p_out = np.zeros(num_T)
    sth1_out = np.zeros(num_T)
    sth2_out = np.zeros(num_T)
    carrier_names_out = carrier_list(0, 0, 1, 1, conditions).names
    carrier_conc_out = np.zeros((num_T, len(carrier_names_out)))
    EF_out = np.zeros(num_T)
    mu_out = np.zeros((num_T, num_elements))
    tot_bal_err_out = np.zeros(num_T)
    charge_bal_err_out = np.zeros(num_T)
    element_bal_err_out = np.zeros(num_T)

    # tloop holds scalar values of the temperature-dependent properties
    tloop = conditions.copy()
    _calc_method(tloop, defects)

    # composition constraints (search_method_flag = 'Newton')
    newton_iterations_out = np.zeros(num_T)
    comp_A = np.zeros((0, num_elements))
    comp_b_allT = np.zeros((num_T, 0))
    newton_tol = conditions.get('newton_tol', 1e-10)
    newton_maxit = int(conditions.get('newton_maxit', 100))
    newton_max_step = conditions.get('newton_max_step', 5)
    EF_solver = conditions.get('EF_solver_flag', 'bracketed_newton')
    use_newton34 = conditions.get('search_method_flag', 'Newton') == 'Newton'
    feasibility_check = conditions.get('composition_feasibility_check_flag', 'On')
    use_phi = conditions.site_blocking_flag == 'Off'
    newton_fallbacks_out = np.zeros(num_T)
    fixed_conc_flag = _vector(conditions.fixed_conc_flag)
    if use_newton34 and tloop.calc_method in (3, 4):
        rows = []
        targets = []
        fixed_conc_values = _vector(conditions.fixed_conc_values)
        for i_el in np.flatnonzero(fixed_conc_flag == 1):
            row = np.zeros(num_elements)
            row[i_el] = 1
            rows.append(row)
            targets.append(np.full(num_T, fixed_conc_values[i_el]))
        comp_A = np.array(rows).reshape(-1, num_elements)
        comp_b_allT = np.array(targets).T.reshape(num_T, -1)
        if _flag_on(conditions, 'fixed_composition_flag'):
            A_host = np.atleast_2d(np.asarray(conditions.fixed_composition_A, dtype=float))
            if A_host.shape[1] != num_elements:
                raise ValueError('fixed_composition_A must have one column per element')
            b_host = np.asarray(conditions.fixed_composition_b, dtype=float)
            m_host = A_host.shape[0]
            if b_host.ndim == 0:
                b_host = b_host.reshape(1, 1)
            elif b_host.ndim == 1:
                if m_host == 1 and b_host.size == num_T and num_T > 1:
                    b_host = b_host.reshape(num_T, 1)
                else:
                    b_host = b_host.reshape(1, -1)
            if b_host.shape[0] == 1:
                b_host = np.ones((num_T, 1)) @ b_host
            if b_host.shape[0] != num_T or b_host.shape[1] != m_host:
                raise ValueError('fixed_composition_b must have one column per row of fixed_composition_A '
                                 'and one row (or one row per T)')
            if 'fixed_composition_host_coeffs' in conditions:
                nu_host = _vector(conditions.fixed_composition_host_coeffs)
                if np.max(np.abs(A_host @ nu_host)) > 1e-12 * max(1, np.max(np.abs(A_host))) * np.max(np.abs(nu_host)):
                    raise ValueError('Each row of fixed_composition_A must be orthogonal to fixed_composition_host_coeffs '
                                     '(a composition deviation must not count perfect formula units)')
            comp_A = np.vstack([comp_A, A_host])
            comp_b_allT = np.hstack([comp_b_allT, b_host])
        if np.linalg.matrix_rank(comp_A) < comp_A.shape[0]:
            raise ValueError('Composition constraints (fixed elements plus fixed_composition_A rows) are linearly dependent')
    elif _flag_on(conditions, 'fixed_composition_flag'):
        raise ValueError('fixed_composition_flag = On requires search_method_flag = Newton')
    comp_m = comp_A.shape[0]

    guesses_on = conditions.Ef_mu_guesses_supplied_flag == 'On'
    if guesses_on:
        guesses = np.atleast_2d(np.asarray(conditions.Ef_fixed_mu_guesses, dtype=float))
        if guesses.size == 0 or max(guesses.shape) != num_T or min(guesses.shape) != int(conditions.num_fixed_elements) + 1:
            raise ValueError('If the conditions.Ef_fixed_mu_guesses field is present, it must have same number of rows as '
                             'T_equilibrium and columns as num_fixed_elements + 1 and all be non-empty')
        if guesses.shape[0] != num_T:
            guesses = guesses.T
    indices_of_fixed_elements = [int(i) for i in np.atleast_1d(conditions.get('indices_of_fixed_elements', []))]
    vib_cache = {}

    # ------------------------------------------------------------------
    # nested functions (they share tloop, as the MATLAB nested functions)
    # ------------------------------------------------------------------
    def vib_ent_term():
        key = tloop.T_equilibrium
        if key not in vib_cache:
            vib_cache.clear()
            vib_cache[key] = defect_vibrational_TdS(defects, tloop, tloop.kBT_equilibrium, tloop.T_equilibrium)
        return vib_cache[key]

    def carrier_concentrations_at(EF):
        c_car, cl = carrier_concentrations(EF, tloop.kBT_equilibrium, tloop.Ec, tloop.Ev, tloop.Nc, tloop.Nv, tloop)
        carrier_charge = float(np.sum(cl.q * c_car[:, 0]))
        n, p, sth1, sth2 = carrier_legacy_totals(c_car, cl)
        return n[0], p[0], sth1[0], sth2[0], carrier_charge, c_car[:, 0]

    def chargestate_concentrations(EF_full_mu_vec):
        EF = EF_full_mu_vec[0]
        mu = np.asarray(EF_full_mu_vec[1:], dtype=float)
        kT = tloop.kBT_equilibrium
        dG_rel = cs_Eform + cs_q * EF - vib_ent_term()
        dG_cs = dG_rel - cs_dm @ mu
        flag = tloop.site_blocking_flag
        with np.errstate(over='ignore'):
            boltzmann = np.exp(-dG_cs / kT)
        if flag == 'On_Infinite':
            N_cs = cs_prefactor * boltzmann / (1 + np.sum(boltzmann))
        elif flag == 'On_Finite':
            N_cs = cs_prefactor * boltzmann / (1 - np.sum(boltzmann))
        elif flag == 'Off':
            N_cs = cs_prefactor * boltzmann
        else:
            raise ValueError('Site blocking flag must be On_Infinite, On_Finite, or Off')
        if tloop.calc_method in (2, 4):
            with np.errstate(over='ignore'):
                boltzmann_rel = np.exp(-dG_rel / kT)
            fixed_concentrations = np.atleast_1d(np.asarray(tloop.fixed_defects_concentrations, dtype=float)).ravel()
            for k_fd in tloop.fixed_defects_index:
                idx = _cs_slice(defects, k_fd)
                Z = np.sum(boltzmann_rel[idx])
                N_cs[idx] = fixed_concentrations[k_fd] * boltzmann_rel[idx] / Z
                with np.errstate(divide='ignore'):
                    dG_cs[idx] = -kT * np.log(N_cs[idx] / cs_prefactor[idx])
        elif tloop.calc_method not in (1, 3):
            raise ValueError('must be one of four calculation methods based on fixed/open elements and defects')
        return N_cs, dG_cs

    def charge_balance12(EF):
        carrier_charge = carrier_concentrations_at(EF)[4]
        N_cs, _ = chargestate_concentrations(np.concatenate(([EF], tloop.muT_equilibrium)))
        return float(np.sum(cs_q * N_cs) + carrier_charge + tloop.Nd - tloop.Na)

    def expand_fixed_mu_vec(EF_fixed_mu_vec):
        EF_fixed_mu_vec = np.asarray(EF_fixed_mu_vec, dtype=float).ravel()
        full_mu = np.array(tloop.muT_equilibrium, dtype=float)
        for counter, i_el in enumerate(indices_of_fixed_elements):
            full_mu[i_el] = EF_fixed_mu_vec[1 + counter]
        return np.concatenate(([EF_fixed_mu_vec[0]], full_mu))

    def charge_balance34(EF_fixed_mu_vec):
        carrier_charge = carrier_concentrations_at(EF_fixed_mu_vec[0])[4]
        N_cs, _ = chargestate_concentrations(expand_fixed_mu_vec(EF_fixed_mu_vec))
        return float(np.sum(cs_q * N_cs) + carrier_charge + tloop.Nd - tloop.Na)

    def fixed_element_balance34(EF_fixed_mu_vec):
        N_cs, _ = chargestate_concentrations(expand_fixed_mu_vec(EF_fixed_mu_vec))
        return (cs_dm.T @ N_cs - _vector(tloop.fixed_conc_values)) * _vector(tloop.fixed_conc_flag)

    def total_balance34(EF_fixed_mu_vec):
        return abs(charge_balance34(EF_fixed_mu_vec)) + np.sum(np.abs(fixed_element_balance34(EF_fixed_mu_vec)))

    def scaled_solve(M, rhs):
        col_scale = np.max(np.abs(M), axis=0)
        col_scale[col_scale == 0] = 1
        return np.linalg.solve(M / col_scale, rhs) / col_scale

    def cap_step(dx):
        big = np.max(np.abs(dx)) if dx.size else 0
        if big > newton_max_step:
            dx = dx * (newton_max_step / big)
        return dx

    def composition_residual(x, mu0, b):
        EF_now = x[0]
        s_now = np.asarray(x[1:], dtype=float)
        mu_now = mu0 + s_now @ comp_A
        kT = tloop.kBT_equilibrium
        N_now, G_now = chargestate_concentrations(np.concatenate(([EF_now], mu_now)))
        nvar = 1 + comp_m
        dGdx = np.column_stack([cs_q, -cs_dm @ comp_A.T])
        if tloop.site_blocking_flag == 'Off':
            dNdx = -(N_now / kT)[:, None] * dGdx
        else:
            xb = np.exp(-G_now / kT)
            Sb = np.sum(xb)
            if tloop.site_blocking_flag == 'On_Infinite':
                corr = (xb @ dGdx) / (1 + Sb)
                dNdx = -(N_now / kT)[:, None] * (dGdx - corr[None, :])
            else:
                corr = (xb @ dGdx) / (1 - Sb)
                dNdx = -(N_now / kT)[:, None] * (dGdx + corr[None, :])
        if tloop.calc_method in (2, 4):
            for k_fd in tloop.fixed_defects_index:
                idx = _cs_slice(defects, k_fd)
                q_fd = cs_q[idx]
                N_fd = N_now[idx]
                q_mean = np.sum(q_fd * N_fd) / max(np.sum(N_fd), np.finfo(float).tiny)
                dNdx[idx, :] = 0
                dNdx[idx, 0] = -(N_fd / kT) * (q_fd - q_mean)
        c_car, cl_car, dc_car = carrier_concentrations(EF_now, kT, tloop.Ec, tloop.Ev, tloop.Nc, tloop.Nv, tloop,
                                                       derivative=True)
        q_car = cl_car.q
        c_car = c_car[:, 0]
        dc_car = dc_car[:, 0]
        pos = cs_q > 0
        neg = cs_q < 0
        posc = q_car > 0
        negc = q_car < 0
        Qp = np.sum(cs_q[pos] * N_now[pos]) + np.sum(q_car[posc] * c_car[posc]) + tloop.Nd
        Qn = np.sum(-cs_q[neg] * N_now[neg]) + np.sum(-q_car[negc] * c_car[negc]) + tloop.Na
        dQp = cs_q[pos] @ dNdx[pos, :]
        dQn = -cs_q[neg] @ dNdx[neg, :]
        dQp[0] = dQp[0] + np.sum(q_car[posc] * dc_car[posc])
        dQn[0] = dQn[0] - np.sum(q_car[negc] * dc_car[negc])
        r = np.zeros(nvar)
        J = np.zeros((nvar, nvar))
        g = np.zeros(nvar)
        H = np.zeros((nvar, nvar))
        with np.errstate(divide='ignore', invalid='ignore'):
            r[0] = np.log(Qp) - np.log(Qn)
        J[0, :] = dQp / Qp - dQn / Qn
        g[0] = Qp - Qn
        H[0, :] = dQp - dQn
        M = cs_dm @ comp_A.T
        for k_c in range(comp_m):
            Mk = M[:, k_c]
            up = Mk > 0
            down = Mk < 0
            Tp = np.sum(Mk[up] * N_now[up]) + max(-b[k_c], 0)
            Tn = np.sum(-Mk[down] * N_now[down]) + max(b[k_c], 0)
            if Tp <= 0 or Tn <= 0:
                raise ValueError(f'Composition constraint {k_c} cannot be met: no chargestate changes it in the required direction')
            dTp = Mk[up] @ dNdx[up, :]
            dTn = -Mk[down] @ dNdx[down, :]
            r[1 + k_c] = np.log(Tp) - np.log(Tn)
            J[1 + k_c, :] = dTp / Tp - dTn / Tn
            g[1 + k_c] = Tp - Tn
            H[1 + k_c, :] = dTp - dTn
        return r, J, g, H

    def phi_value(x, mu0, b, with_carriers):
        EF_now = x[0]
        s_now = np.asarray(x[1:], dtype=float)
        mu_now = mu0 + s_now @ comp_A
        kT = tloop.kBT_equilibrium
        N_now, _ = chargestate_concentrations(np.concatenate(([EF_now], mu_now)))
        free = np.ones(num_cs, dtype=bool)
        phi = 0.0
        if tloop.calc_method in (2, 4):
            dG_rel = cs_Eform + cs_q * EF_now - vib_ent_term()
            fixed_concentrations = np.atleast_1d(np.asarray(tloop.fixed_defects_concentrations, dtype=float)).ravel()
            for k_fd in tloop.fixed_defects_index:
                idx = _cs_slice(defects, k_fd)
                free[idx] = False
                phi = phi + s_now @ (comp_A @ cs_dm[idx[0], :]) * fixed_concentrations[k_fd]
                if with_carriers:
                    lz = -dG_rel[idx] / kT
                    lzm = np.max(lz)
                    phi = phi + kT * fixed_concentrations[k_fd] * (lzm + np.log(np.sum(np.exp(lz - lzm))))
        phi = phi + kT * np.sum(N_now[free]) - np.asarray(b, dtype=float) @ s_now
        if with_carriers:
            phi = phi + carrier_potential(EF_now, kT, tloop.Ec, tloop.Ev, tloop.Nc, tloop.Nv, tloop) \
                - EF_now * (tloop.Nd - tloop.Na)
        return phi

    def newton_composition(x, mu0, b):
        x = np.asarray(x, dtype=float).copy()
        r, J, g, H = composition_residual(x, mu0, b)
        res = np.max(np.abs(r))
        iters = 0
        while res > newton_tol and iters < newton_maxit:
            iters = iters + 1
            dx = cap_step(scaled_solve(J, -r))
            use_phi_now = use_phi and res > 1e-6
            accepted = False
            if use_phi_now:
                grad_phi = np.concatenate(([-g[0]], g[1:]))
                H_phi = np.vstack([-H[0:1, :], H[1:, :]])
                slope = grad_phi @ dx
                if not slope < 0:
                    dx = cap_step(scaled_solve(H_phi, -grad_phi))
                    slope = grad_phi @ dx
                if slope < 0:
                    phi0 = phi_value(x, mu0, b, True)
                    lam = 1.0
                    for _ in range(40):
                        x_try = x + lam * dx
                        phi_try = phi_value(x_try, mu0, b, True)
                        if np.isfinite(phi_try) and phi_try <= phi0 + 1e-4 * lam * slope:
                            accepted = True
                            break
                        lam = lam / 2
                    if accepted:
                        x = x_try
                        r, J, g, H = composition_residual(x, mu0, b)
                        res = np.max(np.abs(r))
                        continue
            merit = np.sum(r**2)
            lam = 1.0
            for _ in range(40):
                x_try = x + lam * dx
                r_try, J_try, g_try, H_try = composition_residual(x_try, mu0, b)
                if np.all(np.isfinite(r_try)) and np.sum(r_try**2) < merit:
                    accepted = True
                    break
                lam = lam / 2
            if not accepted:
                break
            x = x_try
            r, J, g, H = r_try, J_try, g_try, H_try
            res = np.max(np.abs(r))
        return x, iters, res

    def EF_bracketed(EF, s, mu0, b):
        s = np.asarray(s, dtype=float)
        lo = tloop.Ev - 3
        hi = tloop.Ec + 3
        for _ in range(10):
            r_lo = composition_residual(np.concatenate(([lo], s)), mu0, b)[0]
            if r_lo[0] > 0:
                break
            lo = lo - 2
        for _ in range(10):
            r_hi = composition_residual(np.concatenate(([hi], s)), mu0, b)[0]
            if r_hi[0] < 0:
                break
            hi = hi + 2
        if not (r_lo[0] > 0 and r_hi[0] < 0):
            raise RuntimeError(f'KROGER.EQ: the charge balance could not be bracketed at T = {tloop.T_equilibrium:g} K')
        EF = min(max(EF, lo), hi)
        iters = 0
        for i_it in range(1, 201):
            iters = i_it
            r, J, _, _ = composition_residual(np.concatenate(([EF], s)), mu0, b)
            if abs(r[0]) < min(newton_tol, 1e-12):
                break
            if r[0] > 0:
                lo = EF
            else:
                hi = EF
            EF_new = EF - r[0] / J[0, 0]
            if not (J[0, 0] < 0) or not (lo < EF_new < hi):
                EF_new = 0.5 * (lo + hi)
            if hi - lo < 1e-14:
                EF = EF_new
                break
            EF = EF_new
        return EF, iters

    def inner_constraints(EF, s, mu0, b):
        s = np.asarray(s, dtype=float).copy()
        iters = 0
        if s.size == 0:
            return s, iters
        for i_in in range(1, 201):
            r, J, g, H = composition_residual(np.concatenate(([EF], s)), mu0, b)
            rc = r[1:]
            if np.max(np.abs(rc)) < newton_tol:
                break
            iters = i_in
            ds = cap_step(scaled_solve(J[1:, 1:], -rc))
            accepted = False
            if use_phi and np.max(np.abs(rc)) > 1e-6:
                grad_P = g[1:]
                slope = grad_P @ ds
                if not slope < 0:
                    ds = cap_step(scaled_solve(H[1:, 1:], -grad_P))
                    slope = grad_P @ ds
                if slope < 0:
                    P0 = phi_value(np.concatenate(([EF], s)), mu0, b, False)
                    lam = 1.0
                    for _ in range(40):
                        P1 = phi_value(np.concatenate(([EF], s + lam * ds)), mu0, b, False)
                        if np.isfinite(P1) and P1 <= P0 + 1e-4 * lam * slope:
                            accepted = True
                            break
                        lam = lam / 2
            if not accepted:
                merit = np.sum(rc**2)
                lam = 1.0
                for _ in range(40):
                    r_try = composition_residual(np.concatenate(([EF], s + lam * ds)), mu0, b)[0]
                    if np.all(np.isfinite(r_try)) and np.sum(r_try[1:]**2) < merit:
                        accepted = True
                        break
                    lam = lam / 2
            if not accepted:
                break
            s = s + lam * ds
        return s, iters

    def nested_composition(x, mu0, b):
        s = np.asarray(x[1:], dtype=float)
        iters = 0
        lo = tloop.Ev - 3
        hi = tloop.Ec + 3
        s_lo, it_in = inner_constraints(lo, s, mu0, b)
        iters += it_in
        r_lo = composition_residual(np.concatenate(([lo], s_lo)), mu0, b)[0]
        s_hi, it_in = inner_constraints(hi, s, mu0, b)
        iters += it_in
        r_hi = composition_residual(np.concatenate(([hi], s_hi)), mu0, b)[0]
        for _ in range(10):
            if r_lo[0] > 0:
                break
            lo = lo - 2
            s_lo, it_in = inner_constraints(lo, s_lo, mu0, b)
            iters += it_in
            r_lo = composition_residual(np.concatenate(([lo], s_lo)), mu0, b)[0]
        for _ in range(10):
            if r_hi[0] < 0:
                break
            hi = hi + 2
            s_hi, it_in = inner_constraints(hi, s_hi, mu0, b)
            iters += it_in
            r_hi = composition_residual(np.concatenate(([hi], s_hi)), mu0, b)[0]
        if not (r_lo[0] > 0 and r_hi[0] < 0):
            raise RuntimeError(f'KROGER.EQ: the reduced charge balance could not be bracketed at T = {tloop.T_equilibrium:g} K')
        s = s_lo
        EF = lo
        for _ in range(80):
            EF = 0.5 * (lo + hi)
            s, it_in = inner_constraints(EF, s, mu0, b)
            iters += it_in
            r = composition_residual(np.concatenate(([EF], s)), mu0, b)[0]
            if r[0] > 0:
                lo = EF
            else:
                hi = EF
            if hi - lo < 1e-13 or abs(r[0]) < newton_tol:
                break
        x, it_pol, res = newton_composition(np.concatenate(([EF], s)), mu0, b)
        return x, iters + it_pol, res

    def check_composition_feasible(b):
        free = np.ones(num_cs, dtype=bool)
        t = np.asarray(b, dtype=float).copy()
        if tloop.calc_method == 4:
            fixed_concentrations = np.atleast_1d(np.asarray(tloop.fixed_defects_concentrations, dtype=float)).ravel()
            for k_fd in tloop.fixed_defects_index:
                idx = _cs_slice(defects, k_fd)
                free[idx] = False
                t = t - comp_A @ cs_dm[idx[0], :] * fixed_concentrations[k_fd]
        W = comp_A @ cs_dm[free, :].T
        W = W[:, np.any(W != 0, axis=0)]
        rank_W = np.linalg.matrix_rank(W) if W.size else 0
        if rank_W < comp_m:
            raise ValueError(f'KROGER.EQ: a composition constraint cannot be changed by any free chargestate '
                             f'(constraint rows times dm have rank {rank_W} < {comp_m})')
        nt = np.linalg.norm(t)
        if nt > 0:
            t = t / nt
        nl = W.shape[1]
        f = np.concatenate((np.zeros(nl), [-1.0]))
        A_eq = np.hstack([W, -t[:, None]])
        b_eq = np.zeros(comp_m)
        bounds = [(1, None)] * nl + [(0, 1e6)]
        result = optimize.linprog(f, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')
        status_ok = result.status == 0 and result.x is not None and result.x[-1] > 0
        if not status_ok:
            raise ValueError(f'KROGER.EQ: the composition targets at T = {tloop.T_equilibrium:g} K cannot be reached by any '
                             'chemical potentials (they lie outside the cone of the defect composition vectors)')

    def EF_grid_maker():
        EF_inc = tloop.kBT_equilibrium / 2
        stop = np.ceil((tloop.Ec - tloop.Ev) / EF_inc) * EF_inc + 10 * EF_inc
        start = tloop.Ev - 10 * EF_inc
        num = int(np.floor((stop - start) / EF_inc + 1e-10)) + 1
        return start + EF_inc * np.arange(num)

    def EF_guess12():
        EF_grid = EF_grid_maker()
        errs = np.array([charge_balance12(EF) for EF in EF_grid])
        return EF_grid[int(np.argmin(errs**2))]

    def EF_fixed_mu_guess34():
        EF_grid = EF_grid_maker()
        mu_grids = []
        for i_el in indices_of_fixed_elements:
            lo, hi = np.asarray(tloop.fixed_elements_mu_ranges, dtype=float)[i_el]
            mu_inc = (hi - lo) / tloop.fixed_elements_mu_npoints
            num = int(np.floor((hi - lo) / mu_inc + 1e-10)) + 1
            mu_grids.append(lo + mu_inc * np.arange(num))
        best = np.inf
        guess = None
        for point in itertools.product(EF_grid, *mu_grids):
            value = total_balance34(np.array(point))
            if value < best:
                best = value
                guess = np.array(point)
        return guess

    def particle_swarm_search(lb, ub, swarm_size, initial_points=None):
        """Global search standing in for MATLAB particleswarm + patternsearch."""
        nvars = len(lb)
        iteration_limit = int(tloop.fixed_elements_swarm_iterlimit_base * nvars)
        population = max(5, int(np.ceil(swarm_size / max(nvars, 1))))
        population = min(population, 200)
        init = 'latinhypercube'
        if initial_points is not None:
            pts = np.atleast_2d(initial_points)
            rng = np.random.default_rng()
            extra = lb + (ub - lb) * rng.random((max(population * nvars - pts.shape[0], 5), nvars))
            init = np.vstack([np.clip(pts, lb, ub), extra])
        result = optimize.differential_evolution(total_balance34, list(zip(lb, ub)), maxiter=iteration_limit,
                                                 popsize=population, init=init, polish=False, tol=0,
                                                 atol=0)
        x, _ = _nelder_mead(total_balance34, result.x, tloop)
        return x

    # ------------------------------------------------------------------
    # main loop over temperatures
    # ------------------------------------------------------------------
    T_dep_fixed = conditions.T_dep_fixed_defect_flag
    fixed_defect_conc_all = np.asarray(conditions.fixed_defects_concentrations, dtype=float)
    EF_fixed_mu_from_last_T = None
    EF_fixed_mu_from_2nd_last_T = None
    for i1 in range(num_T):
        tloop.T_equilibrium = float(T_list[i1])
        tloop.kBT_equilibrium = float(kBT_list[i1])
        tloop.num_T_equilibrium = 1
        tloop.muT_equilibrium = np.array(muT_all[i1, :], dtype=float)
        if guesses_on:
            tloop.Ef_fixed_mu_guesses = guesses[i1, :]
        if T_dep_fixed == 'On':
            fixed_rows = np.atleast_2d(fixed_defect_conc_all)
            if fixed_rows.shape[0] == num_T:
                tloop.fixed_defects_concentrations = fixed_rows[i1, :].copy()
            else:
                raise ValueError('If T_dep_fixed_defect_flag is ON, then conditions.fixed_defect_concentrations has to be a '
                                 'vector with an entry for each T')
        elif T_dep_fixed == 'Off':
            if fixed_defect_conc_all.ndim == 2 and fixed_defect_conc_all.shape[1] != 1 and fixed_defect_conc_all.shape[0] != 1:
                raise ValueError('If T_dep_fixed_defect_flag is OFF, then conditions.fixed_defect_concentrations has to be a '
                                 'single value (scalar) appropriate for all temperatures')
        if conditions.T_dep_bands_flag == 'On':
            tloop.Eg = float(_vector(conditions.EgT_equilibrium)[i1])
            tloop.Ec = float(_vector(conditions.EcT_equilibrium)[i1])
            tloop.Ev = float(_vector(conditions.EvT_equilibrium)[i1])
            tloop.Nc = float(_vector(conditions.NcT_equilibrium)[i1])
            tloop.Nv = float(_vector(conditions.NvT_equilibrium)[i1])
        elif conditions.T_dep_bands_flag == 'Off':
            tloop.Eg = float(conditions.EgRef)
            tloop.Ec = float(conditions.EcRef)
            tloop.Ev = 0.0
            tloop.Nc = float(conditions.NcRef)
            tloop.Nv = float(conditions.NvRef)
        else:
            raise ValueError('T dependent band parameters must be ON or OFF')

        if tloop.calc_method in (1, 2):
            if EF_solver == 'grid_fzero':
                if guesses_on:
                    EF_guess = tloop.Ef_fixed_mu_guesses[0]
                elif i1 == 0:
                    EF_guess = EF_guess12()
                elif i1 == 1:
                    EF_guess = EF_out[0]
                else:
                    EF_guess = EF_out[i1 - 1] + 0.5 * (T_list[i1] - T_list[i1 - 1]) * \
                        (EF_out[i1 - 1] - EF_out[i1 - 2]) / (T_list[i1 - 1] - T_list[i1 - 2])
                EF_out[i1] = _fzero(charge_balance12, EF_guess)
            elif EF_solver == 'bracketed_newton':
                if guesses_on:
                    EF_guess = tloop.Ef_fixed_mu_guesses[0]
                elif i1 == 0:
                    EF_guess = 0.5 * (tloop.Ev + tloop.Ec)
                else:
                    EF_guess = EF_out[i1 - 1]
                EF_out[i1], newton_iterations_out[i1] = EF_bracketed(EF_guess, np.zeros(0), tloop.muT_equilibrium,
                                                                     np.zeros(0))
            else:
                raise ValueError('EF_solver_flag must be bracketed_newton or grid_fzero')
            n_out[i1], p_out[i1], sth1_out[i1], sth2_out[i1], _, carrier_conc_out[i1, :] = carrier_concentrations_at(EF_out[i1])
            N_cs_out[i1, :], dG_cs_out[i1, :] = chargestate_concentrations(np.concatenate(([EF_out[i1]], tloop.muT_equilibrium)))
            charge_bal_err_out[i1] = charge_balance12(EF_out[i1])
            mu_out[i1, :] = tloop.muT_equilibrium

        elif tloop.calc_method in (3, 4) and use_newton34:
            comp_b = comp_b_allT[i1, :]
            mu0 = tloop.muT_equilibrium
            if feasibility_check == 'On':
                check_composition_feasible(comp_b)
            gram = comp_A @ comp_A.T
            if i1 == 0:
                if guesses_on:
                    EF_guess = tloop.Ef_fixed_mu_guesses[0]
                    mu_guess = np.array(mu0, dtype=float)
                    mu_guess[indices_of_fixed_elements] = tloop.Ef_fixed_mu_guesses[1:]
                    s_guess = np.linalg.solve(gram, comp_A @ (mu_guess - mu0))
                else:
                    s_guess = np.zeros(comp_m)
                    EF_guess, _ = EF_bracketed(0.5 * (tloop.Ev + tloop.Ec), s_guess, mu0, comp_b)
            else:
                EF_guess = EF_out[i1 - 1]
                s_guess = np.linalg.solve(gram, comp_A @ (mu_out[i1 - 1, :] - mu0))
            x_sol, newton_iterations_out[i1], newton_res = newton_composition(np.concatenate(([EF_guess], s_guess)), mu0, comp_b)
            if newton_res > newton_tol:
                x_sol, it_fb, newton_res = nested_composition(np.concatenate(([EF_guess], s_guess)), mu0, comp_b)
                newton_iterations_out[i1] += it_fb
                newton_fallbacks_out[i1] = 1
            if newton_res > newton_tol:
                warnings.warn(f'KROGER.EQ: composition solve at T = {tloop.T_equilibrium:g} K stopped at residual {newton_res:g}')
            EF_out[i1] = x_sol[0]
            mu_out[i1, :] = mu0 + x_sol[1:] @ comp_A
            n_out[i1], p_out[i1], sth1_out[i1], sth2_out[i1], carrier_charge_sol, carrier_conc_out[i1, :] = \
                carrier_concentrations_at(EF_out[i1])
            N_cs_out[i1, :], dG_cs_out[i1, :] = chargestate_concentrations(np.concatenate(([EF_out[i1]], mu_out[i1, :])))
            charge_bal_err_out[i1] = np.sum(cs_q * N_cs_out[i1, :]) + carrier_charge_sol + tloop.Nd - tloop.Na
            element_bal_err_out[i1] = np.sum(np.abs(comp_A @ (cs_dm.T @ N_cs_out[i1, :]) - comp_b))
            tot_bal_err_out[i1] = abs(charge_bal_err_out[i1]) + element_bal_err_out[i1]

        elif tloop.calc_method in (3, 4):
            method = tloop.search_method_flag
            num_fixed = int(tloop.num_fixed_elements)
            nvars = num_fixed + 1
            kT = tloop.kBT_equilibrium
            mu_ranges = np.asarray(tloop.get('fixed_elements_mu_ranges', np.zeros((num_elements, 2))), dtype=float)
            if method in ('particleswarm_pattern', 'particleswarm_pattern_simplex'):
                initial_points = tloop.Ef_fixed_mu_guesses if guesses_on else None
                if i1 == 0:
                    lb = np.concatenate(([tloop.Ev - 5 * kT], mu_ranges[indices_of_fixed_elements, 0]))
                    ub = np.concatenate(([tloop.Ec + 5 * kT], mu_ranges[indices_of_fixed_elements, 1]))
                    particles = tloop.fixed_elements_swarm1_fine_factor * (ub - lb) / kT
                    swarm_size = np.ceil(max(tloop.fixed_elements_swarm1_min_size,
                                             min(tloop.fixed_elements_swarm1_max_size,
                                                 np.prod(particles) ** ((nvars - 1) / nvars))))
                else:
                    band = tloop.fixed_elements_swarm2_search_band_kB * kT
                    lb = EF_fixed_mu_from_last_T - band
                    ub = EF_fixed_mu_from_last_T + band
                    particles = np.full(nvars, tloop.fixed_elements_swarm2_fine_factor * tloop.fixed_elements_swarm2_search_band_kB)
                    swarm_size = np.ceil(max(tloop.fixed_elements_swarm2_min_size,
                                             min(tloop.fixed_elements_swarm2_max_size,
                                                 np.prod(particles) ** ((nvars - 1) / nvars))))
                EF_fixed_mu_vec_sol = particle_swarm_search(lb, ub, swarm_size, initial_points)
                if method == 'particleswarm_pattern_simplex':
                    EF_fixed_mu_vec_sol, _ = _nelder_mead(total_balance34, EF_fixed_mu_vec_sol, tloop)
            elif method == 'grid_fminsearch':
                if not guesses_on:
                    max_mu_range = np.max(np.abs(mu_ranges[:, 1] - mu_ranges[:, 0]))
                    start_kBT = kBT_list[0]
                    tloop.fixed_elements_mu_npoints = int(np.ceil(8 * max_mu_range / start_kBT))
                    if i1 == 0:
                        EF_fixed_mu_guess = EF_fixed_mu_guess34()
                    elif i1 == 1:
                        EF_fixed_mu_guess = EF_fixed_mu_from_last_T
                    else:
                        EF_fixed_mu_guess = EF_fixed_mu_from_last_T + 0.5 * (
                            (EF_fixed_mu_from_last_T - EF_fixed_mu_from_2nd_last_T) /
                            (T_list[i1 - 1] - T_list[i1 - 2])) * (T_list[i1] - T_list[i1 - 1])
                else:
                    EF_fixed_mu_guess = tloop.Ef_fixed_mu_guesses
                EF_fixed_mu_vec_sol, _ = _nelder_mead(total_balance34, EF_fixed_mu_guess, tloop)
                EF_fixed_mu_vec_sol, _ = _nelder_mead(total_balance34, EF_fixed_mu_vec_sol, tloop)
            else:
                raise ValueError('For case 3 & 4 calculations, search_method_flag must be one of the coded options')
            EF_full_mu_vec_sol = expand_fixed_mu_vec(EF_fixed_mu_vec_sol)
            EF_out[i1] = EF_full_mu_vec_sol[0]
            mu_out[i1, :] = EF_full_mu_vec_sol[1:]
            n_out[i1], p_out[i1], sth1_out[i1], sth2_out[i1], _, carrier_conc_out[i1, :] = carrier_concentrations_at(EF_out[i1])
            N_cs_out[i1, :], dG_cs_out[i1, :] = chargestate_concentrations(EF_full_mu_vec_sol)
            charge_bal_err_out[i1] = charge_balance34(EF_fixed_mu_vec_sol)
            element_bal_err_out[i1] = np.sum(fixed_element_balance34(EF_fixed_mu_vec_sol))
            tot_bal_err_out[i1] = total_balance34(EF_fixed_mu_vec_sol)
            EF_fixed_mu_from_2nd_last_T = EF_fixed_mu_from_last_T
            EF_fixed_mu_from_last_T = np.asarray(EF_fixed_mu_vec_sol, dtype=float)
        else:
            raise ValueError('calc method must be defined as 1,2,3, or 4 - check problem definition / setup')

    # defect totals and effective defect formation energies
    defect_prefactor = np.zeros((num_T, num_defects))
    for i2 in range(num_defects):
        idx = np.flatnonzero(cs_ID == i2)
        N_defects_out[:, i2] = N_cs_out[:, idx].sum(axis=1)
        dominant = np.argmax(N_cs_out[:, idx], axis=1)
        defect_prefactor[:, i2] = cs_prefactor[idx[dominant]]
    with np.errstate(divide='ignore'):
        dG_defects_out = -(kBT_list[:num_T, None]) * np.log(N_defects_out / defect_prefactor)

    sol = Struct()
    sol.defect_names = list(defects.defect_names)
    sol.cs_names = list(defects.cs_names)
    sol.T_equilibrium = T_list.copy()
    sol.Nd = conditions.Nd * np.ones(num_T)
    sol.Na = conditions.Na * np.ones(num_T)
    sol.EFn = EF_out
    sol.EFp = EF_out.copy()
    sol.n = n_out
    sol.p = p_out
    sol.sth1 = sth1_out
    sol.sth2 = sth2_out
    sol.carrier_names = list(carrier_names_out)
    sol.carrier_conc = carrier_conc_out
    sol.cs = N_cs_out
    sol.defects = N_defects_out
    sol.dG_cs = dG_cs_out
    sol.dG_defects = dG_defects_out
    sol.charge_bal_err = charge_bal_err_out
    sol.element_bal_err = element_bal_err_out
    sol.tot_bal_err = tot_bal_err_out
    sol.mu = mu_out
    sol.newton_iterations = newton_iterations_out
    sol.newton_fallbacks = newton_fallbacks_out
    sol.stoich, sol.element_totals = calc_stoich(sol, conditions, defects)
    return sol


def _calc_method(cm, defects):
    """Checks the fixed defects/elements and sets cm.calc_method (1-4)."""
    fixed_defects = np.atleast_1d(np.asarray(cm.fixed_defects, dtype=float)).ravel()
    fixed_conc_flag = np.atleast_1d(np.asarray(cm.fixed_conc_flag, dtype=float)).ravel()
    if fixed_defects.size != int(defects.num_defects):
        raise ValueError('conditions.fixed_defects has to be same size as num_defects')
    if fixed_conc_flag.size != int(defects.num_elements):
        raise ValueError('conditions.fixed_conc_flag has to be same size as # elements')
    if np.sum(fixed_defects) != cm.num_fixed_defects:
        raise ValueError('Something wrong with number of fixed defects')
    if np.sum(fixed_conc_flag) != cm.num_fixed_elements:
        raise ValueError('Something wrong with number of fixed elements')
    if np.sum(fixed_defects) == 0:
        cm.some_defects_fixed_flag = 0
        cm.fixed_defects_index = []
        cm.num_fixed_defects = 0
    else:
        cm.some_defects_fixed_flag = 1
        cm.fixed_defects_index = [int(i) for i in np.flatnonzero(fixed_defects == 1)]
        cm.num_fixed_defects = len(cm.fixed_defects_index)
    if np.sum(fixed_conc_flag) == 0:
        cm.some_elements_fixed_flag = 0
        cm.fixed_elements_index = []
        cm.num_fixed_elements = 0
        cm.open_elements_index = np.ones(fixed_conc_flag.shape)
    else:
        cm.some_elements_fixed_flag = 1
        cm.fixed_elements_index = [int(i) for i in np.flatnonzero(fixed_conc_flag == 1)]
        cm.num_fixed_elements = len(cm.fixed_elements_index)
        cm.open_elements_index = [int(i) for i in np.flatnonzero(fixed_conc_flag == 0)]
    if _flag_on(cm, 'fixed_composition_flag'):
        cm.some_elements_fixed_flag = 1
    cm.calc_method = {(0, 0): 1, (1, 0): 2, (0, 1): 3, (1, 1): 4}[(cm.some_defects_fixed_flag, cm.some_elements_fixed_flag)]
    return cm
