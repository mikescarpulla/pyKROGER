"""Electronic carriers: band carriers and localized (self-trapped) carriers.

MATLAB: core/carrier_list.m, carrier_concentrations.m, carrier_degeneracy.m,
carrier_lnr_from_eta.m, carrier_potential.m, carrier_legacy_totals.m.

Indices are 0-based in pyKROGER: ``conditions.carrier_site_index`` points
into ``conditions.num_sites`` with 0 for the first sublattice.
"""

import numpy as np

from .fermi_dirac import eta_Fermi_Dirac, n_Fermi_Dirac
from .struct import Struct


def _as_list(value):
    if isinstance(value, str):
        return [value]
    return [str(v) for v in np.asarray(value, dtype=object).ravel()]


def _numeric_column(value, K, default):
    v = np.asarray(value, dtype=float).ravel()
    if v.size == 1:
        v = np.full(K, v[0])
    if v.size != K:
        raise ValueError('carrier_list: every carrier_* vector must have one entry per carrier')
    v = v.copy()
    v[np.isnan(v)] = default
    return v


def carrier_list(Ec, Ev, Nc, Nv, conditions):
    """Electronic carriers of the material at one temperature.

    Ec, Ev, Nc, Nv: band edges (eV, KROGER scale) and effective densities of
    states (cm^-3) of the reference conduction and valence bands at this T.

    Carrier specification (parallel lists in ``conditions``, one entry per
    carrier): ``carrier_names``, ``carrier_kind`` ('band' or 'localized'),
    ``carrier_q`` (-1 electron-like, +1 hole-like), ``carrier_band_ref``
    ('CB' or 'VB'), ``carrier_dE`` (level relative to that edge, eV),
    ``carrier_N_ratio`` (band carriers: DOS = ratio*Nc or ratio*Nv),
    ``carrier_site_index`` (localized: 0-based index into num_sites),
    ``carrier_degen`` (localized: degeneracy of an occupied site, default 1).
    Without ``carrier_names`` the legacy KROGER set is used: e-, h+ and, if
    ``sth_flag == 1``, STH1 and STH2 (E_relax_sth1/2 above Ev, on
    num_sites[2] and num_sites[3]).

    Returns a Struct with names, kind, band_ref (lists), q, E, N, degen,
    is_band, is_electron, sgn (arrays of length K) and K.
    """
    if 'carrier_names' in conditions:
        names = _as_list(conditions.carrier_names)
        K = len(names)
        kind = _as_list(conditions.carrier_kind)
        q = _numeric_column(conditions.carrier_q, K, np.nan)
        band_ref = _as_list(conditions.carrier_band_ref)
        dE = _numeric_column(conditions.carrier_dE, K, 0.0)
        N_ratio = _numeric_column(conditions.get('carrier_N_ratio', np.nan), K, np.nan)
        site = _numeric_column(conditions.get('carrier_site_index', np.nan), K, np.nan)
        degen = _numeric_column(conditions.get('carrier_degen', 1.0), K, 1.0)
    else:
        names = ['e^{-}', 'h^{+}']
        kind = ['band', 'band']
        q = np.array([-1.0, 1.0])
        band_ref = ['CB', 'VB']
        dE = np.array([0.0, 0.0])
        N_ratio = np.array([1.0, 1.0])
        site = np.array([np.nan, np.nan])
        degen = np.array([1.0, 1.0])
        use_sth = 'sth_flag' in conditions and conditions.sth_flag == 1
        if use_sth:
            names = names + ['STH_{1}^{+1}', 'STH_{2}^{+1}']
            kind = kind + ['localized', 'localized']
            q = np.append(q, [1.0, 1.0])
            band_ref = band_ref + ['VB', 'VB']
            dE = np.append(dE, [conditions.E_relax_sth1, conditions.E_relax_sth2])
            N_ratio = np.append(N_ratio, [np.nan, np.nan])
            site = np.append(site, [2, 3])
            degen = np.append(degen, [1.0, 1.0])
        K = len(names)
    if len(kind) != K or len(band_ref) != K:
        raise ValueError('carrier_list: carrier_names, carrier_kind and carrier_band_ref must have the same length')

    cl = Struct()
    cl.K = K
    cl.names = names
    cl.kind = kind
    cl.band_ref = band_ref
    cl.q = q
    cl.degen = degen
    cl.is_band = np.array([k == 'band' for k in kind])
    is_localized = np.array([k == 'localized' for k in kind])
    if not np.all(cl.is_band | is_localized):
        raise ValueError('carrier_list: carrier_kind must be band or localized')
    if np.any(np.abs(q) != 1):
        raise ValueError('carrier_list: carrier_q must be -1 or +1')
    cl.is_electron = q < 0
    cl.sgn = -q
    is_CB = np.array([b == 'CB' for b in band_ref])
    is_VB = np.array([b == 'VB' for b in band_ref])
    if not np.all(is_CB | is_VB):
        raise ValueError('carrier_list: carrier_band_ref must be CB or VB')
    cl.E = np.zeros(K)
    cl.E[is_CB] = Ec + dE[is_CB]
    cl.E[is_VB] = Ev + dE[is_VB]
    cl.N = np.zeros(K)
    num_sites = np.asarray(conditions.get('num_sites', []), dtype=float).ravel()
    for k in range(K):
        if cl.is_band[k]:
            if not N_ratio[k] > 0:
                raise ValueError(f'carrier_list: band carrier {names[k]} needs carrier_N_ratio > 0')
            cl.N[k] = N_ratio[k] * (Nc if is_CB[k] else Nv)
        else:
            if not (site[k] >= 0) or site[k] > num_sites.size - 1:
                raise ValueError(f'carrier_list: localized carrier {names[k]} needs a valid carrier_site_index into num_sites')
            cl.N[k] = degen[k] * num_sites[int(site[k])]
    return cl


def _fd_threshold(conditions):
    threshold = conditions.get('FD_threshold_kT', 3)
    blend = conditions.get('FD_blend_kT', 1)
    return threshold, blend


def carrier_degeneracy(x, is_band, degen, conditions):
    """Degeneracy (activity) correction of electronic carriers.

    x = ln(c/N) (K x J), is_band (K,), degen (K,).  Returns
    ``(delta, ddelta)`` with delta = eta - x and ddelta = d(delta)/dx.
    Band carriers: eta = F_{1/2}^{-1}(c/N).  Localized carriers (lattice gas):
    delta = -ln(1 - g e^x), continued linearly beyond c = (1-1e-6) N_sites.
    ``conditions.Boltz_or_FD_flag``: 'Boltz' (delta = 0), 'FD' (exact) or
    'Hybrid' (band carriers Boltzmann below eta = -FD_threshold_kT, exact
    above, smoothstep blend over FD_blend_kT; defaults 3 and 1).
    """
    x = np.atleast_2d(np.asarray(x, dtype=float))
    delta = np.zeros(x.shape)
    ddelta = np.zeros(x.shape)
    flag = str(conditions.Boltz_or_FD_flag).lower()
    if flag == 'boltz':
        return delta, ddelta
    is_FD = flag == 'fd'
    is_hybrid = flag == 'hybrid'
    if not (is_FD or is_hybrid):
        raise ValueError('Boltz_or_FD_flag must be Boltz, FD or Hybrid')
    threshold, blend = _fd_threshold(conditions)
    eta_hi = -threshold
    eta_lo = eta_hi - blend
    J = x.shape[1]
    is_band = np.asarray(is_band, dtype=bool).ravel()
    degen = np.asarray(degen, dtype=float).ravel()

    rb = np.flatnonzero(is_band)
    if rb.size:
        xb = x[rb, :]
        xcut = -40 if is_FD else eta_lo - 0.1
        act = xb > xcut
        db = np.zeros(xb.shape)
        ddb = np.zeros(xb.shape)
        if np.any(act):
            xa = xb[act]
            eta = eta_Fermi_Dirac(np.exp(xa), 1.0)
            F, Fm = n_Fermi_Dirac(eta, 1.0)
            deta_dx = F / Fm
            d_fd = eta - xa
            dd_fd = deta_dx - 1
            if is_FD:
                db[act] = d_fd
                ddb[act] = dd_fd
            else:
                w = eta_hi - eta_lo
                tt = np.clip((eta - eta_lo) / w, 0, 1)
                s = 3 * tt**2 - 2 * tt**3
                ds_deta = 6 * tt * (1 - tt) / w
                db[act] = s * d_fd
                ddb[act] = ds_deta * deta_dx * d_fd + s * dd_fd
        delta[rb, :] = db
        ddelta[rb, :] = ddb

    rl = np.flatnonzero(~is_band)
    if rl.size:
        g = np.repeat(degen[rl][:, None], J, axis=1)
        y = g * np.exp(x[rl, :])
        y0 = 1 - 1e-6
        with np.errstate(divide='ignore', invalid='ignore'):
            dl = -np.log(1 - np.minimum(y, y0))
            ddl = y / (1 - y)
        over = y > y0
        if np.any(over):
            x0 = np.log(y0 / g[over])
            d0 = -np.log(1 - y0)
            dd0 = y0 / (1 - y0)
            xo = x[rl, :]
            dl[over] = d0 + dd0 * (xo[over] - x0)
            ddl[over] = dd0
        delta[rl, :] = dl
        ddelta[rl, :] = ddl
    return delta, ddelta


def carrier_lnr_from_eta(eta, is_band, degen, conditions):
    """Inverse of :func:`carrier_degeneracy`: x = ln(c/N) from eta (K x J)."""
    eta = np.atleast_2d(np.asarray(eta, dtype=float))
    x = eta.copy()
    flag = str(conditions.Boltz_or_FD_flag).lower()
    if flag == 'boltz':
        return x
    is_FD = flag == 'fd'
    J = eta.shape[1]
    is_band = np.asarray(is_band, dtype=bool).ravel()
    degen = np.asarray(degen, dtype=float).ravel()

    rb = np.flatnonzero(is_band)
    if rb.size:
        eb = eta[rb, :]
        if is_FD:
            xb = np.log(n_Fermi_Dirac(eb, 1.0)[0])
        else:
            threshold, blend = _fd_threshold(conditions)
            eta_hi = -threshold
            eta_lo = eta_hi - blend
            xb = eb.copy()
            hi = eb >= eta_hi
            if np.any(hi):
                xb[hi] = np.log(n_Fermi_Dirac(eb[hi], 1.0)[0])
            mid = (eb > eta_lo - 0.1) & (eb < eta_hi)
            if np.any(mid):
                em = eb[mid].ravel()
                xm = em - 0.01
                for _ in range(40):
                    d, dd = carrier_degeneracy(xm[None, :], np.array([True]), np.array([1.0]), conditions)
                    res = xm + d[0] - em
                    xm = xm - res / (1 + dd[0])
                    if np.max(np.abs(res)) < 1e-14:
                        break
                xb[mid] = xm
        x[rb, :] = xb

    rl = np.flatnonzero(~is_band)
    if rl.size:
        el = eta[rl, :]
        zl = el + np.log(np.repeat(degen[rl][:, None], J, axis=1))
        softplus = np.maximum(zl, 0) + np.log1p(np.exp(-np.abs(zl)))
        x[rl, :] = el - softplus
    return x


def carrier_concentrations(EF, kBT, Ec, Ev, Nc, Nv, conditions, derivative=False):
    """Concentrations of all electronic carriers at Fermi level(s) EF.

    EF: scalar or vector of J Fermi levels (eV).  Returns ``(c, cl)``, or
    ``(c, cl, dc_dEF)`` with ``derivative=True``: c and dc_dEF are K x J
    (one row per carrier of :func:`carrier_list`).  The net carrier charge
    density is ``(cl.q[:, None]*c).sum(axis=0)`` (units of e).
    """
    cl = carrier_list(Ec, Ev, Nc, Nv, conditions)
    EF = np.atleast_1d(np.asarray(EF, dtype=float)).ravel()
    eta = (cl.sgn[:, None] * EF[None, :] - (cl.sgn * cl.E)[:, None]) / kBT
    if str(conditions.Boltz_or_FD_flag).lower() == 'boltz':
        x = eta
    else:
        x = carrier_lnr_from_eta(eta, cl.is_band, cl.degen, conditions)
    c = cl.N[:, None] * np.exp(x)
    if derivative:
        _, dd = carrier_degeneracy(x, cl.is_band, cl.degen, conditions)
        dc_dEF = c * cl.sgn[:, None] / (1 + dd) / kBT
        return c, cl, dc_dEF
    return c, cl


def carrier_legacy_totals(c, cl):
    """Carrier totals as in the KROGER solution fields.

    Returns ``(n, p, sth1, sth2)`` (arrays of length J): all band electrons,
    all band holes, and the first two localized hole-like carriers (0 if none).
    """
    c = np.atleast_2d(c)
    J = c.shape[1]
    band_electron = cl.is_band & cl.is_electron
    band_hole = cl.is_band & ~cl.is_electron
    localized_holes = np.flatnonzero(~cl.is_band & ~cl.is_electron)
    n = c[band_electron, :].sum(axis=0)
    p = c[band_hole, :].sum(axis=0)
    sth1 = np.zeros(J)
    sth2 = np.zeros(J)
    if localized_holes.size >= 1:
        sth1 = c[localized_holes[0], :]
    if localized_holes.size >= 2:
        sth2 = c[localized_holes[1], :]
    return n, p, sth1, sth2


_GAUSS8_NODES, _GAUSS8_WEIGHTS = np.polynomial.legendre.leggauss(8)


def carrier_potential(EF, kBT, Ec, Ev, Nc, Nv, conditions):
    """Carrier part of the convex potential of the equilibrium problem.

    Phi = sum over carriers of kBT * integral of c d(eta), so that
    dPhi/dEF = -(net carrier charge).  EF is a scalar.
    """
    cl = carrier_list(Ec, Ev, Nc, Nv, conditions)
    phi = 0.0
    for k in range(cl.K):
        E = cl.E[k]
        if cl.q[k] < 0:
            edge = E - 30 * kBT
            if EF <= edge:
                c, _ = carrier_concentrations(EF, kBT, Ec, Ev, Nc, Nv, conditions)
                phi = phi + kBT * c[k, 0]
                continue
            a = edge
            b = EF
        else:
            edge = E + 30 * kBT
            if EF >= edge:
                c, _ = carrier_concentrations(EF, kBT, Ec, Ev, Nc, Nv, conditions)
                phi = phi + kBT * c[k, 0]
                continue
            a = EF
            b = edge
        num_panels = max(1, int(np.ceil((b - a) / kBT)))
        h = (b - a) / num_panels
        mid = a + h * (np.arange(1, num_panels + 1) - 0.5)
        nodes = (mid[None, :] + 0.5 * h * _GAUSS8_NODES[:, None]).T.ravel()
        weights = np.tile(0.5 * h * _GAUSS8_WEIGHTS, num_panels)
        c, _ = carrier_concentrations(np.concatenate(([edge], nodes)), kBT, Ec, Ev, Nc, Nv, conditions)
        phi = phi + kBT * c[k, 0] + np.sum(weights * c[k, 1:])
    return phi
