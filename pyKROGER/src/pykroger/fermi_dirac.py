"""Complete Fermi-Dirac integral of order 1/2 and its inverse.

MATLAB: core/n_Fermi_Dirac.m and core/eta_Fermi_Dirac.m.
"""

import numpy as np

_SERIES_A = np.array([0.35355339059327376, -0.0049500897298752548,
                      0.00014838577128872334, -4.4256301189967067e-6,
                      1.0063616447483109e-7, -4.2724054185732815e-10,
                      -1.1749265319309478e-10])


def n_Fermi_Dirac(eta, Nc3D=1.0):
    """Carrier density of a parabolic 3D band, ``Nc3D*F_{1/2}(eta)``.

    ``F_j(eta) = 1/Gamma(j+1) * Int_0^Inf x^j/(1+exp(x-eta)) dx`` and
    ``eta = (EF-Ec)/kBT`` for electrons (``(Ev-EF)/kBT`` for holes).
    Returns ``(nFD, dnFD_deta)`` with ``dnFD_deta = Nc3D*F_{-1/2}(eta)``,
    both with the shape of ``eta``.

    eta < -2: alternating series (exact, 40 terms).  eta >= -2: the
    half-order algorithm of N. Mohankumar and A. Natarajan, Phys. Stat. Sol.
    (b) 188, 635-644 (1995), 14-digit accuracy for eta in [-5, 25].
    """
    eta = np.asarray(eta, dtype=float)
    shape = eta.shape
    flat = eta.ravel()
    Nc3D = np.asarray(Nc3D, dtype=float)
    if Nc3D.size > 1:
        Nc3D = Nc3D.ravel()
    F12 = np.zeros(flat.shape)
    Fm12 = np.zeros(flat.shape)

    lo = flat < -2
    if np.any(lo):
        e1 = np.exp(flat[lo])
        s1 = np.zeros(e1.shape)
        s2 = np.zeros(e1.shape)
        term = e1.copy()
        for k in range(1, 41):
            s1 = s1 + term / k**1.5
            s2 = s2 + term / np.sqrt(k)
            term = -term * e1
        F12[lo] = s1
        Fm12[lo] = s2

    hi = ~lo
    if np.any(hi):
        eh = flat[hi]
        F12[hi] = _mohankumar_natarajan(0.5, eh) * 2 / np.sqrt(np.pi)
        Fm12[hi] = _mohankumar_natarajan(-0.5, eh) / np.sqrt(np.pi)

    nFD = (Nc3D * F12).reshape(shape)
    dnFD_deta = (Nc3D * Fm12).reshape(shape)
    return nFD, dnFD_deta


def _mohankumar_natarajan(aj, eta):
    """Int_0^Inf x^aj/(1+exp(x-eta)) dx (no 1/Gamma factor), aj = +-1/2."""
    h = 0.5
    integration_range = np.full(eta.shape, 8.0)
    pos = eta > 0
    integration_range[pos] = np.sqrt(eta[pos] + 64)
    nmax = np.floor(integration_range / h)
    if aj == -0.5:
        sum_trapezoid = 1.0 / (1.0 + np.exp(-eta))
    else:
        sum_trapezoid = np.zeros(eta.shape)
    with np.errstate(over='ignore'):
        for i in range(1, int(np.max(nmax)) + 1):
            u = i * h
            ff = 2 * (u ** (2 * aj + 1)) / (1 + np.exp(u * u - eta))
            use = i <= nmax
            sum_trapezoid[use] = sum_trapezoid[use] + ff[use]

    # residue (pole) correction
    pole_sum = np.zeros(eta.shape)
    active = np.ones(eta.shape, dtype=bool)
    pole_number = 0
    while np.any(active):
        pole_number = pole_number + 1
        bk = (2 * pole_number - 1) * np.pi
        rho = np.sqrt(eta**2 + bk**2)
        tk = np.zeros(eta.shape)
        neg = eta < 0
        zer = eta == 0
        pst = eta > 0
        tk[neg] = -aj * (np.arctan(-bk / eta[neg]) + np.pi)
        tk[zer] = 0.5 * np.pi * aj
        tk[pst] = aj * np.arctan(bk / eta[pst])
        rk = -(rho**aj)
        rk[neg] = -rk[neg]
        ak = (2 * np.pi / h) * np.sqrt(0.5 * (rho + eta))
        bk1 = (2 * np.pi / h) * np.sqrt(0.5 * (rho - eta))
        active = bk1 <= 14 * np.pi
        gama = np.exp(bk1[active])
        t1 = gama * np.sin(ak[active] + tk[active]) - np.sin(tk[active])
        t2 = 1 - 2 * gama * np.cos(ak[active]) + gama**2
        pole_sum[active] = pole_sum[active] + 4 * np.pi * rk[active] * t1 / t2
    return sum_trapezoid * h + pole_sum


def eta_Fermi_Dirac(n, Nc3D=1.0):
    """Inverse of :func:`n_Fermi_Dirac`: eta with ``n = Nc3D*F_{1/2}(eta)``.

    ``n`` is a scalar or array; ``n = 0`` gives ``eta = -inf``.
    r = n/Nc3D < exp(-2): series eta = ln(r) + sum_k A_k r^k (Joyce-Dixon
    coefficients extended to 7 terms); otherwise Newton iteration on
    ln(F_{1/2}).
    """
    n = np.asarray(n, dtype=float)
    Nc3D = np.asarray(Nc3D, dtype=float)
    if np.any(n < 0) or np.iscomplexobj(n):
        raise ValueError('n must be a non-negative real number')
    if np.any(Nc3D < 0) or np.iscomplexobj(Nc3D):
        raise ValueError('Nc3D must be a non-negative real number')
    shape = n.shape
    with np.errstate(divide='ignore', invalid='ignore'):
        r = (n.ravel() / Nc3D.ravel()) if Nc3D.size > 1 else n.ravel() / float(Nc3D)
    eta = np.full(r.shape, -np.inf)

    ser = (r > 0) & (r < np.exp(-2))
    if np.any(ser):
        rs = r[ser]
        rk = rs.copy()
        ds = np.zeros(rs.shape)
        for coefficient in _SERIES_A:
            ds = ds + coefficient * rk
            rk = rk * rs
        eta[ser] = np.log(rs) + ds

    nw = r >= np.exp(-2)
    if np.any(nw):
        rn = r[nw]
        lr = np.log(rn)
        en = (3 * np.sqrt(np.pi) * rn / 4) ** (2.0 / 3.0)
        small = rn < 1
        en[small] = lr[small] + rn[small] / np.sqrt(8)
        for _ in range(60):
            F, Fm = n_Fermi_Dirac(en, 1.0)
            step = (np.log(F) - lr) * F / Fm
            step = np.clip(step, -5, 5)
            en = en - step
            if np.max(np.abs(step)) < 1e-13:
                break
        eta[nw] = en
    return eta.reshape(shape)
