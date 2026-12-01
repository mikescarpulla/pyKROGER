"""Precipitate (cluster) size distributions in the kinetic models.

MATLAB: core/precips_new.m, precips_setup.m, precips_at_T.m,
precips_initial.m, precips_attach.m, precips_rates.m, precips_face_factors.m,
precips_sink_strength.m, precips_size_grid.m, precips_size_distribution.m.

A precipitate type is a Struct from :func:`precips_new`; several types are
a list.  Indices are 0-based: e.off is the first precipitate variable of a
type, e.mono the species of the attaching monomers, e.mono_car / pair_car
the species of the released carrier (-1 = none).
"""

import numpy as np
import scipy.sparse as sparse

from ..carriers import carrier_degeneracy
from ..functions import resolve
from ..io import EMPTY_CODE
from ..struct import Struct
from .diffusion import diffusion_capture_coefficient
from .network import E2_4PIEPS0, kinetic_bernoulli

EV_PER_J_M2 = 6.241509074e18 / 1e4  # J/m^2 -> eV/cm^2


def precips_new(name='precipitate'):
    """Definition of one precipitate type with default values (see the MATLAB help):
    G(N) = N g_unit(T) + gamma A1 N^(2/3) + E_extra(N); monomers attach_names;
    Brailsford-Bullough capture; sizes 2..N_explicit explicit, larger sizes
    in cells up to N_max growing by bin_ratio."""
    return Struct(name=name, unit_element_names=[], unit_element_counts=[], Omega=None, gamma=None, g_unit_T=[],
                  g_unit=[], g_unit_function=None, attach_names=[], attach_Ea=[], capture_r0=3e-8,
                  nucleation_radius=None, N_explicit=50, N_max=1e8, bin_ratio=1.25, E_extra=[], N_sites=None)


def _as_list(precips):
    return [precips] if isinstance(precips, dict) else list(precips)


def precips_setup(precips, model, defects):
    """Size cells, faces and attaching monomers of each precipitate type (T independent)."""
    cells_list = []
    off = 0
    element_names = list(defects.element_names)
    for d in _as_list(precips):
        e = Struct(name=d.name)
        u = np.zeros(int(defects.num_elements))
        for name, count in zip(d.unit_element_names, np.atleast_1d(d.unit_element_counts)):
            if name not in element_names:
                raise ValueError(f'precips_setup: element {name} of precipitate {d.name} is not in the database')
            u[element_names.index(name)] = count
        e.u = u
        if d.Omega is None or not d.Omega > 0:
            raise ValueError(f'precips_setup: precipitate {d.name} needs Omega (cm^3 per unit)')
        Ne = int(d.N_explicit)
        if Ne < 2:
            raise ValueError('precips_setup: N_explicit must be at least 2')
        a = list(range(2, Ne + 1))
        b = list(range(2, Ne + 1))
        lo = Ne + 1
        while lo <= d.N_max:
            W = max(1, int(np.floor((d.bin_ratio - 1) * lo + 0.5)))
            hi = min(lo + W - 1, d.N_max)
            a.append(lo)
            b.append(hi)
            lo = hi + 1
        a = np.array(a, dtype=float)
        b = np.array(b, dtype=float)
        nc = a.size
        e.N_explicit = Ne
        e.nexp = Ne - 1
        e.ncell = nc
        e.cell_a = a
        e.cell_b = b
        e.cell_W = b - a + 1
        e.cell_Nc = (a + b) / 2
        e.nz = nc
        e.off = off
        off += nc
        e.units = e.cell_Nc
        e.var_names = [f'{d.name}_{{{int(ak)}}}' if ak == bk else f'{d.name}_{{{int(ak)}-{int(bk)}}}' for ak, bk in zip(a, b)]
        e.nf = nc - 1
        e.face_h = e.cell_Nc[1:] - e.cell_Nc[:-1]
        e.face_x = 0.5 * (e.cell_Nc[1:] + e.cell_Nc[:-1]) - 0.5
        mono, sgn, Ea = [], [], []
        for k, name in enumerate(d.attach_names):
            Eak = d.attach_Ea[k] if len(d.attach_Ea) > k else 0
            js = [j for j, n in enumerate(model.names) if n == name]
            if not js:
                if name not in model.fam_names:
                    raise ValueError(f'precips_setup: {name} (attaching to {d.name}) is not a simulated defect or chargestate')
                js = list(model.fam_members[model.fam_names.index(name)])
            for j in js:
                dmj = model.dm[j]
                if np.max(np.abs(dmj - u)) < 1e-12:
                    s = 1
                elif np.max(np.abs(dmj + u)) < 1e-12:
                    s = -1
                else:
                    raise ValueError(f'precips_setup: {model.names[j]} does not add or remove exactly one unit of {d.name}')
                mono.append(j)
                sgn.append(s)
                Ea.append(Eak)
        if not any(s > 0 for s in sgn):
            raise ValueError(f'precips_setup: precipitate {d.name} needs at least one growth monomer (dm = +unit)')
        e.mono = np.array(mono, dtype=int)
        e.mono_sgn = np.array(sgn, dtype=float)
        e.mono_Ea = np.array(Ea, dtype=float)
        qm = model.q[e.mono]
        e.mono_car = -np.ones(e.mono.size, dtype=int)
        e.mono_nu = np.abs(qm)
        e.mono_car[qm > 0] = model.ih
        e.mono_car[qm < 0] = model.ie
        growth = np.flatnonzero(e.mono_sgn > 0)
        pa, pb = [], []
        for x in range(growth.size):
            for y in range(x, growth.size):
                pa.append(growth[x])
                pb.append(growth[y])
        e.pair_a = np.array(pa, dtype=int)
        e.pair_b = np.array(pb, dtype=int)
        Qp = qm[e.pair_a] + qm[e.pair_b]
        e.pair_nu = np.abs(Qp)
        e.pair_car = -np.ones(e.pair_a.size, dtype=int)
        e.pair_car[Qp > 0] = model.ih
        e.pair_car[Qp < 0] = model.ie
        e.pair_same = e.pair_a == e.pair_b
        cells_list.append(e)
    return cells_list


def _g_unit(d, T):
    if d.get('g_unit_function') is not None and d.g_unit_function != '':
        return float(resolve(d.g_unit_function)(T))
    T_table = np.atleast_1d(np.asarray(d.g_unit_T, dtype=float))
    g_table = np.atleast_1d(np.asarray(d.g_unit, dtype=float))
    if T_table.size == 1:
        return float(g_table[0])
    Tc = min(max(T, T_table.min()), T_table.max())
    return float(np.interp(Tc, T_table, g_table))


def precips_at_T(precips_cells, precips, model, conditions, T):
    """T-dependent tables of the precipitate kinetics (face size functions, radii,
    log rate constants of monomers and nucleation pairs)."""
    kT = conditions.kB * T
    data = []
    for e, d in zip(precips_cells, _as_list(precips)):
        t = Struct()
        gu = _g_unit(d, T)
        t.g_unit = gu
        r1 = (3 * d.Omega / (4 * np.pi)) ** (1 / 3)
        t.r1 = r1
        r0 = d.capture_r0
        if d.gamma is None:
            growth = e.mono[e.mono_sgn > 0]
            jm = growth[int(np.argmin(np.abs(model.q[growth])))]
            A1g = model.g[jm] - gu
        else:
            A1g = (36 * np.pi) ** (1 / 3) * d.Omega ** (2 / 3) * d.gamma * EV_PER_J_M2
        t.A1g = A1g
        E_extra = np.atleast_1d(np.asarray(d.E_extra, dtype=float)) if len(d.E_extra) else np.zeros(0)
        if E_extra.size > e.N_explicit - 1:
            raise ValueError(f'precips_at_T: E_extra of {d.name} may cover only the explicit sizes 2..N_explicit')
        Ex = np.zeros(e.N_explicit + 2)       # Ex[N] for N = 0..N_explicit + 1
        Ex[2:2 + E_extra.size] = E_extra
        t.Ex = Ex

        def rho(x):
            return (3 * d.Omega * x / (4 * np.pi)) ** (1 / 3) + r0

        x = e.face_x
        dG = A1g * ((x + 1) ** (2 / 3) - x ** (2 / 3))
        is_unit = (np.abs(e.face_h - 1) < 1e-12) & (np.abs(x - np.round(x)) < 1e-12)
        idx = np.flatnonzero(is_unit)
        xi = np.round(x[idx]).astype(int)
        inside = xi + 1 <= e.N_explicit + 1
        dG[idx[inside]] = dG[idx[inside]] + Ex[xi[inside] + 1] - Ex[xi[inside]]
        fh = np.zeros((e.nf, 4, 2))
        for pw in (1, 2):
            fh[:, 0, pw - 1] = rho(x) ** pw
            fh[:, 1, pw - 1] = rho(x) ** pw * np.exp(dG / kT)
            fh[:, 2, pw - 1] = rho(x + 1) ** pw
            fh[:, 3, pw - 1] = rho(x + 1) ** pw * np.exp(-dG / kT)
        t.face_h = fh
        t.rho_cell = rho(e.cell_Nc)
        nm = e.mono.size
        t.lA = np.full(nm, -np.inf)
        t.lB = np.full(nm, -np.inf)
        for m in range(nm):
            j = e.mono[m]
            Dm = model.D[j]
            if not Dm > 0:
                continue
            lA = np.log(4 * np.pi * Dm) - e.mono_Ea[m] / kT
            nu = e.mono_nu[m]
            cr = e.mono_car[m]
            lNc = model.lnN[cr] if nu > 0 else 0.0
            gc = model.g[cr] if nu > 0 else 0.0
            t.lA[m] = lA
            t.lB[m] = lA + model.lnN[j] - nu * lNc + (e.mono_sgn[m] * gu + nu * gc - model.g[j]) / kT
        rn = d.nucleation_radius if d.nucleation_radius is not None else 2 * r1 + r0
        Np = d.N_sites if d.N_sites is not None else 1 / d.Omega
        t.lnNP = np.log(Np)
        G2 = 2 * gu + A1g * 2 ** (2 / 3) + Ex[2]
        npair = e.pair_a.size
        t.lK = np.full(npair, -np.inf)
        t.lKb = np.full(npair, -np.inf)
        for x_index in range(npair):
            ja = e.mono[e.pair_a[x_index]]
            jb = e.mono[e.pair_b[x_index]]
            Ds = diffusion_capture_coefficient(model.D_axes[ja] + model.D_axes[jb])[0]
            if not Ds > 0:
                continue
            delta = model.q[ja] * model.q[jb] * E2_4PIEPS0 / (conditions.eps_r * kT * rn)
            fC = max(kinetic_bernoulli(delta)[0], 1e-300)
            lK = np.log(4 * np.pi * rn * Ds * fC) - max(e.mono_Ea[e.pair_a[x_index]], e.mono_Ea[e.pair_b[x_index]]) / kT
            if e.pair_same[x_index]:
                lK = lK + np.log(0.5)
            nu = e.pair_nu[x_index]
            cr = e.pair_car[x_index]
            lNc = model.lnN[cr] if nu > 0 else 0.0
            gc = model.g[cr] if nu > 0 else 0.0
            t.lK[x_index] = lK
            t.lKb[x_index] = lK + model.lnN[ja] + model.lnN[jb] - np.log(Np) - nu * lNc + \
                (G2 + nu * gc - model.g[ja] - model.g[jb]) / kT
        data.append(t)
    return data


def precips_initial(precips_cells, precips, model, conditions, T, c):
    """Initial cell populations: the constrained-equilibrium embryo distribution
    for the unit chemical potential of the monomers in c, floored at 1e-250."""
    kT = conditions.kB * T
    c = np.asarray(c, dtype=float).ravel()
    ie = model.ie
    x = np.log(c[ie]) - model.lnN[ie]
    delta, _ = carrier_degeneracy(np.array([[x]]), np.array([True]), np.array([1.0]), conditions)
    EF = model.car_E[ie] + kT * (x + delta[0, 0])
    data = precips_at_T(precips_cells, precips, model, conditions, T)
    z = np.zeros(sum(e.nz for e in precips_cells))
    for e, d, t in zip(precips_cells, _as_list(precips), data):
        growth = np.flatnonzero(e.mono_sgn > 0)
        j = e.mono[growth[int(np.argmax(c[e.mono[growth]]))]]
        mu_u = model.g[j] + model.q[j] * EF + kT * np.log(c[j] / np.exp(model.lnN[j]))
        Np = d.N_sites if d.N_sites is not None else 1 / d.Omega
        Ex = t.Ex

        def lf(N):
            return np.log(Np) - (N * t.g_unit + t.A1g * N ** (2 / 3) - N * mu_u) / kT

        zp = np.zeros(e.nz)
        for k in range(e.ncell):
            a, b = e.cell_a[k], e.cell_b[k]
            if b - a + 1 <= 400:
                Nn = np.arange(a, b + 1)
                lw = np.zeros(Nn.size)
            else:
                Nn = np.linspace(a, b, 2001)
                lw = np.full(Nn.size, np.log((b - a + 1) / 2001))
            lv = lf(Nn) + lw
            if b <= e.N_explicit:
                lv = lv - Ex[int(a)] / kT
            lmax = np.max(lv)
            lC = lmax + np.log(np.sum(np.exp(lv - lmax)))
            zp[k] = np.exp(max(lC, np.log(1e-250)))
        z[e.off:e.off + e.nz] = zp
    return z


def precips_attach(model, precips_cells, precips_data):
    """Appends the precipitate cells to the species list as immobile neutral
    pseudo-species (code EMPTY_CODE, carrier -1, family -1) with zero columns
    in the network matrices."""
    model = Struct(model)
    Ns0 = model.Ns
    nz = sum(e.nz for e in precips_cells)
    names = [n for e in precips_cells for n in e.var_names]
    dmz = np.zeros((nz, model.dm.shape[1]))
    for e in precips_cells:
        dmz[e.off:e.off + e.nz, :] = e.units[:, None] * e.u[None, :]
    model.names = list(model.names) + names
    model.code = np.concatenate([model.code, np.full(nz, EMPTY_CODE)])
    for field in ('q', 'g', 'lnN', 'D', 'D_depth'):
        model[field] = np.concatenate([model[field], np.zeros(nz)])
    model.D_axes = np.vstack([model.D_axes, np.zeros((nz, 3))])
    model.dm = np.vstack([model.dm, dmz])
    model.fam = np.concatenate([model.fam, -np.ones(nz, dtype=int)])
    model.carrier = np.concatenate([model.carrier, -np.ones(nz, dtype=int)])
    model.vth = np.concatenate([model.vth, np.full(nz, np.nan)])
    model.Ns_network = Ns0
    model.Ns = Ns0 + nz
    model.precips_index = Ns0 + np.arange(nz)
    model.is_precips = np.concatenate([np.zeros(Ns0, dtype=bool), np.ones(nz, dtype=bool)])
    model.precips_cells = precips_cells
    model.precips_data = precips_data
    rx = Struct(model.rx)
    R = rx.Mf.shape[0]
    rx.Mf = sparse.hstack([rx.Mf, sparse.csr_matrix((R, nz))]).tocsr()
    rx.Mb = sparse.hstack([rx.Mb, sparse.csr_matrix((R, nz))]).tocsr()
    rx.S = sparse.vstack([rx.S, sparse.csr_matrix((nz, R))]).tocsr()
    rx.Sabs = sparse.vstack([rx.Sabs, sparse.csr_matrix((nz, R))]).tocsr()
    if 'medB' in rx and rx.medB is not None:
        rx.medB = sparse.hstack([rx.medB, sparse.csr_matrix((rx.medB.shape[0], nz))]).tocsr()
    model.rx = rx
    if 'med' in model and 'A' in model.med:
        med = Struct(model.med)
        med.A = sparse.hstack([med.A, sparse.csr_matrix((med.A.shape[0], nz))]).tocsr()
        model.med = med
    return model


def precips_face_factors(s, h):
    """Exponential-fitting (Scharfetter-Gummel) factors g1, g2 of the size-space flux
    across a face of spacing h, and d ln g/ds (dl1, dl2)."""
    s = np.clip(np.asarray(s, dtype=float), -700, 700)
    h = np.asarray(h, dtype=float)
    g1 = np.ones(s.shape)
    g2 = np.ones(s.shape)
    dl1 = np.zeros(s.shape)
    dl2 = np.zeros(s.shape)
    small = np.abs(h * s) < 1e-6
    g1[small] = 1 + (1 - h[small]) * s[small] / 2
    g2[small] = 1 + (h[small] - 1) * s[small] / 2
    dl1[small] = (1 - h[small]) / 2 + (1 - h[small] ** 2) * s[small] / 12
    dl2[small] = dl1[small] + (h[small] - 1)
    large = ~small
    sL = s[large]
    hL = h[large]

    def log_abs_expm1(y):
        v = np.zeros(y.shape)
        pos = y > 0
        v[pos] = y[pos] + np.log(-np.expm1(-y[pos]))
        v[~pos] = np.log(-np.expm1(y[~pos]))
        return v

    lg1 = np.log(hL) + log_abs_expm1(sL) - log_abs_expm1(hL * sL)
    g1[large] = np.exp(lg1)
    g2[large] = np.exp(lg1 + (hL - 1) * sL)
    with np.errstate(over='ignore'):
        dl1[large] = -1 / np.expm1(-sL) + hL / np.expm1(-hL * sL)
    dl2[large] = dl1[large] + (hL - 1)
    return g1, g2, dl1, dl2


def precips_sink_strength(precips_cells, precips_data, z, k2_other):
    """Total Brailsford-Bullough sink strength k (cm^-1): k^2 - a k - b = 0."""
    a = 0.0
    b = k2_other
    for e, t in zip(precips_cells, precips_data):
        zp = z[e.off:e.off + e.nz]
        b = b + 4 * np.pi * np.sum(t.rho_cell * zp)
        a = a + 4 * np.pi * np.sum(t.rho_cell ** 2 * zp)
    a = max(a, 0)
    b = max(b, 0)
    return 0.5 * (a + np.sqrt(a ** 2 + 4 * b))


def precips_rates(precips_cells, precips_data, model, lnc, delcar, ddelcar, z, kbb, need_jacobian):
    """Production rates from precipitate nucleation, growth and dissolution at one point.

    Returns (Fc, Fz, Jcc, Jcz, Jzc, Jzz, aux, Gc, Gz): dc/dt of the species,
    dz/dt of the cells, Jacobian blocks (sparse; None without
    need_jacobian), aux (per type: J_net, J_gross, J_nucleation), and the
    gross turnovers.
    """
    lnc = np.asarray(lnc, dtype=float).ravel()
    delcar = np.asarray(delcar, dtype=float).ravel()
    ddelcar = np.asarray(ddelcar, dtype=float).ravel()
    z = np.asarray(z, dtype=float).ravel()
    Ns = lnc.size
    nz = z.size
    Fc = np.zeros(Ns)
    Fz = np.zeros(nz)
    Gc = np.zeros(Ns)
    Gz = np.zeros(nz)
    aux = []
    ci, cj, cv, czi, czj, czv, zci, zcj, zcv, zzi, zzj, zzv = ([] for _ in range(12))
    for e, t in zip(precips_cells, precips_data):
        iz = e.off + np.arange(e.nz)
        zp = z[iz]
        nf = e.nf
        kl = np.arange(nf)
        ku = kl + 1
        fl = zp[kl] / e.cell_W[kl]
        fu = zp[ku] / e.cell_W[ku]
        hh = e.face_h
        nm = e.mono.size
        am = np.zeros((nf, nm))
        bm = np.zeros((nf, nm))
        depA = [np.zeros((0, 2)) for _ in range(nm)]
        depB = [np.zeros((0, 2)) for _ in range(nm)]
        sA = np.zeros(nm)
        sB = np.zeros(nm)
        hcap1 = t.face_h[:, 0, 0] + kbb * t.face_h[:, 0, 1]
        hem2 = t.face_h[:, 1, 0] + kbb * t.face_h[:, 1, 1]
        hcap3 = t.face_h[:, 2, 0] + kbb * t.face_h[:, 2, 1]
        hem4 = t.face_h[:, 3, 0] + kbb * t.face_h[:, 3, 1]
        for m in range(nm):
            if not np.isfinite(t.lA[m]):
                continue
            j = e.mono[m]
            nu = e.mono_nu[m]
            cr = e.mono_car[m]
            dl = delcar[cr] if nu > 0 else 0.0
            ddl = ddelcar[cr] if nu > 0 else 0.0
            lcc = lnc[cr] if nu > 0 else 0.0
            phf = np.exp(min(t.lA[m] + lnc[j] - nu * dl, 690))
            phb = np.exp(min(t.lB[m] + nu * lcc, 690))
            dcap = np.array([[j, 1.0]])
            dem = np.zeros((0, 2))
            if nu > 0:
                dcap = np.vstack([dcap, [cr, -nu * ddl]])
                dem = np.array([[cr, nu]])
            if e.mono_sgn[m] > 0:
                am[:, m] = phf * hcap1
                bm[:, m] = phb * hem2
                depA[m], depB[m] = dcap, dem
                sA[m], sB[m] = -1, 1
            else:
                am[:, m] = phb * hem4
                bm[:, m] = phf * hcap3
                depA[m], depB[m] = dem, dcap
                sA[m], sB[m] = 1, -1
        A = am.sum(axis=1)
        B = bm.sum(axis=1)
        Ap = np.maximum(A, 1e-300)
        Bp = np.maximum(B, 1e-300)
        s = np.log(Bp) - np.log(Ap)
        g1, g2, dl1, dl2 = precips_face_factors(s, hh)
        Um = (g1 * fl)[:, None] * am
        Dm = (g2 * fu)[:, None] * bm
        U = Um.sum(axis=1)
        Dn = Dm.sum(axis=1)
        Jn = (U - Dn) / hh
        np.add.at(Fz, iz[kl], -Jn)
        np.add.at(Fz, iz[ku], Jn)
        np.add.at(Gz, iz[kl], (U + Dn) / hh)
        np.add.at(Gz, iz[ku], (U + Dn) / hh)
        for m in range(nm):
            j = e.mono[m]
            SU = Um[:, m].sum()
            SD = Dm[:, m].sum()
            Fc[j] += sA[m] * SU + sB[m] * SD
            Gc[j] += SU + SD
            nu = e.mono_nu[m]
            if nu > 0:
                cr = e.mono_car[m]
                Fc[cr] -= nu * (sA[m] * SU + sB[m] * SD)
                Gc[cr] += nu * (SU + SD)
        entry = Struct(J_net=Jn, J_gross=(U + Dn) / hh, J_nucleation=0.0)
        if need_jacobian:
            dJ_dl = g1 * A / (e.cell_W[kl] * hh)
            dJ_du = -g2 * B / (e.cell_W[ku] * hh)
            zzi.extend([iz[kl], iz[kl], iz[ku], iz[ku]])
            zzj.extend([iz[kl], iz[ku], iz[kl], iz[ku]])
            zzv.extend([-dJ_dl, -dJ_du, dJ_dl, dJ_du])
            for m in range(nm):
                j = e.mono[m]
                dUl = g1 * am[:, m] / e.cell_W[kl]
                dDu = g2 * bm[:, m] / e.cell_W[ku]
                nu = e.mono_nu[m]
                rows = [j] if nu == 0 else [j, e.mono_car[m]]
                weights = [1.0] if nu == 0 else [1.0, -nu]
                for row, w in zip(rows, weights):
                    czi.append(np.full(2 * nf, row))
                    czj.extend([e.off + kl, e.off + ku])
                    czv.extend([w * sA[m] * dUl, w * sB[m] * dDu])
            xs = np.unique(np.concatenate([dep[:, 0] for dep in depA + depB if dep.size] or [np.zeros(0)])).astype(int)
            for xi in xs:
                dam = np.zeros((nf, nm))
                dbm = np.zeros((nf, nm))
                for m in range(nm):
                    if depA[m].size:
                        dam[:, m] = depA[m][depA[m][:, 0] == xi, 1].sum() * am[:, m]
                    if depB[m].size:
                        dbm[:, m] = depB[m][depB[m][:, 0] == xi, 1].sum() * bm[:, m]
                dsx = dbm.sum(axis=1) / Bp - dam.sum(axis=1) / Ap
                dUm = (g1 * fl)[:, None] * (dam + am * (dl1 * dsx)[:, None])
                dDm = (g2 * fu)[:, None] * (dbm + bm * (dl2 * dsx)[:, None])
                dJ = (dUm.sum(axis=1) - dDm.sum(axis=1)) / hh
                zci.extend([iz[kl], iz[ku]])
                zcj.append(np.full(2 * nf, xi))
                zcv.extend([-dJ, dJ])
                for m in range(nm):
                    j = e.mono[m]
                    v = sA[m] * dUm[:, m].sum() + sB[m] * dDm[:, m].sum()
                    ci.append([j])
                    cj.append([xi])
                    cv.append([v])
                    nu = e.mono_nu[m]
                    if nu > 0:
                        ci.append([e.mono_car[m]])
                        cj.append([xi])
                        cv.append([-nu * v])
        for x_index in range(e.pair_a.size):
            if not np.isfinite(t.lK[x_index]):
                continue
            ja = e.mono[e.pair_a[x_index]]
            jb = e.mono[e.pair_b[x_index]]
            nu = e.pair_nu[x_index]
            cr = e.pair_car[x_index]
            dl = delcar[cr] if nu > 0 else 0.0
            ddl = ddelcar[cr] if nu > 0 else 0.0
            lcc = lnc[cr] if nu > 0 else 0.0
            phf = np.exp(min(t.lK[x_index] + lnc[ja] + lnc[jb] - nu * dl, 690))
            phb = np.exp(min(t.lKb[x_index] + nu * lcc, 690))
            f2 = zp[0]
            jn = phf - phb * f2
            gn = phf + phb * f2
            entry.J_nucleation += jn
            Fz[iz[0]] += jn
            Gz[iz[0]] += gn
            Fc[ja] -= jn
            Fc[jb] -= jn
            Gc[ja] += gn
            Gc[jb] += gn
            if nu > 0:
                Fc[cr] += nu * jn
                Gc[cr] += nu * gn
            if need_jacobian:
                djc = -nu * ddl * phf - nu * phb * f2
                zci.append([iz[0], iz[0]])
                zcj.append([ja, jb])
                zcv.append([phf, phf])
                ci.append([ja, ja, jb, jb])
                cj.append([ja, jb, ja, jb])
                cv.append([-phf] * 4)
                czi.append([ja, jb])
                czj.append([iz[0], iz[0]])
                czv.append([phb, phb])
                zzi.append([iz[0]])
                zzj.append([iz[0]])
                zzv.append([-phb])
                if nu > 0:
                    zci.append([iz[0]])
                    zcj.append([cr])
                    zcv.append([djc])
                    ci.append([ja, jb, cr, cr, cr])
                    cj.append([cr, cr, ja, jb, cr])
                    cv.append([-djc, -djc, nu * phf, nu * phf, nu * djc])
                    czi.append([cr])
                    czj.append([iz[0]])
                    czv.append([-nu * phb])
        aux.append(entry)
    if not need_jacobian:
        return Fc, Fz, None, None, None, None, aux, Gc, Gz

    def assemble(i, j, v, shape):
        if not i:
            return sparse.csr_matrix(shape)
        i = np.concatenate([np.atleast_1d(a) for a in i]).astype(int)
        j = np.concatenate([np.atleast_1d(a) for a in j]).astype(int)
        v = np.concatenate([np.atleast_1d(a) for a in v]).astype(float)
        return sparse.csr_matrix((v, (i, j)), shape=shape)

    Jcc = assemble(ci, cj, cv, (Ns, Ns))
    Jcz = assemble(czi, czj, czv, (Ns, nz))
    Jzc = assemble(zci, zcj, zcv, (nz, Ns))
    Jzz = assemble(zzi, zzj, zzv, (nz, nz))
    return Fc, Fz, Jcc, Jcz, Jzc, Jzz, aux, Gc, Gz


def precips_sink_strength_columns(precips_cells, precips_data, z, k2_other):
    """precips_sink_strength at many points: z is nz x J, returns J values."""
    z = np.atleast_2d(np.asarray(z, dtype=float))
    a = np.zeros(z.shape[1])
    b = np.full(z.shape[1], float(k2_other))
    for e, t in zip(precips_cells, precips_data):
        zp = z[e.off:e.off + e.nz]
        b = b + 4 * np.pi * (t.rho_cell @ zp)
        a = a + 4 * np.pi * ((t.rho_cell ** 2) @ zp)
    a = np.maximum(a, 0)
    b = np.maximum(b, 0)
    return 0.5 * (a + np.sqrt(a ** 2 + 4 * b))


def precips_rates_columns(precips_cells, precips_data, model, lnc, delcar, ddelcar, z, kbb, need_jacobian):
    """precips_rates at many points at once (the nodes of the 1D model).

    lnc (Ns x J, network species), delcar, ddelcar (K x J), z (nz x J), kbb
    (J).  Returns (Fc, Fz, Gc, Gz, rows, cols, values): the production rates
    and gross turnovers (Ns x J, nz x J) and, with need_jacobian, the Jacobian
    as triplets common to every point: rows and cols index the combined
    vector [species (Ns); cells (nz)], values is n x J (derivatives w.r.t.
    ln c for species columns, w.r.t. z for cell columns), as the blocks of
    :func:`precips_rates` at each point.
    """
    lnc = np.atleast_2d(np.asarray(lnc, dtype=float))
    delcar = np.atleast_2d(np.asarray(delcar, dtype=float))
    ddelcar = np.atleast_2d(np.asarray(ddelcar, dtype=float))
    z = np.atleast_2d(np.asarray(z, dtype=float))
    kbb = np.atleast_1d(np.asarray(kbb, dtype=float))
    Ns, J = lnc.shape
    nz = z.shape[0]
    Fc = np.zeros((Ns, J))
    Fz = np.zeros((nz, J))
    Gc = np.zeros((Ns, J))
    Gz = np.zeros((nz, J))
    rows = []
    cols = []
    values = []

    def add(r, c, v):
        r = np.atleast_1d(np.asarray(r, dtype=int))
        c = np.atleast_1d(np.asarray(c, dtype=int))
        v = np.asarray(v, dtype=float).reshape(-1, J)
        rows.append(r)
        cols.append(c)
        values.append(v)

    ones = np.ones(J)
    for e, t in zip(precips_cells, precips_data):
        iz = e.off + np.arange(e.nz)
        cell_rows = Ns + iz
        zp = z[iz]
        nf = e.nf
        kl = np.arange(nf)
        ku = kl + 1
        fl = zp[kl] / e.cell_W[kl][:, None]
        fu = zp[ku] / e.cell_W[ku][:, None]
        hh = e.face_h[:, None]
        nm = e.mono.size
        am = np.zeros((nf, nm, J))
        bm = np.zeros((nf, nm, J))
        depA = [[] for _ in range(nm)]
        depB = [[] for _ in range(nm)]
        sA = np.zeros(nm)
        sB = np.zeros(nm)
        hcap1 = t.face_h[:, 0, 0][:, None] + kbb[None, :] * t.face_h[:, 0, 1][:, None]
        hem2 = t.face_h[:, 1, 0][:, None] + kbb[None, :] * t.face_h[:, 1, 1][:, None]
        hcap3 = t.face_h[:, 2, 0][:, None] + kbb[None, :] * t.face_h[:, 2, 1][:, None]
        hem4 = t.face_h[:, 3, 0][:, None] + kbb[None, :] * t.face_h[:, 3, 1][:, None]
        for m in range(nm):
            if not np.isfinite(t.lA[m]):
                continue
            j = e.mono[m]
            nu = e.mono_nu[m]
            cr = e.mono_car[m]
            dl = delcar[cr] if nu > 0 else 0.0 * ones
            ddl = ddelcar[cr] if nu > 0 else 0.0 * ones
            lcc = lnc[cr] if nu > 0 else 0.0 * ones
            phf = np.exp(np.minimum(t.lA[m] + lnc[j] - nu * dl, 690))
            phb = np.exp(np.minimum(t.lB[m] + nu * lcc, 690))
            dcap = [(j, ones)]
            dem = []
            if nu > 0:
                dcap.append((cr, -nu * ddl))
                dem = [(cr, nu * ones)]
            if e.mono_sgn[m] > 0:
                am[:, m, :] = phf[None, :] * hcap1
                bm[:, m, :] = phb[None, :] * hem2
                depA[m], depB[m] = dcap, dem
                sA[m], sB[m] = -1, 1
            else:
                am[:, m, :] = phb[None, :] * hem4
                bm[:, m, :] = phf[None, :] * hcap3
                depA[m], depB[m] = dem, dcap
                sA[m], sB[m] = 1, -1
        A = am.sum(axis=1)
        B = bm.sum(axis=1)
        Ap = np.maximum(A, 1e-300)
        Bp = np.maximum(B, 1e-300)
        s = np.log(Bp) - np.log(Ap)
        g1, g2, dl1, dl2 = precips_face_factors(s, np.broadcast_to(hh, s.shape))
        Um = (g1 * fl)[:, None, :] * am
        Dm = (g2 * fu)[:, None, :] * bm
        U = Um.sum(axis=1)
        Dn = Dm.sum(axis=1)
        Jn = (U - Dn) / hh
        gross_face = (U + Dn) / hh
        Fz[iz[kl]] -= Jn
        Fz[iz[ku]] += Jn
        Gz[iz[kl]] += gross_face
        Gz[iz[ku]] += gross_face
        for m in range(nm):
            j = e.mono[m]
            SU = Um[:, m, :].sum(axis=0)
            SD = Dm[:, m, :].sum(axis=0)
            Fc[j] += sA[m] * SU + sB[m] * SD
            Gc[j] += SU + SD
            nu = e.mono_nu[m]
            if nu > 0:
                cr = e.mono_car[m]
                Fc[cr] -= nu * (sA[m] * SU + sB[m] * SD)
                Gc[cr] += nu * (SU + SD)
        if need_jacobian:
            dJ_dl = g1 * A / (e.cell_W[kl][:, None] * hh)
            dJ_du = -g2 * B / (e.cell_W[ku][:, None] * hh)
            add(cell_rows[kl], cell_rows[kl], -dJ_dl)
            add(cell_rows[kl], cell_rows[ku], -dJ_du)
            add(cell_rows[ku], cell_rows[kl], dJ_dl)
            add(cell_rows[ku], cell_rows[ku], dJ_du)
            for m in range(nm):
                j = e.mono[m]
                dUl = g1 * am[:, m, :] / e.cell_W[kl][:, None]
                dDu = g2 * bm[:, m, :] / e.cell_W[ku][:, None]
                nu = e.mono_nu[m]
                targets = [(j, 1.0)] if nu == 0 else [(j, 1.0), (e.mono_car[m], -nu)]
                for row, w in targets:
                    add(np.full(nf, row), cell_rows[kl], w * sA[m] * dUl)
                    add(np.full(nf, row), cell_rows[ku], w * sB[m] * dDu)
            dependencies = sorted({int(x) for dep in depA + depB for x, _ in dep})
            for xi in dependencies:
                dam = np.zeros((nf, nm, J))
                dbm = np.zeros((nf, nm, J))
                for m in range(nm):
                    coefficient = sum((v for x, v in depA[m] if x == xi), np.zeros(J))
                    dam[:, m, :] = coefficient[None, :] * am[:, m, :]
                    coefficient = sum((v for x, v in depB[m] if x == xi), np.zeros(J))
                    dbm[:, m, :] = coefficient[None, :] * bm[:, m, :]
                dsx = dbm.sum(axis=1) / Bp - dam.sum(axis=1) / Ap
                dUm = (g1 * fl)[:, None, :] * (dam + am * (dl1 * dsx)[:, None, :])
                dDm = (g2 * fu)[:, None, :] * (dbm + bm * (dl2 * dsx)[:, None, :])
                dJ = (dUm.sum(axis=1) - dDm.sum(axis=1)) / hh
                add(cell_rows[kl], np.full(nf, xi), -dJ)
                add(cell_rows[ku], np.full(nf, xi), dJ)
                for m in range(nm):
                    j = e.mono[m]
                    v = sA[m] * dUm[:, m, :].sum(axis=0) + sB[m] * dDm[:, m, :].sum(axis=0)
                    add(j, xi, v)
                    nu = e.mono_nu[m]
                    if nu > 0:
                        add(e.mono_car[m], xi, -nu * v)
        for x_index in range(e.pair_a.size):
            if not np.isfinite(t.lK[x_index]):
                continue
            ja = e.mono[e.pair_a[x_index]]
            jb = e.mono[e.pair_b[x_index]]
            nu = e.pair_nu[x_index]
            cr = e.pair_car[x_index]
            dl = delcar[cr] if nu > 0 else 0.0 * ones
            ddl = ddelcar[cr] if nu > 0 else 0.0 * ones
            lcc = lnc[cr] if nu > 0 else 0.0 * ones
            phf = np.exp(np.minimum(t.lK[x_index] + lnc[ja] + lnc[jb] - nu * dl, 690))
            phb = np.exp(np.minimum(t.lKb[x_index] + nu * lcc, 690))
            f2 = zp[0]
            jn = phf - phb * f2
            gn = phf + phb * f2
            Fz[iz[0]] += jn
            Gz[iz[0]] += gn
            Fc[ja] -= jn
            Fc[jb] -= jn
            Gc[ja] += gn
            Gc[jb] += gn
            if nu > 0:
                Fc[cr] += nu * jn
                Gc[cr] += nu * gn
            if need_jacobian:
                djc = -nu * ddl * phf - nu * phb * f2
                add([cell_rows[0], cell_rows[0]], [ja, jb], np.vstack([phf, phf]))
                add([ja, ja, jb, jb], [ja, jb, ja, jb], np.vstack([-phf] * 4))
                add([ja, jb], [cell_rows[0], cell_rows[0]], np.vstack([phb, phb]))
                add([cell_rows[0]], [cell_rows[0]], -phb)
                if nu > 0:
                    add([cell_rows[0]], [cr], djc)
                    add([ja, jb, cr, cr, cr], [cr, cr, ja, jb, cr],
                        np.vstack([-djc, -djc, nu * phf, nu * phf, nu * djc]))
                    add([cr], [cell_rows[0]], -nu * phb)
    if need_jacobian and rows:
        rows = np.concatenate(rows)
        cols = np.concatenate(cols)
        values = np.vstack(values)
    else:
        rows = np.zeros(0, dtype=int)
        cols = np.zeros(0, dtype=int)
        values = np.zeros((0, J))
    return Fc, Fz, Gc, Gz, rows, cols, values


def precips_size_grid(precips_cells, unit_radius_cm):
    """Size cells of each type for reporting: sizes, radii (nm) and the 0-based
    precipitate variable indices."""
    unit_radius_cm = np.atleast_1d(unit_radius_cm)
    grid = []
    for k, e in enumerate(precips_cells):
        r_nm = 1e7 * unit_radius_cm[k]
        grid.append(Struct(name=e.name, size_lower=e.cell_a.copy(), size_upper=e.cell_b.copy(), size_center=e.cell_Nc.copy(),
                           radius_lower_nm=r_nm * (e.cell_a - 0.5) ** (1 / 3),
                           radius_upper_nm=r_nm * (e.cell_b + 0.5) ** (1 / 3),
                           radius_center_nm=r_nm * e.cell_Nc ** (1 / 3),
                           variable_index=e.off + np.arange(e.nz)))
    return grid


def precips_size_distribution(size_grid, cell_concentrations, type_index=0):
    """Size distribution (histogram) of one precipitate type from cell populations."""
    g = size_grid[type_index]
    values = np.asarray(cell_concentrations, dtype=float).ravel()
    if values.size != g.size_center.size:
        values = values[g.variable_index]
    out = Struct(name=g.name, size_lower=g.size_lower, size_upper=g.size_upper, size_center=g.size_center,
                 radius_lower_nm=g.radius_lower_nm, radius_upper_nm=g.radius_upper_nm, radius_center_nm=g.radius_center_nm)
    out.number_per_cell = values
    out.number_per_unit_size = values / (g.size_upper - g.size_lower + 1)
    out.number_per_nm = values / (g.radius_upper_nm - g.radius_lower_nm)
    out.number_total = values.sum()
    out.units_total = np.sum(values * g.size_center)
    out.mean_size = out.units_total / max(out.number_total, 1e-300)
    out.mean_radius_nm = np.sum(values * g.radius_center_nm) / max(out.number_total, 1e-300)
    return out
