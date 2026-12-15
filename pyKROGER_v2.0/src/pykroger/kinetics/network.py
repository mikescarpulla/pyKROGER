"""Reaction network of the kinetic models.

MATLAB: core/kinetic_network.m, kinetic_network_at_T.m,
kinetic_mediated_reactions.m, kinetic_bernoulli.m, kinetic_reaction_rates.m,
kinetic_reaction_jacobian.m, kinetic_qe_concentrations.m.

Mass action: rate = kf*prod(c_reac^nu) - kb*prod(c_prod^nu) with
  'diffusion' : kf = 4 pi rc D_capture(A+B) fCoulomb exp(-Ea/kBT)
  'arrhenius' : kf = k0 exp(-Ea/kBT)
  'SRH'       : kf = sigma vth exp(-Ea/kBT)
and kb by detailed balance ('DetailedBalance'), an attempt frequency over the
barrier ('Eb_attempt') or a stored reaction free energy ('delta_G').

Index conventions (0-based): rx.reac/rx.prod hold species indices;
rx.diffpair is -1 for reactions that are not diffusion limited; rx.jb is -1
when there is no SRH band carrier; rx.tri.mult is 0 (no carrier factor) or
1 + carrier index (row of [ones; ddelcar]).
"""

import warnings

import numpy as np
import scipy.sparse as sparse

from ..carriers import carrier_concentrations
from ..struct import Struct
from .diffusion import diffusion_capture_coefficient
from .frozen_processes import frozen_process_settings, reaction_kind
from .species import kinetic_species

E2_4PIEPS0 = 1.439964548e-7  # e^2/(4 pi eps0) in eV*cm


def kinetic_bernoulli(x):
    """B(x) = x/(exp(x)-1) and dB/dx, robust for all real x."""
    x = np.asarray(x, dtype=float)
    scalar = x.ndim == 0
    x = np.atleast_1d(x)
    B = np.zeros(x.shape)
    dB = np.zeros(x.shape)
    small = np.abs(x) < 1e-4
    xs = x[small]
    B[small] = 1 - xs / 2 + xs**2 / 12
    dB[small] = -0.5 + xs / 6
    big = ~small
    xb = x[big]
    with np.errstate(over='ignore', invalid='ignore'):
        em1 = np.expm1(xb)
        Bb = xb / em1
    Bb[np.isinf(em1)] = 0
    B[big] = Bb
    with np.errstate(invalid='ignore'):
        dB[big] = Bb * (1 - xb - Bb) / xb
    if scalar:
        return B[0], dB[0]
    return B, dB


def _coulomb(qa, qb, eps_r, kT, rc, use):
    if use:
        fC = kinetic_bernoulli(qa * qb * E2_4PIEPS0 / (eps_r * kT * rc))[0]
    else:
        fC = 1.0
    return max(fC, 1e-300)


def _resolve(side_names, stoich, names):
    index = {name: i for i, name in reversed(list(enumerate(names)))}
    out = []
    for name, nu in zip(side_names, stoich):
        if not name or nu == 0:
            continue
        if name not in index:
            return None
        if nu != round(nu):
            raise ValueError(f'kinetic_network: non-integer stoichiometry for {name}')
        out.extend([index[name]] * int(round(nu)))
    return np.array(out, dtype=int)


def _mediators(defects, conditions, sp):
    med = Struct(n=0, sp=np.zeros(0, dtype=int), A=sparse.csr_matrix((0, sp.Ns)))
    if conditions.get('mediated_diffusion_flag', 'Off') != 'On':
        med.pk = med.pm = np.zeros(0, dtype=int)
        med.pw = np.zeros(0)
        return med
    use_concentration = conditions.get('mediated_diffusion_norm', 'site_fraction') == 'concentration'
    rows, cols, vals = [], [], []
    mediated = []
    mediator_names = defects.get('cs_diffusion_mediator_name', [''] * int(defects.num_cs))
    for i in range(sp.Ns):
        k = sp.code[i]
        if k < 0:
            continue
        name = mediator_names[k]
        if not name or sp.D[i] <= 0:
            continue
        members = [j for j, n in enumerate(sp.names) if n == name]
        if not members and name in sp.fam_names:
            members = list(sp.fam_members[sp.fam_names.index(name)])
        mediated.append(i)
        n = len(mediated) - 1
        if not members:
            warnings.warn(f'kinetic_network: mediator {name} of {sp.names[i]} is not simulated - {sp.names[i]} will not diffuse')
            continue
        for m in members:
            rows.append(n)
            cols.append(m)
            vals.append(1.0 if use_concentration else np.exp(-sp.lnN[m]))
    med.n = len(mediated)
    med.sp = np.array(mediated, dtype=int)
    med.A = sparse.csr_matrix((vals, (rows, cols)), shape=(med.n, sp.Ns))
    coo = med.A.tocoo()
    order = np.lexsort((coo.row, coo.col))
    med.pk = coo.row[order].astype(int)
    med.pm = coo.col[order].astype(int)
    med.pw = coo.data[order]
    if med.n > 0:
        print(f'Mediated diffusion on for {med.n} chargestates')
    return med


def kinetic_mediated_reactions(rx, med, D, S, Ns):
    """Diffusion-limited reactions of mediated species: kf, kb scale with
    s_r = (DA aA + DB aB)/(DA + DB), aX = mediator activity (1 if unmediated)."""
    rx.nmed = 0
    rx.medR = np.zeros(0, dtype=int)
    rx.medB0 = np.zeros(0)
    rx.medB = sparse.csr_matrix((0, Ns))
    rx.mt = Struct(i=np.zeros(0, dtype=int), rm=np.zeros(0, dtype=int), r=np.zeros(0, dtype=int),
                   m=np.zeros(0, dtype=int), coef=np.zeros(0))
    if med.n == 0:
        return rx
    A = sparse.csr_matrix(med.A)
    position = {int(s): k for k, s in enumerate(med.sp)}
    rows, cols, vals = [], [], []
    medR, medB0 = [], []
    for r in range(len(rx.lkf)):
        pair = rx.diffpair[r]
        if not np.all(pair >= 0):
            continue
        if pair[0] not in position and pair[1] not in position:
            continue
        Dsum = D[pair[0]] + D[pair[1]]
        b0 = 0.0
        medR.append(r)
        nr = len(medR) - 1
        for X in pair:
            if X in position:
                row = A.getrow(position[X]).tocoo()
                for m, w in sorted(zip(row.col, row.data)):
                    rows.append(nr)
                    cols.append(m)
                    vals.append(D[X] * w / Dsum)
            else:
                b0 += D[X] / Dsum
        medB0.append(b0)
    rx.nmed = len(medR)
    rx.medR = np.array(medR, dtype=int)
    rx.medB0 = np.array(medB0)
    rx.medB = sparse.csr_matrix((vals, (rows, cols)), shape=(rx.nmed, Ns))
    S = sparse.csc_matrix(S)
    mi, mrm, mr, mm, mc = [], [], [], [], []
    for k in range(rx.nmed):
        r = rx.medR[k]
        column = S.getcol(r).tocoo()
        brow = rx.medB.getrow(k).tocoo()
        b_items = sorted(zip(brow.col, brow.data))
        for si, sv in sorted(zip(column.row, column.data)):
            for m, b in b_items:
                mi.append(si)
                mrm.append(k)
                mr.append(r)
                mm.append(m)
                mc.append(sv * b)
    rx.mt = Struct(i=np.array(mi, dtype=int), rm=np.array(mrm, dtype=int), r=np.array(mr, dtype=int),
                   m=np.array(mm, dtype=int), coef=np.array(mc, dtype=float))
    return rx


def kinetic_network(defects, conditions, T, rxns):
    """Species list and reaction network (with rate constants) at temperature T (K).

    Reactions come only from the rxns database (open, not frozen); a
    reaction with a species that is not simulated is left out with a
    warning, and so is a reaction frozen by conditions.frozen_processes
    (its kind, kinetics.frozen_processes.reaction_kind, or its name).  Returns the species Struct of :func:`kinetic_species` plus R,
    rx (the network) and med (mediated diffusion).
    """
    kT = conditions.kB * T
    sp = kinetic_species(defects, conditions, T)
    names = sp.names
    q = sp.q
    g = sp.g
    lnN = sp.lnN
    D = sp.D
    Ns = sp.Ns
    K = sp.ncar
    med = _mediators(defects, conditions, sp)
    reac, prod, lkf, lkb_override, dG_override, src, labels, categories = [], [], [], [], [], [], [], []
    diffpair, rcode, rc_list, coul, Ea_list, k0_list, jb, kbcode, kb_k0 = [], [], [], [], [], [], [], [], []
    num_closed = num_frozen = num_zero = num_frozen_by_process = 0
    dropped = []
    frozen = frozen_process_settings(conditions)
    unknown = [name for name in frozen.reactions if name not in list(rxns.rxn_names)]
    if unknown:
        raise ValueError(f'conditions.frozen_processes.reactions: {unknown[0]} is not a reaction of the rxns database')
    kinds = []
    reactant_names = rxns.reactant_names
    product_names = rxns.product_names
    for r in range(int(rxns.num_rxns)):
        if not rxns.open_rxns[r]:
            num_closed += 1
            continue
        if rxns.frozen_rxns[r]:
            num_frozen += 1
            continue
        ir = _resolve(reactant_names[r], np.atleast_2d(rxns.r_stoich)[r], names)
        ip = _resolve(product_names[r], np.atleast_2d(rxns.p_stoich)[r], names)
        if ir is None or ip is None:
            dropped.append(rxns.rxn_names[r])
            continue
        kind = reaction_kind(ir, ip, sp)
        if kind in frozen.reaction_kinds or rxns.rxn_names[r] in frozen.reactions:
            num_frozen_by_process += 1
            continue
        Ea = rxns.E_activation[r]
        if np.isnan(Ea):
            Ea = 0.0
        rate_type = rxns.rate_type[r]
        pair = [-1, -1]
        code = 0
        rc_value = np.nan
        coul_value = 0.0
        k0_value = np.nan
        jb_value = -1
        if rate_type == 'diffusion':
            if ir.size != 2:
                raise ValueError(f'kinetic_network: diffusion-limited reaction {r} ({rxns.rxn_names[r]}) must have exactly two reactants')
            rc = rxns.capture_radius[r]
            if not rc > 0:
                raise ValueError(f'kinetic_network: reaction {r} ({rxns.rxn_names[r]}) needs a capture_radius')
            Dsum = diffusion_capture_coefficient(sp.D_axes[ir[0]] + sp.D_axes[ir[1]])[0]
            if Dsum <= 0:
                num_zero += 1
                continue
            use_coulomb = rxns.coulomb_flag[r] != 0
            fC = _coulomb(q[ir[0]], q[ir[1]], conditions.eps_r, kT, rc, use_coulomb)
            lk = np.log(4 * np.pi * rc * Dsum * fC) - Ea / kT
            pair = [int(ir[0]), int(ir[1])]
            code = 1
            rc_value = rc
            coul_value = float(use_coulomb)
        elif rate_type == 'arrhenius':
            k0 = rxns.k0[r]
            if not k0 > 0:
                num_zero += 1
                continue
            lk = np.log(k0) - Ea / kT
            code = 2
            k0_value = k0
        elif rate_type == 'SRH':
            band_reactant = ~np.isnan(sp.vth[ir])
            if not np.any(band_reactant):
                raise ValueError(f'kinetic_network: SRH reaction {r} ({rxns.rxn_names[r]}) has no band-carrier reactant')
            j = int(ir[np.flatnonzero(band_reactant)[0]])
            sigma = rxns.sigma[r]
            if not sigma > 0:
                num_zero += 1
                continue
            lk = np.log(sigma * sp.vth[j]) - Ea / kT
            code = 3
            k0_value = sigma
            jb_value = j
        else:
            raise ValueError(f'kinetic_network: unknown rate_type {rate_type}')
        reac.append(ir)
        prod.append(ip)
        lkf.append(lk)
        src.append(r)
        labels.append(rxns.rxn_names[r])
        categories.append(rxns.rxn_category[r])
        kinds.append(kind)
        diffpair.append(pair)
        rcode.append(code)
        rc_list.append(rc_value)
        coul.append(coul_value)
        Ea_list.append(Ea)
        k0_list.append(k0_value)
        jb.append(jb_value)
        lko = np.nan
        dGo = np.nan
        kb_mode = rxns.kb_mode[r]
        kbc = 0
        kbk0 = np.nan
        if kb_mode == 'Eb_attempt':
            Eb = np.sum(g[ir]) - np.sum(g[ip])
            lko = np.log(rxns.kb_k0[r]) - Eb / kT
            kbc = 1
            kbk0 = rxns.kb_k0[r]
        elif kb_mode == 'delta_G':
            dGo = rxns.delta_G[r]
            if np.isnan(dGo):
                raise ValueError(f'kinetic_network: reaction {r} ({rxns.rxn_names[r]}) has kb_mode delta_G but no delta_G')
            kbc = 2
        lkb_override.append(lko)
        dG_override.append(dGo)
        kbcode.append(kbc)
        kb_k0.append(kbk0)
    if dropped:
        warnings.warn(f'kinetic_network: {len(dropped)} reactions involve species that are not simulated and were left out, '
                      f'e.g. {"; ".join(dropped[:5])}')

    R = len(lkf)
    rx = Struct()
    rx.reac = reac
    rx.prod = prod
    rx.src = np.array(src, dtype=int)
    rx.label = labels
    rx.category = categories
    rx.kind = kinds
    rx.diffpair = np.array(diffpair, dtype=int).reshape(-1, 2)
    rx.rcode = np.array(rcode, dtype=int)
    rx.rc = np.array(rc_list, dtype=float)
    rx.coul = np.array(coul, dtype=float)
    rx.Ea = np.array(Ea_list, dtype=float)
    rx.k0 = np.array(k0_list, dtype=float)
    rx.jb = np.array(jb, dtype=int)
    rx.kbcode = np.array(kbcode, dtype=int)
    rx.kb_k0 = np.array(kb_k0, dtype=float)
    rx.lkb_override = np.array(lkb_override, dtype=float)
    rx.dG_override = np.array(dG_override, dtype=float)

    def side_matrix(sides):
        rows = np.concatenate([np.full(s.size, r) for r, s in enumerate(sides)]) if sides else np.zeros(0, dtype=int)
        cols = np.concatenate(sides) if sides else np.zeros(0, dtype=int)
        return sparse.csr_matrix((np.ones(rows.size), (rows, cols)), shape=(R, Ns))

    Mf = side_matrix(reac)
    Mb = side_matrix(prod)
    S = (Mb - Mf).T.tocsr()
    rx.Mf = Mf
    rx.Mb = Mb
    rx.S = S
    rx.Sabs = abs(S)
    rx.lkf = np.array(lkf, dtype=float)
    dG = Mb @ g - Mf @ g
    use_dG = ~np.isnan(rx.dG_override)
    dG[use_dG] = rx.dG_override[use_dG]
    rx.lkb = rx.lkf + Mf @ lnN - Mb @ lnN + dG / kT
    override = ~np.isnan(rx.lkb_override)
    rx.lkb[override] = rx.lkb_override[override]
    rx.Cf = Mf[:, sp.icar].toarray()
    rx.Cb = Mb[:, sp.icar].toarray()
    charge_error = np.abs(S.T @ q)
    bad = np.flatnonzero(charge_error > 1e-12)
    if bad.size:
        raise ValueError(f'kinetic_network: reaction {rx.label[bad[0]]} does not conserve charge')
    element_error = np.max(np.abs(S.T @ sp.dm), axis=1) if R else np.zeros(0)
    bad = np.flatnonzero(element_error > 1e-12)
    if bad.size:
        raise ValueError(f'kinetic_network: reaction {rx.label[bad[0]]} does not conserve atoms')

    ti, tk, tr, tc, tw, tm = [], [], [], [], [], []
    Sc = S.tocsc()
    for r in range(R):
        column = Sc.getcol(r).tocoo()
        s_items = sorted(zip(column.row, column.data))
        f_row = Mf.getrow(r).tocoo()
        f_items = sorted(zip(f_row.col, f_row.data))
        b_row = Mb.getrow(r).tocoo()
        b_items = sorted(zip(b_row.col, b_row.data))
        for si, sv in s_items:
            for kf_, cf_ in f_items:
                ti.append(si); tk.append(kf_); tr.append(r); tc.append(sv * cf_); tw.append(1); tm.append(0)  # noqa: E702
            for kb_, cb_ in b_items:
                ti.append(si); tk.append(kb_); tr.append(r); tc.append(-sv * cb_); tw.append(2); tm.append(0)  # noqa: E702
            for kc in range(K):
                if rx.Cb[r, kc] != 0:
                    ti.append(si); tk.append(sp.icar[kc]); tr.append(r); tc.append(-sv * rx.Cb[r, kc]); tw.append(1); tm.append(kc + 1)  # noqa: E702
                if rx.Cf[r, kc] != 0:
                    ti.append(si); tk.append(sp.icar[kc]); tr.append(r); tc.append(sv * rx.Cf[r, kc]); tw.append(2); tm.append(kc + 1)  # noqa: E702
    tri = Struct()
    tri.i = np.array(ti, dtype=int)
    tri.k = np.array(tk, dtype=int)
    tri.r = np.array(tr, dtype=int)
    tri.coef = np.array(tc, dtype=float)
    tri.which = np.array(tw, dtype=int)
    tri.mult = np.array(tm, dtype=int)
    tri.rowE = tri.r + (tri.which - 1) * R
    rx.tri = tri
    rx = kinetic_mediated_reactions(rx, med, D, S, Ns)

    model = Struct(sp)
    model.R = R
    model.rx = rx
    model.med = med
    model.rxn_counts = Struct(used=R, closed=num_closed, frozen=num_frozen, zero_rate=num_zero, not_simulated=len(dropped),
                              frozen_by_process=num_frozen_by_process)
    return model


def kinetic_network_at_T(model, defects, conditions, T):
    """Re-evaluates every T-dependent quantity of a network at a new T without
    rebuilding its structure (equals kinetic_network at T for the same species
    and reactions)."""
    kT = conditions.kB * T
    sp = kinetic_species(defects, conditions, T)
    if sp.Ns != model.Ns:
        raise ValueError('kinetic_network_at_T: the species list changed with temperature')
    model = Struct(model)
    for field in ('bands', 'g', 'lnN', 'D', 'D_axes', 'D_depth', 'vth', 'car_E'):
        model[field] = sp[field]
    rx = Struct(model.rx)
    lk = np.zeros(model.R)
    is_diffusion = rx.rcode == 1
    is_arrhenius = rx.rcode == 2
    is_SRH = rx.rcode == 3
    if np.any(is_diffusion):
        i1 = rx.diffpair[is_diffusion, 0]
        i2 = rx.diffpair[is_diffusion, 1]
        rc = rx.rc[is_diffusion]
        Dsum = diffusion_capture_coefficient(model.D_axes[i1] + model.D_axes[i2])
        fC = np.ones(rc.size)
        use = rx.coul[is_diffusion] != 0
        if np.any(use):
            delta = model.q[i1[use]] * model.q[i2[use]] * E2_4PIEPS0 / (conditions.eps_r * kT * rc[use])
            fC[use] = kinetic_bernoulli(delta)[0]
        fC = np.maximum(fC, 1e-300)
        lk[is_diffusion] = np.log(4 * np.pi * rc * Dsum * fC) - rx.Ea[is_diffusion] / kT
    lk[is_arrhenius] = np.log(rx.k0[is_arrhenius]) - rx.Ea[is_arrhenius] / kT
    if np.any(is_SRH):
        lk[is_SRH] = np.log(rx.k0[is_SRH] * model.vth[rx.jb[is_SRH]]) - rx.Ea[is_SRH] / kT
    rx.lkf = lk
    dG = rx.Mb @ model.g - rx.Mf @ model.g
    use_dG = ~np.isnan(rx.dG_override)
    dG[use_dG] = rx.dG_override[use_dG]
    rx.lkb = rx.lkf + rx.Mf @ model.lnN - rx.Mb @ model.lnN + dG / kT
    is_Eb = rx.kbcode == 1
    if np.any(is_Eb):
        Eb = rx.Mf[is_Eb] @ model.g - rx.Mb[is_Eb] @ model.g
        rx.lkb[is_Eb] = np.log(rx.kb_k0[is_Eb]) - Eb / kT
    rx = kinetic_mediated_reactions(rx, model.med, model.D, rx.S, model.Ns)
    model.rx = rx
    return model


def kinetic_reaction_rates(rx, c, lnc, delcar):
    """Mass-action rates for one or many points (columns of c, lnc: Ns x J).

    delcar: K x J carrier degeneracy corrections.  Returns (Ef, Eb, rate, Rp,
    gross, sR): forward/backward rates (R x J), net rates, production rates
    Rp = S*rate (Ns x J), gross turnover |S|*(Ef + Eb), and the mediated
    factors (nmed x J or None).
    """
    c = np.asarray(c, dtype=float)
    lnc = np.asarray(lnc, dtype=float)
    if c.ndim == 1:
        c = c[:, None]
        lnc = lnc[:, None]
    delcar = np.atleast_2d(np.asarray(delcar, dtype=float))
    if delcar.shape[1] != c.shape[1]:
        delcar = delcar.reshape(-1, c.shape[1])
    lf = rx.lkf[:, None] + rx.Mf @ lnc - rx.Cb @ delcar
    lb = rx.lkb[:, None] + rx.Mb @ lnc - rx.Cf @ delcar
    sR = None
    if rx.nmed > 0:
        sR = np.maximum(rx.medB0[:, None] + rx.medB @ c, 1e-300)
        lsR = np.log(sR)
        lf[rx.medR, :] = lf[rx.medR, :] + lsR
        lb[rx.medR, :] = lb[rx.medR, :] + lsR
    Ef = np.exp(np.minimum(lf, 690))
    Eb = np.exp(np.minimum(lb, 690))
    rate = Ef - Eb
    Rp = rx.S @ rate
    gross = rx.Sabs @ (Ef + Eb)
    return Ef, Eb, rate, Rp, gross, sR


def kinetic_reaction_jacobian(rx, Ef, Eb, rate, sR, ddelcar):
    """Jacobian values of Rp w.r.t. ln c in the triplet layout rx.tri (vRR),
    and of the mediated reactions w.r.t. c in rx.mt (vMt or None)."""
    J = Ef.shape[1]
    tri = rx.tri
    Eall = np.vstack([Ef, Eb])
    MM = np.vstack([np.ones((1, J)), np.atleast_2d(ddelcar).reshape(-1, J)])
    vRR = tri.coef[:, None] * Eall[tri.rowE, :] * MM[tri.mult, :]
    vMt = None
    if rx.nmed > 0:
        mt = rx.mt
        vMt = mt.coef[:, None] * rate[mt.r, :] / sR[mt.rm, :]
    return vRR, vMt


def kinetic_qe_concentrations(model, conditions, T, EFloc, Cfam):
    """Electronic quasi-equilibrium: each family Boltzmann-distributed at EFloc
    with fixed total Cfam (nfam x J or nfam), carriers following EFloc.
    Returns (c, dc/dEFloc), both Ns x J."""
    kT = conditions.kB * T
    b = model.bands
    EFloc = np.atleast_1d(np.asarray(EFloc, dtype=float))
    J = EFloc.size
    Cfam = np.asarray(Cfam, dtype=float)
    if Cfam.ndim == 1:
        Cfam = np.repeat(Cfam[:, None], J, axis=1)
    c = np.zeros((model.Ns, J))
    dc = np.zeros((model.Ns, J))
    for f, members in enumerate(model.fam_members):
        lw = model.lnN[members][:, None] - (model.g[members][:, None] + model.q[members][:, None] * EFloc[None, :]) / kT
        w = np.exp(lw - lw.max(axis=0))
        w = w / w.sum(axis=0)
        c[members, :] = Cfam[f, :] * w
        q_mean = (model.q[members][:, None] * w).sum(axis=0)
        dc[members, :] = -c[members, :] * (model.q[members][:, None] - q_mean) / kT
    cc, _, dcc = carrier_concentrations(EFloc, kT, b.Ec, b.Ev, b.Nc, b.Nv, conditions, derivative=True)
    c[model.icar, :] = cc
    dc[model.icar, :] = dcc
    return c, dc
