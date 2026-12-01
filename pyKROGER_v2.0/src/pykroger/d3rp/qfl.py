"""Steady state of defect chargestates and localized carriers for given
quasi-Fermi levels (illumination, injection).

MATLAB: D3RP/D3RP_qfl_steady_state.m.
"""

import warnings

import numpy as np

from ..carriers import carrier_concentrations, carrier_degeneracy
from ..kinetics.network import kinetic_network, kinetic_qe_concentrations
from ..struct import Struct
from .initial import initial_bulk


def qfl_steady_state(conditions, defects, rxns):
    """Steady state of the chargestates and localized carriers at fixed quasi-Fermi levels.

    Problem (0D, temperature conditions.qfl_T):
      - band carriers are fixed: every electron-like band carrier follows
        EFn, every hole-like band carrier EFp
      - defect family totals are fixed (conditions.qfl_totals_mode:
        'fullquench' (default), 'equilibrium' or 'user', see initial_bulk)
      - chargestates and localized carriers follow from the steady state of
        the electronic reactions of rxns (capture/emission between
        chargestates of one defect, self-trapping/detrapping, polaron
        recombination); reactions that change the defect identity are frozen;
        reactions among band carriers only give the radiative rate
    With EFn = EFp the result is the dark full-quench distribution at that EF.
    Charge neutrality is not imposed.

    conditions: qfl_T; qfl_EF_ref 'band_edges' (default: qfl_EFn_below_Ec,
    qfl_EFp_above_Ev, one entry per case) or 'absolute' (qfl_EFn, qfl_EFp);
    qfl_totals_mode; qfl_tol (default 1e-11); qfl_debug.

    Returns a Struct (results only): EFn, EFp (P), C (P x Ns), Cfam_target,
    U_SRH, U_SRH_roundoff, U_rad (P), rate (P x nE) with rate_rxns_index
    (0-based rows of rxns), Q (P), iterations, residual (P),
    n_frozen_reactions.  Species and family order: kinetic_species(defects,
    conditions, conditions.qfl_T).
    """
    T = conditions.qfl_T
    kT = conditions.kB * T
    model = kinetic_network(defects, conditions, T, rxns)
    bands = model.bands
    Ns = model.Ns
    icar = model.icar
    is_carrier = model.carrier >= 0
    is_localized = np.zeros(Ns, dtype=bool)
    is_localized[icar[~model.car_is_band]] = True
    is_band_species = np.zeros(Ns, dtype=bool)
    is_band_species[icar[model.car_is_band]] = True

    # quasi-Fermi levels
    if conditions.get('qfl_EF_ref', 'band_edges') == 'absolute':
        EFn = np.atleast_1d(np.asarray(conditions.qfl_EFn, dtype=float)).ravel()
        EFp = np.atleast_1d(np.asarray(conditions.qfl_EFp, dtype=float)).ravel()
    else:
        EFn = bands.Ec - np.atleast_1d(np.asarray(conditions.qfl_EFn_below_Ec, dtype=float)).ravel()
        EFp = bands.Ev + np.atleast_1d(np.asarray(conditions.qfl_EFp_above_Ev, dtype=float)).ravel()
    P = EFn.size
    if EFp.size != P:
        raise ValueError('qfl_steady_state: EFn and EFp need the same number of entries')

    # defect family totals
    totals_mode = conditions.get('qfl_totals_mode', 'fullquench')
    cb0 = initial_bulk(model, conditions, defects, rxns, T, totals_mode)[0]
    nfam = len(model.fam_names)
    Cfam = np.array([np.sum(cb0[members]) for members in model.fam_members])

    # classify reactions
    R = model.R
    rx = model.rx
    is_electronic = np.zeros(R, dtype=bool)
    is_band_only = np.zeros(R, dtype=bool)
    for r in range(R):
        reactants = rx.reac[r]
        products = rx.prod[r]
        everything = np.concatenate([reactants, products])
        if np.all(is_band_species[everything]):
            is_band_only[r] = True
            continue
        defect_reactants = reactants[~is_carrier[reactants]]
        defect_products = products[~is_carrier[products]]
        if defect_reactants.size == 0 and defect_products.size == 0:
            is_electronic[r] = True
            continue
        if defect_reactants.size == 1 and defect_products.size == 1:
            is_electronic[r] = model.fam[defect_reactants[0]] == model.fam[defect_products[0]]
    iE = np.flatnonzero(is_electronic)
    iB = np.flatnonzero(is_band_only)
    n_frozen = R - iE.size - iB.size

    # unknowns: chargestates of defects with nonzero total, and localized carriers
    unknown = np.zeros(Ns, dtype=bool)
    for f, members in enumerate(model.fam_members):
        if Cfam[f] > 0:
            unknown[members] = True
    unknown[is_localized] = True
    iU = np.flatnonzero(unknown)
    fam_U = model.fam[iU]
    S = rx.S.toarray()
    SE = S[np.ix_(iU, iE)]
    SE_plus = np.maximum(SE, 0)
    SE_minus = np.maximum(-SE, 0)
    Mf = rx.Mf.toarray()
    Mb = rx.Mb.toarray()
    Mf_E = Mf[np.ix_(iE, iU)]
    Mb_E = Mb[np.ix_(iE, iU)]
    Mf_all = Mf[iE]
    Mb_all = Mb[iE]
    Cb_E = rx.Cb[iE]
    Cf_E = rx.Cf[iE]
    lkf = rx.lkf[iE]
    lkb = rx.lkb[iE]
    localized_U = np.flatnonzero(is_localized[iU])
    localized_K = model.carrier[iU[localized_U]]
    band_electrons = icar[model.car_is_band & model.car_is_electron]
    band_holes = icar[model.car_is_band & ~model.car_is_electron]
    tol = conditions.get('qfl_tol', 1e-11)
    debug = bool(conditions.get('qfl_debug', False))

    qfl = Struct()
    qfl.EFn = EFn
    qfl.EFp = EFp
    qfl.Cfam_target = Cfam
    qfl.C = np.zeros((P, Ns))
    qfl.U_SRH = np.zeros(P)
    qfl.U_SRH_roundoff = np.zeros(P)
    qfl.U_rad = np.zeros(P)
    qfl.rate = np.zeros((P, iE.size))
    qfl.rate_rxns_index = rx.src[iE]
    qfl.Q = np.zeros(P)
    qfl.iterations = np.zeros(P, dtype=int)
    qfl.residual = np.zeros(P)
    qfl.n_frozen_reactions = n_frozen

    def rates_at(lnc, delta, rows):
        forward = np.exp(np.minimum(rx.lkf[rows] + Mf[rows] @ lnc - rx.Cb[rows] @ delta, 690))
        backward = np.exp(np.minimum(rx.lkb[rows] + Mb[rows] @ lnc - rx.Cf[rows] @ delta, 690))
        return forward, backward

    for ip in range(P):
        # fixed band carriers and initial guess
        cn, cl = carrier_concentrations(EFn[ip], kT, bands.Ec, bands.Ev, bands.Nc, bands.Nv, conditions)
        cp = carrier_concentrations(EFp[ip], kT, bands.Ec, bands.Ev, bands.Nc, bands.Nv, conditions)[0]
        carriers = cp[:, 0].copy()
        carriers[cl.is_electron] = cn[cl.is_electron, 0]
        c = np.zeros(Ns)
        c[icar] = carriers
        EF_mid = 0.5 * (EFn[ip] + EFp[ip])
        cq = kinetic_qe_concentrations(model, conditions, T, EF_mid, Cfam)[0][:, 0]
        defect_unknown = unknown & ~is_carrier
        c[defect_unknown] = cq[defect_unknown]
        w = np.log(np.maximum(c[iU], 1e-250))
        converged = False
        residual = np.inf
        it = 0
        for it in range(1, 201):
            c[iU] = np.exp(w)
            lnc = np.log(np.maximum(c, 1e-300))
            x = lnc[icar] - model.lnN[icar]
            delta, ddelta = carrier_degeneracy(x[:, None], model.car_is_band, model.car_degen, conditions)
            delta = delta[:, 0]
            ddelta = ddelta[:, 0]
            Ef = np.exp(np.minimum(lkf + Mf_all @ lnc - Cb_E @ delta, 690))
            Eb = np.exp(np.minimum(lkb + Mb_all @ lnc - Cf_E @ delta, 690))
            # log balance of each unknown species: F = ln(inflow) - ln(outflow)
            inflow = SE_plus @ Ef + SE_minus @ Eb + 1e-300
            outflow = SE_minus @ Ef + SE_plus @ Eb + 1e-300
            F = np.log(inflow) - np.log(outflow)
            dlf = Mf_E.copy()
            dlb = Mb_E.copy()
            for jU, kc in zip(localized_U, localized_K):
                dlf[:, jU] -= Cb_E[:, kc] * ddelta[kc]
                dlb[:, jU] -= Cf_E[:, kc] * ddelta[kc]
            dEf = Ef[:, None] * dlf
            dEb = Eb[:, None] * dlb
            Jm = (SE_plus @ dEf + SE_minus @ dEb) / inflow[:, None] - (SE_minus @ dEf + SE_plus @ dEb) / outflow[:, None]
            # family normalization replaces the balance of its largest member
            for f in range(nfam):
                if not Cfam[f] > 0:
                    continue
                members_U = np.flatnonzero(fam_U == f)
                row = members_U[np.argmax(w[members_U])]
                cm = c[iU[members_U]]
                F[row] = np.log(np.sum(cm)) - np.log(Cfam[f])
                Jm[row, :] = 0
                Jm[row, members_U] = cm / np.sum(cm)
            residual = np.max(np.abs(F))
            # column equilibration: concentrations span hundreds of decades
            column_scale = 1 / np.maximum(np.max(np.abs(Jm), axis=0), 1e-300)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                try:
                    dw = -np.linalg.solve(Jm * column_scale[None, :], F)
                except np.linalg.LinAlgError:
                    dw = -np.linalg.lstsq(Jm * column_scale[None, :], F, rcond=None)[0]
            dw = dw * column_scale
            if not np.all(np.isfinite(dw)):
                break
            dw = np.clip(dw, -30, 30)
            if debug:
                k = int(np.argmax(np.abs(dw)))
                print(f'   it {it:3d} res {residual:.2e} max|dw| {np.max(np.abs(dw)):.2e} ({model.names[iU[k]]})')
            w = w + dw
            if residual < tol or np.max(np.abs(dw)) < 1e-12:
                converged = True
                break
        if not converged:
            warnings.warn(f'qfl_steady_state: case {ip} (EFn = {EFn[ip]:.4f}, EFp = {EFp[ip]:.4f} eV) did not converge '
                          f'(scaled residual {residual:.2e})')
        c[iU] = np.exp(w)
        lnc = np.log(np.maximum(c, 1e-300))
        x = lnc[icar] - model.lnN[icar]
        delta = carrier_degeneracy(x[:, None], model.car_is_band, model.car_degen, conditions)[0][:, 0]
        forward, backward = rates_at(lnc, delta, iE)
        rate_E = forward - backward
        gross_E = forward + backward
        forward, backward = rates_at(lnc, delta, iB)
        rate_B = forward - backward
        qfl.C[ip] = c
        qfl.rate[ip] = rate_E
        # net recombination through defects and polarons, counted with the
        # band carrier whose gross capture/emission flux is smaller
        S_e = S[np.ix_(band_electrons, iE)]
        S_h = S[np.ix_(band_holes, iE)]
        U_e = -np.sum(S_e @ rate_E)
        U_h = -np.sum(S_h @ rate_E)
        error_e = np.finfo(float).eps * np.sum(np.abs(S_e) @ gross_E)
        error_h = np.finfo(float).eps * np.sum(np.abs(S_h) @ gross_E)
        if error_h < error_e:
            qfl.U_SRH[ip] = U_h
            qfl.U_SRH_roundoff[ip] = error_h
        else:
            qfl.U_SRH[ip] = U_e
            qfl.U_SRH_roundoff[ip] = error_e
        qfl.U_rad[ip] = -np.sum(S[np.ix_(band_electrons, iB)] @ rate_B)
        qfl.Q[ip] = model.q @ c
        qfl.iterations[ip] = it
        qfl.residual[ip] = residual
    return qfl
