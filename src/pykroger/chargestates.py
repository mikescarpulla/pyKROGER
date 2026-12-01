"""Charge transition levels of one defect (MATLAB: workflow_helpers/chargestate_analysis.m)."""

import numpy as np

from .struct import Struct


def chargestate_analysis(q, E0, T=300, num_kBT=3, plot=True):
    """Charge transition levels (intersections) of the lines E0 + q*EF of one defect.

    Returns a Struct with CTL (all intersections: rows [q1, q2, EF, E],
    sorted by EF), minCTL (those on the lower envelope), CTLVec, EVec,
    qPair, CTLMinVec, EMinVec, qMinPair, qMinVec and E0MinVec (the
    chargestates on the envelope).  With plot=True, three matplotlib figures
    as in MATLAB (all lines, envelope chargestates, the envelope).  T and
    num_kBT are accepted for compatibility and not used (as in MATLAB).
    """
    q = np.asarray(q, dtype=float).ravel()
    E0 = np.asarray(E0, dtype=float).ravel()
    if q.size != E0.size:
        raise ValueError('Charge state vector and baseline energy vector must have the same length.')
    tolerance = 1e-6
    CTL, E, pairs = [], [], []
    for i in range(q.size - 1):
        for j in range(i + 1, q.size):
            EF = -(E0[j] - E0[i]) / (q[j] - q[i])
            CTL.append(EF)
            E.append(E0[i] + q[i] * EF)
            pairs.append([q[i], q[j]])
    CTL = np.array(CTL)
    E = np.array(E)
    pairs = np.array(pairs).reshape(-1, 2)
    keep = np.ones(CTL.size, dtype=bool)
    for p in range(CTL.size - 1, -1, -1):
        if np.any(E0 + q * CTL[p] < E[p] - tolerance):
            keep[p] = False
    out = Struct()
    out.CTLVec = CTL
    out.EVec = E
    out.qPair = pairs
    out.CTLMinVec = CTL[keep]
    out.EMinVec = E[keep]
    out.qMinPair = pairs[keep]
    order = np.argsort(CTL, kind='stable')
    out.CTL = np.column_stack([pairs, CTL, E])[order]
    order = np.argsort(out.CTLMinVec, kind='stable')
    out.minCTL = np.column_stack([out.qMinPair, out.CTLMinVec, out.EMinVec])[order]
    out.qMinVec = np.unique(out.qMinPair.ravel())
    out.E0MinVec = np.array([E0[np.flatnonzero(q == qm)[-1]] for qm in out.qMinVec])
    if plot:
        import matplotlib.pyplot as plt
        EF = np.linspace(-1, 2, 1000)
        for title, qs, Es, ctl, e, pr in (('all charge states', q, E0, CTL, E, pairs),
                                          ('minimum charge states', out.qMinVec, out.E0MinVec, out.CTLMinVec, out.EMinVec, out.qMinPair)):
            fig, ax = plt.subplots()
            for qk, Ek in zip(qs, Es):
                ax.plot(EF, Ek + qk * EF, label=f'q = {qk:g}, E0 = {Ek:.2f} eV')
            for x, y, (q1, q2) in zip(ctl, e, pr):
                ax.plot(x, y, 'ro')
                ax.annotate(f'([{q1:.1f},{q2:.1f}], CTL = {x:.2f})', (x, y), fontsize=8)
            ax.set_xlabel('Fermi energy (eV)')
            ax.set_ylabel('Formation energy (eV)')
            ax.set_title(f'Formation energy vs Fermi energy, {title}')
            ax.grid(True)
            ax.legend()
        fig, ax = plt.subplots()
        ax.plot(EF, np.min(E0[:, None] + q[:, None] * EF[None, :], axis=0), 'b', label='lowest energy line')
        for x, y in zip(out.CTLMinVec, out.EMinVec):
            ax.plot(x, y, 'ro')
        ax.set_xlabel('Fermi energy (eV)')
        ax.set_ylabel('Formation energy (eV)')
        ax.set_title('Piecewise formation energy, minimum charge states')
        ax.grid(True)
    return out
