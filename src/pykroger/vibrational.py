"""Formation vibrational entropy of defects.

MATLAB: core/vibrational_entropy_TdS.m and core/defect_vibrational_TdS.m.
Formation free energies are ``dG = dH + q*EF - dm*mu - T*dS_vib``; these
functions give the last term.
"""

import numpy as np


def vibrational_entropy_TdS(kBT, T, conditions, atoms_added):
    """T*dS_vib (eV) of defects adding ``atoms_added`` atoms (per-atom estimate).

    conditions.vib_ent_flag:
      'Quantum': TdS = f_S*3*kBT*s(T)*atoms_added, s = (1+n)ln(1+n) - n ln n,
                 n = 1/(exp(T0/T) - 1), T0 = conditions.vibent_T0,
                 f_S = conditions.vibent_f_S (default 1)
      '3kB':     TdS = 3*kBT*atoms_added
      'Off':     TdS = 0
    """
    atoms_added = np.asarray(atoms_added, dtype=float)
    flag = conditions.vib_ent_flag
    if flag == 'Quantum':
        f_S = conditions.get('vibent_f_S', 1)
        n_phonon = 1.0 / (np.exp(conditions.vibent_T0 / T) - 1.0)
        s_per_mode = (1 + n_phonon) * np.log(1 + n_phonon)
        if n_phonon > 0:
            s_per_mode = s_per_mode - n_phonon * np.log(n_phonon)
        return f_S * 3 * kBT * s_per_mode * atoms_added
    if flag == '3kB':
        return 3 * kBT * atoms_added
    if flag == 'Off':
        return np.zeros(atoms_added.shape)
    raise ValueError('Vibrational entropy flag must be 3kB, Quantum, or Off')


def defect_vibrational_TdS(defects, conditions, kBT, T):
    """T times the formation vibrational entropy (eV) of every chargestate.

    Returns an array of length num_cs.  Chargestates with a table in
    ``defects.cs_formation_vibrational_entropy`` (a list of length num_cs;
    each entry None/empty or an n x 2 array [T (K), dS_vib (kB)], T
    ascending) use ``kBT*dS_vib(T)``, interpolated linearly in T and held at
    the end values outside the table.  All others use the per-atom estimate
    of :func:`vibrational_entropy_TdS`.  ``vib_ent_flag = 'Off'`` turns both
    off; ``vibent_f_S`` scales only the per-atom estimate.
    """
    atoms_added = np.asarray(defects.cs_dm, dtype=float).sum(axis=1)
    TdS = np.asarray(vibrational_entropy_TdS(kBT, T, conditions, atoms_added), dtype=float).ravel()
    if conditions.vib_ent_flag == 'Off' or 'cs_formation_vibrational_entropy' not in defects:
        return TdS
    TdS = TdS.copy()
    for k, table in enumerate(defects.cs_formation_vibrational_entropy):
        if table is None:
            continue
        table = np.asarray(table, dtype=float)
        if table.size == 0:
            continue
        table = np.atleast_2d(table)
        if table.shape[1] != 2:
            raise ValueError(f'defect_vibrational_TdS: the vibrational entropy table of chargestate {k} must have two columns [T (K), dS_vib (kB)]')
        T_table = table[:, 0]
        S_table = table[:, 1]
        if T_table.size == 1:
            S = S_table[0]
        else:
            T_held = min(max(T, T_table[0]), T_table[-1])
            S = np.interp(T_held, T_table, S_table)
        TdS[k] = kBT * S
    return TdS
