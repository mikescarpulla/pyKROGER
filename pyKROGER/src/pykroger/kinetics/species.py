"""Species list of the kinetic models (MATLAB: core/kinetic_species.m).

Species codes (``sp.code``): a defect chargestate has its 0-based index in
the defect database (>= 0); electronic carrier k (0-based, in the order of
conditions.carrier_names) has code -(k+1).  ``sp.carrier`` is the carrier
index (0..K-1) or -1 for defect chargestates; ``sp.fam`` the 0-based defect
family or -1 for carriers; ``sp.cs_map`` and ``sp.def_map`` map database
chargestates and defects to species and families (-1 = not simulated).
"""

import numpy as np

from ..carriers import carrier_list
from ..struct import Struct
from ..vibrational import defect_vibrational_TdS
from .diffusion import diffusion_coefficients, kinetic_band_params


def _per_carrier(conditions, field, K, default):
    if field not in conditions:
        return np.full(K, float(default))
    values = np.atleast_1d(np.asarray(conditions[field], dtype=float)).ravel()
    if values.size != K:
        raise ValueError(f'kinetic_species: {field} must have one entry per carrier')
    values = values.copy()
    values[np.isnan(values)] = default
    return values


def kinetic_species(defects, conditions, T, use_all=False):
    """Species (carriers, then the chargestates of the simulated defects) at T (K).

    eta_i = g_i(T) + kBT*[ln(c_i/N_i) + delta_i] + q_i*psi.  Carriers:
    g = -q*E_k; chargestates: g = cs_Eform - T*dS_vib(T), N = cs_tot_prefactor,
    D from cs_Do, cs_Emigration (and the diffusion tensor, see
    :func:`diffusion_coefficients`).  use_all = True ignores
    conditions.kinetic_defect_list.
    """
    kT = conditions.kB * T
    bands = kinetic_band_params(T, conditions)
    num_elements = int(defects.num_elements)
    defect_names = list(defects.defect_names)
    selection = conditions.get('kinetic_defect_list')
    if selection is not None and len(selection) > 0 and not use_all:
        selected = []
        for name in selection:
            if name not in defect_names:
                raise ValueError(f'kinetic_species: defect {name} is not in the database')
            selected.append(defect_names.index(name))
    else:
        selected = list(range(int(defects.num_defects)))
    TdS = defect_vibrational_TdS(defects, conditions, kT, T)
    cl = carrier_list(bands.Ec, bands.Ev, bands.Nc, bands.Nv, conditions)
    K = cl.K
    names = list(cl.names)
    code = [-(k + 1) for k in range(K)]
    q = list(cl.q)
    g = list(-cl.q * cl.E)
    lnN = list(np.log(cl.N))
    dm = [np.zeros(num_elements) for _ in range(K)]
    fam = [-1] * K
    carrier = list(range(K))
    vth = np.full(K, np.nan)
    D = np.zeros(K)
    mth = _per_carrier(conditions, 'carrier_mstar_th', K, np.nan)
    mu300 = _per_carrier(conditions, 'carrier_mu300', K, np.nan)
    mu_Texp = _per_carrier(conditions, 'carrier_mu_Texp', K, 0)
    hop_D0 = _per_carrier(conditions, 'carrier_hop_D0', K, 0)
    hop_Em = _per_carrier(conditions, 'carrier_hop_Em', K, 0)
    kB_J = conditions.kB * conditions.q
    for k in range(K):
        if cl.is_band[k]:
            if not (mth[k] > 0) or not (mu300[k] > 0):
                raise ValueError(f'kinetic_species: band carrier {names[k]} needs carrier_mstar_th and carrier_mu300')
            vth[k] = 100 * np.sqrt(3 * kB_J * T / (mth[k] * conditions.mo))
            D[k] = mu300[k] * (T / 300) ** mu_Texp[k] * kT
        else:
            # localized carrier: a drift mobility (Einstein relation, as for the
            # band carriers) or a hopping diffusivity, not both
            has_mobility = mu300[k] > 0
            has_hopping = hop_D0[k] > 0
            if has_mobility and has_hopping:
                raise ValueError(f'kinetic_species: localized carrier {names[k]} has both carrier_mu300 and '
                                 f'carrier_hop_D0; give one of them')
            if has_mobility:
                D[k] = mu300[k] * (T / 300) ** mu_Texp[k] * kT
            else:
                D[k] = hop_D0[k] * np.exp(-hop_Em[k] / kT)
    D = list(D)
    D_axes = [np.full(3, d) for d in D]
    D_depth = list(D)
    ie = np.flatnonzero(cl.is_band & cl.is_electron)
    ih = np.flatnonzero(cl.is_band & ~cl.is_electron)
    if ie.size == 0 or ih.size == 0:
        raise ValueError('kinetic_species: the carrier list needs at least one band electron and one band hole')

    diffusion = diffusion_coefficients(defects, conditions, T)
    cs_map = -np.ones(int(defects.num_cs), dtype=int)
    def_map = -np.ones(int(defects.num_defects), dtype=int)
    fam_names = []
    fam_members = []
    fam_dbindex = []
    cs_q = np.asarray(defects.cs_q, dtype=float)
    cs_Eform = np.asarray(defects.cs_Eform, dtype=float)
    cs_prefactor = np.asarray(defects.cs_tot_prefactor, dtype=float)
    cs_dm = np.asarray(defects.cs_dm, dtype=float)
    for d in selected:
        fam_names.append(defect_names[d])
        fam_dbindex.append(d)
        f = len(fam_names) - 1
        def_map[d] = f
        members = []
        for k in range(int(defects.cs_indices_lo[d]), int(defects.cs_indices_hi[d]) + 1):
            names.append(defects.cs_names[k])
            code.append(k)
            q.append(cs_q[k])
            g.append(cs_Eform[k] - TdS[k])
            lnN.append(np.log(cs_prefactor[k]))
            D.append(diffusion.D_capture[k])
            D_axes.append(diffusion.D_axes[k].copy())
            D_depth.append(diffusion.D_depth[k])
            dm.append(cs_dm[k].copy())
            fam.append(f)
            carrier.append(-1)
            cs_map[k] = len(q) - 1
            members.append(len(q) - 1)
        fam_members.append(np.array(members, dtype=int))

    sp = Struct()
    sp.bands = bands
    sp.names = names
    sp.code = np.array(code, dtype=int)
    sp.q = np.array(q, dtype=float)
    sp.g = np.array(g, dtype=float)
    sp.lnN = np.array(lnN, dtype=float)
    sp.D = np.array(D, dtype=float)
    sp.D_axes = np.array(D_axes, dtype=float).reshape(-1, 3)
    sp.D_depth = np.array(D_depth, dtype=float)
    sp.dm = np.array(dm, dtype=float).reshape(-1, num_elements)
    sp.fam = np.array(fam, dtype=int)
    sp.carrier = np.array(carrier, dtype=int)
    sp.vth = np.concatenate([vth, np.full(len(q) - K, np.nan)])
    sp.ncar = K
    sp.icar = np.arange(K)
    sp.car_is_band = cl.is_band
    sp.car_is_electron = cl.is_electron
    sp.car_degen = cl.degen
    sp.car_E = cl.E
    sp.car_sgn = cl.sgn
    sp.fam_names = fam_names
    sp.fam_members = fam_members
    sp.fam_dbindex = np.array(fam_dbindex, dtype=int)
    sp.cs_map = cs_map
    sp.def_map = def_map
    sp.dsel = np.array(selected, dtype=int)
    sp.Ns = len(q)
    sp.ie = int(ie[0])
    sp.ih = int(ih[0])
    return sp
