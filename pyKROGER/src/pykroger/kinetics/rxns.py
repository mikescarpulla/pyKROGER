"""Reaction databases of the kinetic models (the rxns database).

MATLAB: core/rxns_new.m, rxns_add.m, rxns_finalize.m, rxns_load.m,
rxns_code.m, rxns_find.m, rxns_reserved.m, rxns_default_sigma.m,
rxns_energetics.m, rxns_print.m, rxns_generate.m.

Reactions are identified by species NAMES (authoritative).  The code
arrays (reactants, products) hold, for each name, the 0-based chargestate
index in the defect database, -(k+1) for electronic carrier k of
conditions.carrier_names, and EMPTY_CODE for an empty slot.
"""

import datetime
import re
import warnings

import numpy as np

from ..carriers import carrier_list
from ..io import load_rxns
from ..struct import Struct
from .species import kinetic_species

from ..io import EMPTY_CODE  # noqa: E402
RATE_TYPES = ('diffusion', 'arrhenius', 'SRH')
KB_MODES = ('DetailedBalance', 'Eb_attempt', 'delta_G')


def rxns_reserved(conditions):
    """Names of the electronic carriers (their code is -(position + 1))."""
    return list(carrier_list(0, 0, 1, 1, conditions).names)


def rxns_code(name, defects, carrier_names):
    """Code of a species name; EMPTY_CODE for an empty or unknown name."""
    if not name:
        return EMPTY_CODE
    if name in carrier_names:
        return -(carrier_names.index(name) + 1)
    cs_names = list(defects.cs_names)
    if name in cs_names:
        return cs_names.index(name)
    return EMPTY_CODE


def rxns_find(rxns, pattern, field='rxn_names'):
    """0-based indices of reactions whose name (or another text field) matches a regular expression."""
    if 'name' in rxns and 'rxn_names' not in rxns:
        field = {'rxn_names': 'name', 'rxn_category': 'category'}.get(field, field)
    return [i for i, text in enumerate(rxns[field]) if re.search(pattern, text)]


CAPTURE_SIGMA_FIELDS = ('capture_sigma_attractive_cm2', 'capture_sigma_neutral_cm2', 'capture_sigma_repulsive_cm2')


def _capture_sigma_values(gen):
    """The three cross sections of gen (attractive, neutral, repulsive), or None when gen gives none."""
    if gen is None:
        return None
    present = [field in gen for field in CAPTURE_SIGMA_FIELDS]
    if not any(present):
        return None
    if not all(present):
        given = ', '.join(f for f, p in zip(CAPTURE_SIGMA_FIELDS, present) if p)
        missing = ', '.join(f for f, p in zip(CAPTURE_SIGMA_FIELDS, present) if not p)
        raise ValueError(f'rxns_default_sigma: gen gives {given} but not {missing}; '
                         'give all three capture cross sections or none')
    values = []
    for field in CAPTURE_SIGMA_FIELDS:
        value = gen[field]
        good = isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool) \
            and np.isfinite(value) and value >= 0
        if not good:
            raise ValueError(f'rxns_default_sigma: gen.{field} must be one number >= 0 (cm2)')
        values.append(float(value))
    return values


def rxns_default_sigma(q, gen=None):
    """SRH capture cross sections (cm^2) by Coulomb character.

    sigma_n(q): electron capture by a center in charge state q (q -> q-1);
    sigma_p(q): hole capture (q -> q+1).  A center is attractive to an
    electron for q > 0, neutral for q = 0 and repulsive for q < 0 (the
    mirror image for a hole).

    Without gen, or when gen gives none of capture_sigma_attractive_cm2,
    capture_sigma_neutral_cm2 and capture_sigma_repulsive_cm2: the
    placeholders attractive 1e-14, neutral 1e-15, repulsive
    1e-17*100^-(|q|-1).  When gen (the parameters of rxns_generate) gives
    all three: those values, one each whatever |q|.  Returns
    (sigma_n, sigma_p) for scalar or array q.  MATLAB rxns_default_sigma.m.
    """
    q_array = np.atleast_1d(np.asarray(q, dtype=float))
    pos = q_array > 0
    neg = q_array < 0
    values = _capture_sigma_values(gen)
    if values is None:
        sigma_n = np.full(q_array.shape, 1e-15)
        sigma_p = np.full(q_array.shape, 1e-15)
        sigma_n[pos] = 1e-14
        sigma_n[neg] = 1e-17 * 100.0 ** (-(np.abs(q_array[neg]) - 1))
        sigma_p[neg] = 1e-14
        sigma_p[pos] = 1e-17 * 100.0 ** (-(np.abs(q_array[pos]) - 1))
    else:
        attractive, neutral, repulsive = values
        sigma_n = np.full(q_array.shape, neutral)
        sigma_p = np.full(q_array.shape, neutral)
        sigma_n[pos] = attractive
        sigma_n[neg] = repulsive
        sigma_p[neg] = attractive
        sigma_p[pos] = repulsive
    if np.ndim(q) == 0:
        return float(sigma_n[0]), float(sigma_p[0])
    return sigma_n, sigma_p


def rxns_new():
    """An empty reaction list (add reactions with rxns_add, convert with rxns_finalize)."""
    return Struct(reac=[], prod=[], rate_type=[], k0=[], sigma=[], capture_radius=[], coulomb_flag=[], E_activation=[],
                  kb_mode=[], kb_k0=[], delta_G=[], name=[], category=[], open=[], frozen=[], notes=[])


def rxns_add(rl, reac, prod, rate_type, par=None, name='', category='user'):
    """Adds one reaction to a reaction list.

    reac, prod: lists of species names (repeat a name for a stoichiometric
    coefficient > 1; [] for none).  rate_type: 'diffusion', 'arrhenius' or
    'SRH'.  par (dict): k0, sigma, capture_radius, coulomb_flag (1),
    E_activation (0), kb_mode ('DetailedBalance'), kb_k0, delta_G, open
    (True), frozen (False), note.
    """
    par = dict(par or {})
    if isinstance(reac, str):
        reac = [reac]
    if isinstance(prod, str):
        prod = [prod]
    if rate_type not in RATE_TYPES:
        raise ValueError(f'rxns_add: unknown rate_type {rate_type}')
    rl.reac.append(list(reac))
    rl.prod.append(list(prod))
    rl.rate_type.append(rate_type)
    rl.k0.append(par.get('k0', np.nan))
    rl.sigma.append(par.get('sigma', np.nan))
    rl.capture_radius.append(par.get('capture_radius', np.nan))
    rl.coulomb_flag.append(par.get('coulomb_flag', 1))
    rl.E_activation.append(par.get('E_activation', 0))
    rl.kb_mode.append(par.get('kb_mode', 'DetailedBalance'))
    rl.kb_k0.append(par.get('kb_k0', np.nan))
    rl.delta_G.append(par.get('delta_G', np.nan))
    rl.open.append(par.get('open', True))
    rl.frozen.append(par.get('frozen', False))
    rl.notes.append(par.get('note', ''))
    if not name:
        left = ' + '.join(reac) if reac else '0'
        right = ' + '.join(prod) if prod else '0'
        name = f'{left} -> {right}'
    rl.name.append(name)
    rl.category.append(category)
    return rl


def _unique_counts(items):
    unique, counts = [], []
    for item in items:
        if item in unique:
            counts[unique.index(item)] += 1
        else:
            unique.append(item)
            counts.append(1)
    return unique, counts


def rxns_finalize(rl, defects, conditions, defects_file=''):
    """Converts a reaction list into the rxns database (Struct); checks charge and atom balance."""
    N = len(rl.reac)
    carrier_names = rxns_reserved(conditions)
    kr = max([1] + [len(_unique_counts(r)[0]) for r in rl.reac])
    kp = max([1] + [len(_unique_counts(p)[0]) for p in rl.prod])
    rxns = Struct()
    rxns.format_version = 'D3RP rxns v1'
    rxns.num_rxns = N
    rxns.rxn_names = list(rl.name)
    rxns.rxn_category = list(rl.category)
    rxns.notes = list(rl.notes)
    rxns.reactant_names = [[''] * kr for _ in range(N)]
    rxns.reactants = np.full((N, kr), EMPTY_CODE, dtype=np.int64)
    rxns.r_stoich = np.zeros((N, kr))
    rxns.product_names = [[''] * kp for _ in range(N)]
    rxns.products = np.full((N, kp), EMPTY_CODE, dtype=np.int64)
    rxns.p_stoich = np.zeros((N, kp))
    for r in range(N):
        for side, names_field, codes, stoich in ((rl.reac[r], rxns.reactant_names, rxns.reactants, rxns.r_stoich),
                                                 (rl.prod[r], rxns.product_names, rxns.products, rxns.p_stoich)):
            unique, counts = _unique_counts(side)
            for k, (name, n) in enumerate(zip(unique, counts)):
                names_field[r][k] = name
                codes[r, k] = rxns_code(name, defects, carrier_names)
                stoich[r, k] = n
                if codes[r, k] == EMPTY_CODE:
                    raise ValueError(f'rxns_finalize: reaction {r} ({rxns.rxn_names[r]}) uses a species that is not in the defect database')
    rxns.rate_type = list(rl.rate_type)
    rxns.k0 = np.asarray(rl.k0, dtype=float)
    rxns.sigma = np.asarray(rl.sigma, dtype=float)
    rxns.capture_radius = np.asarray(rl.capture_radius, dtype=float)
    rxns.coulomb_flag = np.asarray(rl.coulomb_flag, dtype=float)
    rxns.E_activation = np.asarray(rl.E_activation, dtype=float)
    rxns.kb_mode = list(rl.kb_mode)
    rxns.kb_k0 = np.asarray(rl.kb_k0, dtype=float)
    rxns.delta_G = np.asarray(rl.delta_G, dtype=float)
    rxns.open_rxns = np.asarray(rl.open, dtype=bool)
    rxns.frozen_rxns = np.asarray(rl.frozen, dtype=bool)
    energetics = rxns_energetics(rxns, defects, conditions, conditions.T_anneal)
    bad = np.flatnonzero(np.abs(energetics.dq) > 1e-12)
    if bad.size:
        raise ValueError(f'rxns_finalize: reaction {bad[0]} ({rxns.rxn_names[bad[0]]}) does not conserve charge')
    bad = np.flatnonzero(np.any(np.abs(energetics.ddm) > 1e-12, axis=1))
    if bad.size:
        raise ValueError(f'rxns_finalize: reaction {bad[0]} ({rxns.rxn_names[bad[0]]}) does not conserve atoms')
    rxns.defects_file = defects_file
    rxns.creation_date = datetime.datetime.now().strftime('%Y-%m-%d %H:%M')
    return rxns


def _rows(value, N):
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return [list(row) for row in np.atleast_2d(value)]
    rows = [list(row) if isinstance(row, (list, tuple, np.ndarray)) else [row] for row in value]
    if len(rows) != N and N == 1:
        rows = [[v for row in rows for v in row]]
    return rows


def rxns_load(source, defects, conditions):
    """Loads a reaction database (file or Struct) and normalizes it.

    Names are authoritative; codes are re-resolved against this defect
    database (a file with codes but no names gets its names from the codes
    of the database it was made with).  Missing fields get defaults.
    """
    from_name = source if isinstance(source, str) else '(struct)'
    r0 = load_rxns(source) if isinstance(source, str) else source
    if 'reactant_names' in r0:
        N = len(r0.reactant_names)
    elif 'reactants' in r0:
        N = np.atleast_2d(r0.reactants).shape[0]
    else:
        raise ValueError('rxns_load: rxns needs reactant_names or reactants')
    if 'num_rxns' in r0 and int(r0.num_rxns) != N:
        warnings.warn(f'rxns_load: num_rxns = {int(r0.num_rxns)} but {N} reactions are listed; using {N}')
    carrier_names = rxns_reserved(conditions)
    cs_names = list(defects.cs_names)

    def name_from_code(code):
        code = int(code)
        if code < 0 and code != EMPTY_CODE and -code <= len(carrier_names):
            return carrier_names[-code - 1]
        if 0 <= code < len(cs_names):
            return cs_names[code]
        return ''

    def species(name_field, code_field, stoich_field):
        mismatches = 0
        if name_field in r0:
            names = [[(n or '') for n in row] for row in _rows(r0[name_field], N)]
        else:
            codes = np.atleast_2d(np.asarray(r0[code_field]))
            names = [[name_from_code(c) for c in row] for row in codes]
        width = max([1] + [len(row) for row in names])
        names = [row + [''] * (width - len(row)) for row in names]
        if name_field in r0 and code_field in r0:
            codes = np.atleast_2d(np.asarray(r0[code_field]))
            if codes.shape == (N, width):
                for r in range(N):
                    for k in range(width):
                        if names[r][k] and name_from_code(codes[r, k]) != names[r][k]:
                            mismatches += 1
        codes = np.array([[rxns_code(n, defects, carrier_names) for n in row] for row in names], dtype=np.int64).reshape(N, width)
        if stoich_field in r0:
            stoich = np.atleast_2d(np.asarray(r0[stoich_field], dtype=float)).copy()
            if stoich.shape != (N, width):
                raise ValueError(f'rxns_load: {stoich_field} must have the size of {name_field}')
        else:
            stoich = np.array([[1.0 if n else 0.0 for n in row] for row in names]).reshape(N, width)
        for r in range(N):
            for k in range(width):
                if not names[r][k]:
                    stoich[r, k] = 0
        return names, codes, stoich, mismatches

    rn, ri, rs, mis1 = species('reactant_names', 'reactants', 'r_stoich')
    pn, pc, ps, mis2 = species('product_names', 'products', 'p_stoich')
    if mis1 + mis2 > 0:
        warnings.warn(f'rxns_load: {mis1 + mis2} species names do not match the database index stored with them - the names are used')
    rxns = Struct()
    rxns.format_version = 'D3RP rxns v1'
    rxns.num_rxns = N
    rxns.reactant_names = rn
    rxns.reactants = ri
    rxns.r_stoich = rs
    rxns.product_names = pn
    rxns.products = pc
    rxns.p_stoich = ps
    unknown = sorted({n for names, codes in ((rn, ri), (pn, pc)) for r in range(N) for k, n in enumerate(names[r])
                      if n and codes[r, k] == EMPTY_CODE})
    if unknown:
        warnings.warn(f'rxns_load: species not in the defect database (their reactions will be dropped): {", ".join(unknown)}')

    def text_column(field, default):
        if field not in r0:
            return list(default)
        value = r0[field]
        values = [value] if isinstance(value, str) else [str(v) for v in value]
        if len(values) == 1 and N > 1:
            values = values * N
        if len(values) != N:
            raise ValueError(f'rxns_load: field {field} must have one entry per reaction')
        return values

    def number_column(field, default):
        if field not in r0:
            return np.full(N, float(default))
        values = np.atleast_1d(np.asarray(r0[field], dtype=float)).ravel()
        if values.size == 1:
            values = np.full(N, values[0])
        if values.size != N:
            raise ValueError(f'rxns_load: field {field} must have one entry per reaction')
        return values

    rxns.rxn_names = text_column('rxn_names', [f'rxn {r + 1}' for r in range(N)])
    rxns.rxn_category = text_column('rxn_category', ['user'] * N)
    rxns.notes = text_column('notes', [''] * N)
    rxns.rate_type = text_column('rate_type', ['diffusion'] * N)
    rxns.k0 = number_column('k0', np.nan)
    rxns.sigma = number_column('sigma', np.nan)
    rxns.capture_radius = number_column('capture_radius', np.nan)
    rxns.coulomb_flag = number_column('coulomb_flag', 1)
    rxns.E_activation = number_column('E_activation', 0)
    rxns.kb_mode = text_column('kb_mode', ['DetailedBalance'] * N)
    rxns.kb_k0 = number_column('kb_k0', np.nan)
    rxns.open_rxns = number_column('open_rxns', 1).astype(bool)
    rxns.frozen_rxns = number_column('frozen_rxns', 0).astype(bool)
    rxns.delta_G = number_column('delta_G', np.nan)
    if 'kb_mode' not in r0 and np.any(~np.isnan(rxns.delta_G)):
        warnings.warn("rxns_load: the file stores delta_G but no kb_mode; kb is computed by detailed balance from the defect "
                      "database and delta_G is ignored (set kb_mode = 'delta_G' to use it)")
    rxns.defects_file = r0.get('defects_file', '')
    rxns.creation_date = r0.get('creation_date', '')
    for r in range(N):
        if rxns.rate_type[r] not in RATE_TYPES:
            raise ValueError(f'rxns_load: reaction {r} ({rxns.rxn_names[r]}) has unknown rate_type {rxns.rate_type[r]}')
        if rxns.kb_mode[r] not in KB_MODES:
            raise ValueError(f'rxns_load: reaction {r} ({rxns.rxn_names[r]}) has unknown kb_mode {rxns.kb_mode[r]}')
    print(f'Loaded {N} reactions from {from_name} ({int(np.sum(rxns.open_rxns))} open, '
          f'{int(np.sum(rxns.open_rxns & rxns.frozen_rxns))} frozen)')
    return rxns


def rxns_energetics(rxns, defects, conditions, T):
    """Charge change dq, atom change ddm and standard reaction free energy delta_G at T
    of every reaction (all defects of the database); unknown species give NaN."""
    sp = kinetic_species(defects, conditions, T, True)
    index = {name: i for i, name in reversed(list(enumerate(sp.names)))}
    N = int(rxns.num_rxns)
    en = Struct(delta_G=np.zeros(N), dq=np.zeros(N), ddm=np.zeros((N, int(defects.num_elements))),
                unknown=np.zeros(N, dtype=bool))
    for r in range(N):
        for names, stoich, sign in ((rxns.reactant_names[r], np.atleast_2d(rxns.r_stoich)[r], -1),
                                    (rxns.product_names[r], np.atleast_2d(rxns.p_stoich)[r], 1)):
            for name, nu in zip(names, stoich):
                if not name:
                    continue
                if name not in index:
                    en.unknown[r] = True
                    continue
                i = index[name]
                en.delta_G[r] += sign * nu * sp.g[i]
                en.dq[r] += sign * nu * sp.q[i]
                en.ddm[r] += sign * nu * sp.dm[i]
    en.delta_G[en.unknown] = np.nan
    return en


def rxns_print(rxns, defects, conditions, T=None):
    """Prints the reaction database as a table with dG at T (default conditions.T_anneal)."""
    if T is None:
        T = conditions.T_anneal
    en = rxns_energetics(rxns, defects, conditions, T)
    print(f"\n{'idx':>5s} {'status':<6s} {'rate':<9s} {'kb':<15s} {'k0/sigma/rc':>10s} {'Ea(eV)':>7s} {'dG(eV)':>8s}  reaction")
    for r in range(int(rxns.num_rxns)):
        status = 'closed' if not rxns.open_rxns[r] else ('frozen' if rxns.frozen_rxns[r] else 'open')
        rate_type = rxns.rate_type[r]
        par = rxns.capture_radius[r] if rate_type == 'diffusion' else (rxns.sigma[r] if rate_type == 'SRH' else rxns.k0[r])
        print(f'{r:5d} {status:<6s} {rate_type:<9s} {rxns.kb_mode[r]:<15s} {par:10.3e} {rxns.E_activation[r]:7.3f} '
              f'{en.delta_G[r]:8.3f}  {rxns.rxn_names[r]}')
    categories = sorted(set(rxns.rxn_category))
    counts = '  '.join(f'{c} {rxns.rxn_category.count(c)}' for c in categories)
    print(f'\n{int(rxns.num_rxns)} reactions:  {counts}')


def _carriers_for(charge, names, ie, ih):
    if charge > 0:
        return [names[ih]] * int(round(charge))
    if charge < 0:
        return [names[ie]] * int(round(-charge))
    return []


def rxns_generate(defects, conditions, gen):
    """The standard reaction network for every defect of the database (a reaction list).

    SRH capture/emission between adjacent chargestates for every band
    carrier, band-to-band, Auger (optional), interband, self-trapping and polaron
    recombination, relaxation of defects with defect_relax_parent, complex
    formation from defect_constituents, Frenkel pairs and Frenkel
    annihilation inside complexes.  gen: nu0_attempt, r_capture_cm,
    coulomb_flag, complex_dissociation_flag, frenkel_flag, B_rad,
    interband_k0, relax_Ea, polaron_nu0, polaron_E_trap (K), polaron_sigma (K),
    optionally auger_Cn_cm6_s and auger_Cp_cm6_s (Auger coefficients, cm^6/s;
    default 0, no Auger reactions),
    and optionally (all three or none) capture_sigma_attractive_cm2,
    capture_sigma_neutral_cm2, capture_sigma_repulsive_cm2: the SRH capture
    cross section of a band carrier by a center that attracts it, is neutral
    or repels it, whatever the charge magnitude (rxns_default_sigma; the
    placeholders without them).
    """
    gen = Struct(gen)
    sp = kinetic_species(defects, conditions, conditions.T_anneal, True)
    names, q, D, dm = sp.names, sp.q, sp.D, sp.dm
    ie, ih, K = sp.ie, sp.ih, sp.ncar
    bandE = np.flatnonzero(sp.car_is_band & sp.car_is_electron)
    bandH = np.flatnonzero(sp.car_is_band & ~sp.car_is_electron)
    locE = np.flatnonzero(~sp.car_is_band & sp.car_is_electron)
    locH = np.flatnonzero(~sp.car_is_band & ~sp.car_is_electron)
    tag = list(names[:K])
    tag[ie] = 'e'
    tag[ih] = 'h'
    E_trap = np.atleast_1d(np.asarray(gen.polaron_E_trap, dtype=float))
    sigma_polaron = np.atleast_1d(np.asarray(gen.polaron_sigma, dtype=float))
    if E_trap.size != K or sigma_polaron.size != K:
        raise ValueError(f'rxns_generate: gen.polaron_E_trap and gen.polaron_sigma need one entry per carrier ({K})')
    rl = rxns_new()
    kb_complex = 'Eb_attempt' if gen.complex_dissociation_flag == 'Eb_attempt' else 'DetailedBalance'
    defect_names = list(defects.defect_names)
    is_complex = np.asarray(defects.get('defect_is_complex', np.zeros(len(defect_names), dtype=bool)), dtype=bool)
    constituents = defects.get('defect_constituents', [['', ''] for _ in defect_names])
    relax_parent = defects.get('defect_relax_parent', [''] * len(defect_names))

    for members in sp.fam_members:
        order = np.argsort(-q[members], kind='stable')
        members = members[order]
        for m in range(members.size - 1):
            ia, ib = members[m], members[m + 1]
            if q[ia] - q[ib] != 1:
                warnings.warn(f'rxns_generate: chargestates {names[ia]} and {names[ib]} are not adjacent (negative-U center?) - '
                              'no SRH link created; insert the intermediate with defects_db_insert_intermediates')
                continue
            sn, _ = rxns_default_sigma(q[ia], gen)
            _, sh = rxns_default_sigma(q[ib], gen)
            for ke in bandE:
                if sn > 0:
                    rxns_add(rl, [names[ia], names[ke]], [names[ib]], 'SRH', {'sigma': sn},
                             f'SRH {tag[ke]}: {names[ia]} + {tag[ke]} -> {names[ib]}', 'SRH_e')
            for kh in bandH:
                if sh > 0:
                    rxns_add(rl, [names[ib], names[kh]], [names[ia]], 'SRH', {'sigma': sh},
                             f'SRH {tag[kh]}: {names[ib]} + {tag[kh]} -> {names[ia]}', 'SRH_h')
    if gen.B_rad > 0:
        for ke in bandE:
            for kh in bandH:
                rxns_add(rl, [names[ke], names[kh]], [], 'arrhenius', {'k0': gen.B_rad},
                         f'band-to-band: {tag[ke]} + {tag[kh]} -> 0', 'band_to_band')
    # Auger recombination (optional): e + e + h -> e at C_n and e + h + h -> h at
    # C_p, so that with the detailed-balance back rates (impact ionization) the
    # net rate is (C_n n + C_p p)(n p - n_i^2)
    auger_n = float(gen.get('auger_Cn_cm6_s', 0.0) or 0.0)
    auger_p = float(gen.get('auger_Cp_cm6_s', 0.0) or 0.0)
    for ke in bandE:
        for kh in bandH:
            if auger_n > 0:
                rxns_add(rl, [names[ke], names[ke], names[kh]], [names[ke]], 'arrhenius', {'k0': auger_n},
                         f'Auger: {tag[ke]} + {tag[ke]} + {tag[kh]} -> {tag[ke]}', 'auger')
            if auger_p > 0:
                rxns_add(rl, [names[ke], names[kh], names[kh]], [names[kh]], 'arrhenius', {'k0': auger_p},
                         f'Auger: {tag[ke]} + {tag[kh]} + {tag[kh]} -> {tag[kh]}', 'auger')
    for group in (bandE, bandH):
        for m in range(1, group.size):
            rxns_add(rl, [names[group[0]]], [names[group[m]]], 'arrhenius', {'k0': gen.interband_k0},
                     f'interband: {names[group[0]]} -> {names[group[m]]}', 'interband')
    for kl in np.concatenate([locH, locE]):
        is_hole = not sp.car_is_electron[kl]
        same, opposite = (bandH, bandE) if is_hole else (bandE, bandH)
        for kb in same:
            rxns_add(rl, [names[kb]], [names[kl]], 'arrhenius', {'k0': gen.polaron_nu0, 'E_activation': E_trap[kl]},
                     f'self-trapping: {tag[kb]} -> {names[kl]}', 'self_trapping')
        for ko in opposite:
            rxns_add(rl, [names[kl], names[ko]], [], 'SRH', {'sigma': sigma_polaron[kl]},
                     f'polaron recombination: {names[kl]} + {tag[ko]} -> 0', 'polaron_recombination')
    for d in sp.dsel:
        parent = relax_parent[d]
        if not parent:
            continue
        if parent not in defect_names:
            warnings.warn(f'rxns_generate: relaxation parent {parent} of {defect_names[d]} not in the database')
            continue
        relaxed = sp.fam_members[sp.def_map[d]]
        parents = sp.fam_members[sp.def_map[defect_names.index(parent)]]
        for ir in relaxed:
            ip = parents[q[parents] == q[ir]]
            if ip.size:
                rxns_add(rl, [names[ip[0]]], [names[ir]], 'arrhenius', {'k0': gen.nu0_attempt, 'E_activation': gen.relax_Ea},
                         f'relaxation: {names[ip[0]]} -> {names[ir]}', 'relaxation')
    for d in sp.dsel:
        if not is_complex[d]:
            continue
        nA, nB = constituents[d][0], constituents[d][1]
        if nA not in defect_names or nB not in defect_names:
            warnings.warn(f'rxns_generate: constituents of {defect_names[d]} not in the database - complex formed by no reaction')
            continue
        memC = sp.fam_members[sp.def_map[d]]
        memA = sp.fam_members[sp.def_map[defect_names.index(nA)]]
        memB = sp.fam_members[sp.def_map[defect_names.index(nB)]]
        for iC in memC:
            for iA in memA:
                for iB in memB:
                    if q[iA] + q[iB] != q[iC] or D[iA] + D[iB] <= 0:
                        continue
                    par = {'capture_radius': gen.r_capture_cm, 'coulomb_flag': gen.coulomb_flag, 'kb_mode': kb_complex,
                           'kb_k0': gen.nu0_attempt}
                    rxns_add(rl, [names[iA], names[iB]], [names[iC]], 'diffusion', par,
                             f'complex: {names[iA]} + {names[iB]} -> {names[iC]}', 'complex')
    vacancy_families, interstitial_families, vacancy_elements, interstitial_elements = [], [], [], []
    for f in range(len(sp.fam_names)):
        if is_complex[sp.fam_dbindex[f]]:
            continue
        row = dm[sp.fam_members[f][0]]
        nz = np.flatnonzero(row != 0)
        if nz.size != 1:
            continue
        if row[nz[0]] == -1:
            vacancy_families.append(f)
            vacancy_elements.append(nz[0])
        elif row[nz[0]] == 1:
            interstitial_families.append(f)
            interstitial_elements.append(nz[0])
    use_frenkel = gen.frenkel_flag == 'On'
    if use_frenkel:
        for fv, ev in zip(vacancy_families, vacancy_elements):
            for fi, ei in zip(interstitial_families, interstitial_elements):
                if ev != ei:
                    continue
                for iV in sp.fam_members[fv]:
                    for iI in sp.fam_members[fi]:
                        if D[iV] + D[iI] <= 0:
                            continue
                        products = _carriers_for(q[iV] + q[iI], names, ie, ih)
                        rxns_add(rl, [names[iV], names[iI]], products, 'diffusion',
                                 {'capture_radius': gen.r_capture_cm, 'coulomb_flag': gen.coulomb_flag},
                                 f'Frenkel: {names[iV]} + {names[iI]} -> 0', 'frenkel')
        for d in sp.dsel:
            if not is_complex[d]:
                continue
            families = [-1, -1]
            for kc in range(2):
                name = constituents[d][kc]
                if name in defect_names and sp.def_map[defect_names.index(name)] >= 0:
                    families[kc] = sp.def_map[defect_names.index(name)]
            if min(families) < 0:
                continue
            memC = sp.fam_members[sp.def_map[d]]
            for kept in range(2):
                filled = 1 - kept
                fB = families[filled]
                memA = sp.fam_members[families[kept]]
                if fB in vacancy_families:
                    element = vacancy_elements[vacancy_families.index(fB)]
                    partners = [f for f, e in zip(interstitial_families, interstitial_elements) if e == element]
                elif fB in interstitial_families:
                    element = interstitial_elements[interstitial_families.index(fB)]
                    partners = [f for f, e in zip(vacancy_families, vacancy_elements) if e == element]
                else:
                    continue
                for fX in partners:
                    for iC in memC:
                        for iX in sp.fam_members[fX]:
                            if D[iC] + D[iX] <= 0:
                                continue
                            q_total = q[iC] + q[iX]
                            iA = memA[int(np.argmin(np.abs(q[memA] - q_total)))]
                            products = [names[iA]] + _carriers_for(q_total - q[iA], names, ie, ih)
                            rxns_add(rl, [names[iX], names[iC]], products, 'diffusion',
                                     {'capture_radius': gen.r_capture_cm, 'coulomb_flag': gen.coulomb_flag},
                                     f'complex Frenkel: {names[iX]} + {names[iC]} -> {names[iA]}', 'complex_frenkel')
    return rl
