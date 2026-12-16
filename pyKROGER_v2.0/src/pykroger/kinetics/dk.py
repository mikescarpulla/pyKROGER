"""KROGER.DK (0D defect kinetics) and KROGER.SQ (sequential quenching).

MATLAB: core/+KROGER/DK.m, core/+KROGER/SQ.m, core/DK_generation_source.m,
core/DK_light_rates.m.

DK integrates the concentrations of all carriers, defect chargestates and
(optionally) precipitate size distributions in time with the reaction
network of the rxns database, diffusion to fixed sinks (reactions with the
ambient reservoir), precipitation, generation sources and illumination
(the dbt optics package).  Backward Euler in log variables with adaptive
steps; see the MATLAB help of KROGER.DK for every input.

The temperature, the defect generation and the light's time table are the
fields that the 1D solvers read too (conditions.T_anneal, with
T_anneal_times_s for a history; conditions.defect_generation;
conditions.light_times_s and light_factors), on the run's own clock (the
times of DK_time).  Each table is piecewise linear and held at its end
values outside its times (a time listed twice is a step, left-continuous).
The old names (DK_T, DK_generation, DK_light_time and DK_light_intensity)
still work as before, with a note that points to the shared name.  DK_T,
where given, wins over T_anneal (which the material setups also set), so old
problem files run unchanged; giving both names for the generation or the
light is an error.
"""

import warnings

import numpy as np
import scipy.sparse as sparse
import scipy.sparse.linalg as sparse_linalg

from ..carriers import carrier_degeneracy
from ..struct import Struct
from .equilibrium import ambient_mu_table, kinetic_equilibrium, kinetic_fullquench
from .network import kinetic_network, kinetic_network_at_T, kinetic_reaction_jacobian, kinetic_reaction_rates
from .precipitates import (precips_at_T, precips_initial, precips_rates, precips_setup, precips_sink_strength,
                           precips_size_grid)


def DK_generation_source(name, species, coefficients, time, rate):
    """One generation source of KROGER.DK (conditions.DK_generation is a list of these).

    species: names (e/n and h/p name the band carriers); coefficients: number
    of each created per event (no net charge); time, rate: events cm^-3 s^-1,
    piecewise linear in time and zero outside; time = [] with a scalar rate:
    always on.
    """
    species = [species] if isinstance(species, str) else list(species)
    source = Struct(name=name, species=species,
                    coefficients=np.atleast_1d(np.asarray(coefficients, dtype=float)).ravel(),
                    time=np.atleast_1d(np.asarray(time if time is not None else [], dtype=float)).ravel(),
                    rate=np.atleast_1d(np.asarray(rate, dtype=float)).ravel())
    if source.coefficients.size != len(source.species):
        raise ValueError('DK_generation_source: give one coefficient per species')
    if source.time.size and source.time.size != source.rate.size:
        raise ValueError('DK_generation_source: give one rate per time')
    return source


def _dbt():
    try:
        import dbt  # the trap <-> band optics package (Python version), if installed
    except ImportError as error:
        raise ImportError('Illumination in KROGER.DK needs the dbt optics package (dbt_bands, dbt_trap, ...); '
                          'it is not part of pyKROGER') from error
    return dbt


def DK_light_rates(model, conditions, T, dbt_params, transitions, has_band_to_band):
    """Optical rate constants at T from the dbt optics package, external light only
    (k_TC, k_CT, k_VT, k_TV per transition, G_band_to_band, EI_TC, EI_VT)."""
    dbt = _dbt()
    reference_density = 1.0
    n = len(transitions)
    rates = Struct(k_TC=np.zeros(n), k_CT=np.zeros(n), k_VT=np.zeros(n), k_TV=np.zeros(n), EI_TC=np.zeros(n),
                   EI_VT=np.zeros(n), G_band_to_band=0.0)
    base = Struct(dbt_params).copy()
    base.T = T
    base.kBT_eV = base.kB_eV * T
    base.carriers.vth_n = base.carriers.vth_n_300 * np.sqrt(T / 300)
    base.carriers.vth_p = base.carriers.vth_p_300 * np.sqrt(T / 300)
    base.carriers.nonEQ_mode = 'densities'
    base.carriers.n = reference_density
    base.carriers.p = reference_density
    base.bands.bgr_on = False
    base.light.int_BB_flag = False
    base.setdefault('b2b', Struct())
    base = dbt.dbt_bands(base)
    rates.Eg_dbt = base.bands.Eg_T
    rates.Eg_model = model.bands.Eg

    def spectra(params):
        params.light.Eph_eV = []
        for step in ('dbt_trap', 'dbt_nonrad_xsect', 'dbt_make_Eph', 'dbt_rad_xsect', 'dbt_photon_fields', 'dbt_rates'):
            params = getattr(dbt, step)(params)
        return params

    for j, transition in enumerate(transitions):
        params = base.copy()
        trap = transition.get('trap') or {}
        params.trap.update(trap)
        if 'ET0' not in trap:
            if transition.get('EI_TC') is not None:
                EI = transition['EI_TC']
            else:
                occupied = list(model.names).index(transition['occupied'])
                empty = list(model.names).index(transition['empty'])
                EI = model.g[empty] + model.g[model.ie] - model.g[occupied]
            params.trap.ET0 = params.bands.Ec_T - EI - params.trap.xT * params.bands.dEg
        params.b2b.on = False
        params = spectra(params)
        rates.k_TC[j] = params.trap.abs_TC
        rates.k_CT[j] = params.trap.stim_CT / reference_density
        rates.k_VT[j] = params.trap.abs_VT
        rates.k_TV[j] = params.trap.stim_TV / reference_density
        rates.EI_TC[j] = params.trap.EI_TC
        rates.EI_VT[j] = params.trap.EI_VT
    if has_band_to_band:
        params = base.copy()
        params.b2b.on = True
        if not params.light.get('Emax'):
            params.light.Emax = params.bands.Eg_T + 1.5
        params = spectra(params)
        rates.G_band_to_band = params.b2b.rates.net_gen_ext
    return rates


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _pick(x, index):
    out = np.zeros(index.size)
    has = index >= 0
    out[has] = x[index[has]]
    return out


def _interp_clamped(t_grid, values, t):
    t_grid = np.atleast_1d(np.asarray(t_grid, dtype=float))
    values = np.atleast_1d(np.asarray(values, dtype=float))
    return float(np.interp(min(max(t, t_grid[0]), t_grid[-1]), t_grid, values))


def _note_old_name(old, new):
    """The note for an old DK field name that still works."""
    warnings.warn(f'KROGER.DK: {old} still works, but the shared name is {new} (the field the 1D solvers '
                  'read too)', FutureWarning, stacklevel=3)


def _given(conditions, field):
    value = conditions.get(field, None)
    return value is not None and np.size(value) > 0


def _temperature(conditions):
    """The run's temperature table: Struct(times, T).  DK_T (the old name, on
    the times of DK_time) where given, so old problem files run unchanged
    (the material setups also set T_anneal); else T_anneal, one temperature
    or a history with T_anneal_times_s (the names the 1D solvers read too)."""
    if _given(conditions, 'DK_T'):
        _note_old_name('DK_T', 'T_anneal with T_anneal_times_s')
        T = np.atleast_1d(np.asarray(conditions.DK_T, dtype=float)).ravel()
        if T.size == 1:
            return Struct(times=np.zeros(0), T=T)
        return Struct(times=np.atleast_1d(np.asarray(conditions.DK_time, dtype=float)).ravel(), T=T)
    if not _given(conditions, 'T_anneal'):
        raise ValueError('KROGER.DK: give the temperature (T_anneal, with T_anneal_times_s for a history)')
    T = np.atleast_1d(np.asarray(conditions.T_anneal, dtype=float)).ravel()
    times = np.atleast_1d(np.asarray(conditions.get('T_anneal_times_s', []), dtype=float)).ravel()
    if times.size == 0 and T.size == 1:
        return Struct(times=np.zeros(0), T=T)
    if times.size != T.size or np.any(~np.isfinite(times)) or np.any(np.diff(times) < 0) or \
            np.any(~np.isfinite(T)) or np.any(T <= 0):
        raise ValueError('KROGER.DK: T_anneal_times_s, T_anneal: nondecreasing times (s) and as many '
                         'temperatures > 0 (K)')
    return Struct(times=times, T=T)


def _T_at(temperature, t):
    if temperature.T.size == 1:
        return float(temperature.T[0])
    if np.any(np.diff(temperature.times) == 0):
        return _held_value(temperature.times, temperature.T, t)      # a table with a step
    return _interp_clamped(temperature.times, temperature.T, t)


def _mu_at(conditions, T):
    T_grid = np.atleast_1d(np.asarray(conditions.DK_mu_T, dtype=float))
    M = np.atleast_2d(np.asarray(conditions.DK_mu, dtype=float))
    if T_grid.size == 1:
        return M[0].copy()
    Tc = min(max(T, T_grid.min()), T_grid.max())
    mu = np.zeros(M.shape[1])
    order = np.argsort(T_grid)
    for k in range(M.shape[1]):
        column = M[:, k]
        if np.all(np.isnan(column)):
            mu[k] = np.nan
        elif np.all(np.isinf(column)):
            mu[k] = column[0]
        else:
            mu[k] = np.interp(Tc, T_grid[order], column[order])
    return mu


def _table_value(time, values, t):
    if time.size == 0:
        return values[0]
    if t < time[0] or t > time[-1]:
        return 0.0
    if time.size == 1:
        return values[0]
    return float(np.interp(t, time, values))


def _species_index(model, name):
    if name in ('e', 'n', 'electron', 'electrons', 'e^{-}'):
        return model.ie
    if name in ('h', 'p', 'hole', 'holes', 'h^{+}'):
        return model.ih
    names = list(model.names)
    if name not in names:
        raise ValueError(f'KROGER.DK: species {name} is not simulated (see the species names of the model)')
    return names.index(name)


def _options(conditions, has_ambient, temperature):
    opt = Struct()
    opt.k2_other = 0.0
    L = conditions.get('DK_slab_thickness')
    if L is not None and np.size(L) and np.isfinite(L):
        opt.k2_other = np.pi ** 2 / L ** 2
    opt.k2_other += conditions.get('DK_k2_extra', 0)
    opt.init = conditions.get('DK_init', 'equilibrium')
    time = np.atleast_1d(np.asarray(conditions.DK_time, dtype=float))
    opt.t_out = np.atleast_1d(np.asarray(conditions.get('DK_t_out', np.linspace(time[0], time[-1], 300)), dtype=float))
    opt.dT_max = conditions.get('DK_dT_max', 2)
    opt.dlnc_max = conditions.get('DK_dlnc_max', 1)
    opt.c_floor = conditions.get('DK_c_floor', 1e-10)
    opt.precips_rel_floor = conditions.get('DK_precips_rel_floor', 1e-14)
    opt.tol = conditions.get('DK_newton_tol', 1e-10)
    opt.dt0 = conditions.get('DK_dt0', 1e-12)
    opt.maxit = int(conditions.get('DK_newton_maxit', 25))
    opt.eqflag = conditions.get('DK_equilibrium_flag', 'On' if has_ambient else 'Off')
    T_all = temperature.T
    opt.init_T = conditions.get('DK_init_T', T_all[0])
    default_light_T = np.array([T_all.min()]) if T_all.max() == T_all.min() else np.linspace(T_all.min(), T_all.max(), 8)
    opt.light_T = np.atleast_1d(conditions.get('DK_light_T', default_light_T))
    opt.debug = conditions.get('DK_debug', False)
    opt.verbose = int(conditions.get('DK_verbose', 0))
    return opt


def _sinks(model, closed):
    species = np.flatnonzero(model.carrier < 0)
    keep = ~np.any(np.abs(model.dm[np.ix_(species, np.flatnonzero(closed))]) > 0, axis=1)
    species = species[keep]
    q = model.q[species]
    car = -np.ones(species.size, dtype=int)
    car[q > 0] = model.ih
    car[q < 0] = model.ie
    return Struct(sp=species, nu=np.abs(q), car=car)


def _sinks_at_T(sk, model, conditions, T, mu, k2):
    kT = conditions.kB * T
    D = model.D[sk.sp]
    mu_finite = np.where(np.isfinite(mu), mu, 0.0)
    active = (D > 0) & (k2 > 0)
    lkf = np.full(sk.sp.size, -np.inf)
    lkf[active] = np.log(D[active] * k2)
    dG = sk.nu * _pick(model.g, sk.car) + model.dm[sk.sp] @ mu_finite - model.g[sk.sp]
    lkb = lkf + model.lnN[sk.sp] - sk.nu * _pick(model.lnN, sk.car) + dG / kT
    return Struct(sp=sk.sp, nu=sk.nu, car=sk.car, lkf=lkf, lkb=lkb)


def _site_limited_sink_back_rate(skT, model, lnc, dl):
    """Back rate of the sink reactions (the sinks making each species from the
    ambient and the carriers), limited by the sites of the species.

    The sink reaction is kf*(c - c_b) per unit volume (kf = D k^2, mean-field
    diffusion to sinks held at the ambient equilibrium c_b).  With dilute
    (Boltzmann) statistics c_b = kb n^nu exp(nu*dl)/kf, which exceeds the
    site density N of the species when the carriers are far from the
    ambient's equilibrium (e.g. an n-type wafer put in an O-rich ambient makes
    V_Ga with E_F near E_c).  The sites limit it: c_b' = c_b/(1 + c_b/N), a
    Langmuir (Fermi-Dirac) occupancy of the sites, the same as c_b when
    c_b << N.  Returns (the back rate kf*exp(-nu*dl)*c_b', the occupancy
    c_b'/N = a/(1 + a) with a = c_b/N)."""
    active = np.isfinite(skT.lkf)
    sb = np.zeros(skT.sp.size)
    occupancy = np.zeros(skT.sp.size)
    if not np.any(active):
        return sb, occupancy
    ln_back = skT.lkb[active] + skT.nu[active] * _pick(lnc, skT.car)[active]
    ln_a = ln_back - skT.lkf[active] + skT.nu[active] * _pick(dl, skT.car)[active] - model.lnN[skT.sp[active]]
    occupancy[active] = 0.5 * (1 + np.tanh(0.5 * ln_a))               # a/(1 + a), without overflow
    sb[active] = np.exp(np.minimum(ln_back - np.logaddexp(0.0, ln_a), 690))
    return sb, occupancy


def _fixed(conditions, defects):
    names = list(defects.element_names)
    fixed_el = [names.index(n) for n in conditions.get('fixed_element_names', [])]
    fixed_tot = list(np.atleast_1d(conditions.get('fixed_element_concs', [])))[:len(fixed_el)]
    return fixed_el, np.asarray(fixed_tot, dtype=float)


def _initial_state(model, defects, conditions, opt, T0, mu0, fixed_el, fixed_tot):
    if opt.init == 'user':
        c = np.asarray(conditions.DK_init_c, dtype=float).ravel()
        if c.size != model.Ns:
            raise ValueError(f'KROGER.DK: DK_init_c needs one concentration per species ({model.Ns}, see sol.names)')
        return c
    if opt.init in ('equilibrium', 'fullquench') and np.all(np.isnan(np.asarray(conditions.DK_mu, dtype=float))):
        raise ValueError(f"KROGER.DK: DK_init = '{opt.init}' needs the ambient (DK_mu_T, DK_mu)")
    if opt.init == 'equilibrium':
        return kinetic_equilibrium(model, conditions, T0, mu0, fixed_el, fixed_tot).c
    if opt.init == 'fullquench':
        T_init = opt.init_T
        model_init = kinetic_network_at_T(model, defects, conditions, T_init)
        eq = kinetic_equilibrium(model_init, conditions, T_init, _mu_at(conditions, T_init), fixed_el, fixed_tot)
        Cfam = np.array([eq.c[members].sum() for members in model.fam_members])
        return kinetic_fullquench(model, conditions, T0, Cfam).c
    raise ValueError(f"KROGER.DK: unknown DK_init '{opt.init}' (equilibrium, fullquench or user)")


def _text_list(value):
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return [str(v) for v in np.atleast_1d(np.asarray(value, dtype=object)).ravel()]


def _defect_generation_entries(conditions):
    value = conditions.get('defect_generation', None)
    if value is None:
        return []
    if isinstance(value, dict):
        return [Struct(value)]
    return [Struct(entry) for entry in value if entry is not None]


def _sources(conditions, model):
    """The generation sources: conditions.defect_generation (shared with the
    1D solvers; uniform in 0D, so no depth profile), or the old DK_generation."""
    sources = Struct(list=[], breakpoints=np.zeros(0))
    entries = _defect_generation_entries(conditions)
    if entries and conditions.get('DK_generation'):
        raise ValueError('KROGER.DK: give the defect generation once, as defect_generation '
                         '(DK_generation is the old name)')
    for k, entry in enumerate(entries):
        label = f'conditions.defect_generation[{k}]'
        for field in ('profile_x_um', 'profile_values', 'x_from_um', 'x_to_um'):
            if field in entry:
                raise ValueError(f'KROGER.DK: {label}.{field}: a 0D run has no depth; leave out the depth '
                                 'profile (the rate is the same everywhere)')
        names = _text_list(entry.get('species', None))
        if not names:
            raise ValueError(f'KROGER.DK: {label}.species: name the species made')
        index = np.array([_species_index(model, name) for name in names], dtype=int)
        rate = np.atleast_1d(np.asarray(entry.get('rate_cm3_s', np.nan), dtype=float)).ravel()
        if rate.size == 1:
            rate = np.full(index.size, rate[0])
        if rate.size != index.size or np.any(~np.isfinite(rate)) or np.any(rate < 0):
            raise ValueError(f'KROGER.DK: {label}.rate_cm3_s: one rate >= 0 (cm^-3 s^-1), or one per species')
        name = str(entry.get('name', f'source {k + 1}'))
        net_charge = np.sum(rate * model.q[index])
        if abs(net_charge) > 1e-12 * max(np.max(rate), 1e-300):
            raise ValueError(f'KROGER.DK: generation source {name} creates a net charge of {net_charge:g} '
                             'cm^-3 s^-1')
        if 'times_s' in entry:
            time = np.atleast_1d(np.asarray(entry.times_s, dtype=float)).ravel()
            factors = np.atleast_1d(np.asarray(entry.get('factors', np.nan), dtype=float)).ravel()
            if time.size == 0 or factors.size != time.size or np.any(np.diff(time) < 0) or \
                    np.any(~np.isfinite(factors)) or np.any(factors < 0):
                raise ValueError(f'KROGER.DK: {label}.times_s, factors: nondecreasing times (s) and as many '
                                 'factors >= 0')
        else:
            time = np.zeros(0)
            factors = np.ones(1)
        rate_reference = max(np.max(rate), 1e-300)          # the reported rate: the largest of the species
        sources.list.append(Struct(name=name, index=index, coefficients=rate / rate_reference, time=time,
                                   rate=factors * rate_reference, held=True))
        sources.breakpoints = np.concatenate([sources.breakpoints, time])
    if conditions.get('DK_generation'):
        _note_old_name('DK_generation', 'defect_generation')
    for entry in conditions.get('DK_generation') or []:
        index = np.array([_species_index(model, s) for s in entry['species']], dtype=int)
        coefficients = np.atleast_1d(np.asarray(entry['coefficients'], dtype=float))
        net_charge = np.sum(coefficients * model.q[index])
        if abs(net_charge) > 1e-12:
            raise ValueError(f"KROGER.DK: generation source {entry['name']} creates a net charge of {net_charge:g} per event")
        time = np.atleast_1d(np.asarray(entry.get('time', []), dtype=float))
        rate = np.atleast_1d(np.asarray(entry['rate'], dtype=float))
        if time.size == 0 and rate.size != 1:
            raise ValueError(f"KROGER.DK: generation source {entry['name']}: give a time for every rate")
        sources.list.append(Struct(name=entry['name'], index=index, coefficients=coefficients, time=time, rate=rate,
                                   held=False))
        sources.breakpoints = np.concatenate([sources.breakpoints, time])
    return sources


def _held_value(time, values, t):
    """Piecewise linear in time, held at the end values outside the table; a
    time listed twice is a step, left-continuous (as d3rp.protocols)."""
    if time.size == 0 or t <= time[0]:
        return float(values[0])
    if t > time[-1]:
        return float(values[-1])
    k = int(np.searchsorted(time, t, side='left'))
    if t == time[k]:
        return float(values[k])
    return float(values[k - 1] + (values[k] - values[k - 1]) * (t - time[k - 1]) / (time[k] - time[k - 1]))


def _source_rates(sources, t):
    return np.array([_held_value(s.time, s.rate, t) if s.held else _table_value(s.time, s.rate, t)
                     for s in sources.list])


def _light(conditions, defects, model, dbt_params, opt):
    light = Struct(on=False, table=None, breakpoints=np.zeros(0), time=np.zeros(0), intensity=np.ones(1), held=False)
    transitions = conditions.get('DK_optical_transitions') or []
    has_b2b = conditions.get('DK_band_to_band', 'Off') == 'On'
    if not transitions and not has_b2b:
        return light
    if dbt_params is None:
        raise ValueError('KROGER.DK: optical transitions or band-to-band generation need dbt_params (the dbt optics package)')
    light.on = True
    light.ie = model.ie
    light.ih = model.ih
    light.held = False
    if _given(conditions, 'light_times_s') and 'DK_light_time' in conditions:
        raise ValueError('KROGER.DK: give the light\'s time table once, as light_times_s and light_factors '
                         '(DK_light_time and DK_light_intensity are the old names)')
    if _given(conditions, 'light_times_s'):
        light.time = np.atleast_1d(np.asarray(conditions.light_times_s, dtype=float)).ravel()
        light.intensity = np.atleast_1d(np.asarray(conditions.get('light_factors', np.nan), dtype=float)).ravel()
        if light.intensity.size != light.time.size or np.any(np.diff(light.time) < 0) or \
                np.any(~np.isfinite(light.intensity)) or np.any(light.intensity < 0):
            raise ValueError('KROGER.DK: light_times_s, light_factors: nondecreasing times (s) and as many '
                             'factors >= 0')
        light.held = True
        light.breakpoints = light.time
    elif 'DK_light_time' in conditions:
        _note_old_name('DK_light_time and DK_light_intensity', 'light_times_s and light_factors')
        light.time = np.atleast_1d(np.asarray(conditions.DK_light_time, dtype=float))
        light.intensity = np.atleast_1d(np.asarray(conditions.DK_light_intensity, dtype=float))
        light.breakpoints = light.time
    T_grid = opt.light_T
    n = len(transitions)
    table = Struct(T=T_grid, occupied=np.zeros(n, dtype=int), empty=np.zeros(n, dtype=int))
    for j, transition in enumerate(transitions):
        table.occupied[j] = _species_index(model, transition['occupied'])
        table.empty[j] = _species_index(model, transition['empty'])
        if model.q[table.empty[j]] - model.q[table.occupied[j]] != 1:
            raise ValueError(f"KROGER.DK: optical transition {transition['occupied']} -> {transition['empty']} must remove one electron")
    for field in ('k_TC', 'k_CT', 'k_VT', 'k_TV'):
        table[field] = np.zeros((T_grid.size, n))
    table.G_band_to_band = np.zeros(T_grid.size)
    for iT, T in enumerate(T_grid):
        rates = DK_light_rates(kinetic_network_at_T(model, defects, conditions, T), conditions, T, dbt_params, transitions, has_b2b)
        for field in ('k_TC', 'k_CT', 'k_VT', 'k_TV'):
            table[field][iT] = rates[field]
        table.G_band_to_band[iT] = rates.G_band_to_band
    light.table = table
    return light


def _intensity(light, t):
    if not light.on:
        return 0.0
    if light.time.size == 0:
        return 1.0
    if light.held:
        return _held_value(light.time, light.intensity, t)
    return _table_value(light.time, light.intensity, t)


def _interp_T(T_grid, table, T):
    table = np.asarray(table, dtype=float)
    if table.ndim == 1:
        table = table[:, None]
    if np.size(T_grid) == 1:
        return table[0].copy()
    Tc = min(max(T, np.min(T_grid)), np.max(T_grid))
    out = np.zeros(table.shape[1])
    for column in range(table.shape[1]):
        k = table[:, column]
        out[column] = np.exp(np.interp(Tc, T_grid, np.log(k))) if np.all(k > 0) else np.interp(Tc, T_grid, k)
    return out


def _sources_now(sources, light, t, T):
    rates = _source_rates(sources, t)
    src = Struct(occupied=np.zeros(0, dtype=int), empty=np.zeros(0, dtype=int))
    index = [s.index for s in sources.list]
    values = [r * s.coefficients for r, s in zip(rates, sources.list)]
    magnitudes = [r * np.abs(s.coefficients) for r, s in zip(rates, sources.list)]
    intensity = _intensity(light, t)
    if light.on and intensity > 0:
        table = light.table
        G = intensity * _interp_T(table.T, table.G_band_to_band, T)[0]
        if G > 0:
            index.append(np.array([light.ie, light.ih]))
            values.append(np.array([G, G]))
            magnitudes.append(np.array([G, G]))
        if table.occupied.size:
            src.occupied = table.occupied
            src.empty = table.empty
            for field in ('k_TC', 'k_CT', 'k_VT', 'k_TV'):
                src[field] = intensity * _interp_T(table.T, table[field], T)
    src.index = np.concatenate(index).astype(int) if index else np.zeros(0, dtype=int)
    src.values = np.concatenate(values) if values else np.zeros(0)
    src.magnitudes = np.concatenate(magnitudes) if magnitudes else np.zeros(0)
    return src


def _optical_jacobian(src, r1, r2, r3, r4, ie, ih, Ns):
    occ = src.occupied
    emp = src.empty
    n = occ.size
    ie_v = np.full(n, ie)
    ih_v = np.full(n, ih)
    rows = np.concatenate([emp, occ, ie_v, emp, occ, ie_v, emp, occ, ie_v, emp, occ, ih_v, emp, occ, ih_v, emp, occ, ih_v])
    cols = np.concatenate([occ, occ, occ, ie_v, ie_v, ie_v, emp, emp, emp, emp, emp, emp, ih_v, ih_v, ih_v, occ, occ, occ])
    vals = np.concatenate([r1, -r1, r1, -r2, r2, -r2, -r2, r2, -r2, -r3, r3, r3, r4, -r4, -r4, r4, -r4, -r4])
    return sparse.csr_matrix((vals, (rows, cols)), shape=(Ns, Ns))


def _rhs(w, model, conditions, skT, precips_cells, precips_data, kbb, Ns, need_jacobian, src):
    n = w.size
    y = np.exp(w)
    c = y[:Ns]
    lnc = w[:Ns]
    icar = model.icar
    delta, ddelta = carrier_degeneracy((lnc[icar] - model.lnN[icar])[:, None], model.car_is_band, model.car_degen, conditions)
    rx = model.rx
    Ef, Eb, rate, Rp, gross_R, sR = kinetic_reaction_rates(rx, c[:, None], lnc[:, None], delta)
    F = np.zeros(n)
    gross = np.zeros(n)
    F[:Ns] = Rp[:, 0]
    gross[:Ns] = gross_R[:, 0]
    dl = delta[:, 0]
    ddl = ddelta[:, 0]
    sf = np.exp(np.minimum(skT.lkf + lnc[skT.sp] - skT.nu * _pick(dl, skT.car), 690))
    sb, occupancy = _site_limited_sink_back_rate(skT, model, lnc, dl)
    sr = sf - sb
    np.add.at(F, skT.sp, -sr)
    np.add.at(gross, skT.sp, sf + sb)
    has_car = skT.car >= 0
    np.add.at(F, skT.car[has_car], skT.nu[has_car] * sr[has_car])
    np.add.at(gross, skT.car[has_car], skT.nu[has_car] * (sf[has_car] + sb[has_car]))
    if src.index.size:
        np.add.at(F, src.index, src.values)
        np.add.at(gross, src.index, src.magnitudes)
    has_optical = src.occupied.size > 0
    if has_optical:
        ie, ih = model.ie, model.ih
        c_occ = c[src.occupied]
        c_emp = c[src.empty]
        r1 = src.k_TC * c_occ
        r2 = src.k_CT * c[ie] * c_emp
        r3 = src.k_VT * c_emp
        r4 = src.k_TV * c[ih] * c_occ
        to_empty = r1 - r2 - r3 + r4
        np.add.at(F, src.empty, to_empty)
        np.add.at(F, src.occupied, -to_empty)
        F[ie] += np.sum(r1 - r2)
        F[ih] += np.sum(r3 - r4)
        turnover = r1 + r2 + r3 + r4
        np.add.at(gross, src.empty, turnover)
        np.add.at(gross, src.occupied, turnover)
        gross[ie] += np.sum(r1 + r2)
        gross[ih] += np.sum(r3 + r4)
    has_precips = len(precips_cells) > 0
    if has_precips:
        z = y[Ns:]
        Fc, Fz, Jcc, Jcz, Jzc, Jzz, _, Gc, Gz = precips_rates(precips_cells, precips_data, model, lnc, dl, ddl, z, kbb,
                                                            need_jacobian)
        F[:Ns] += Fc
        F[Ns:] = Fz
        gross[:Ns] += Gc
        gross[Ns:] = Gz
    if not need_jacobian:
        return F, None, gross
    vRR, vMt = kinetic_reaction_jacobian(rx, Ef, Eb, rate, sR, ddelta)
    Jc = sparse.csr_matrix((vRR[:, 0], (rx.tri.i, rx.tri.k)), shape=(Ns, Ns))
    if rx.nmed > 0:
        Jc = Jc + sparse.csr_matrix((vMt[:, 0] * c[rx.mt.m], (rx.mt.i, rx.mt.m)), shape=(Ns, Ns))
    dcar_f = sf * skT.nu * _pick(ddl, skT.car)
    # the site limit makes the back rate grow more slowly with the carriers:
    # d ln sb / d ln c_car = nu - occupancy * nu * (1 + d dl / d ln c_car)
    dcar_b = skT.nu * sb - occupancy * skT.nu * (1 + _pick(ddl, skT.car)) * sb
    ii = np.concatenate([skT.sp, skT.sp[has_car], skT.car[has_car], skT.car[has_car]])
    jj = np.concatenate([skT.sp, skT.car[has_car], skT.sp[has_car], skT.car[has_car]])
    vv = np.concatenate([-sf, dcar_f[has_car] + dcar_b[has_car], skT.nu[has_car] * sf[has_car],
                         skT.nu[has_car] * (-dcar_f[has_car] - dcar_b[has_car])])
    Jc = Jc + sparse.csr_matrix((vv, (ii, jj)), shape=(Ns, Ns))
    if has_optical:
        Jc = Jc + _optical_jacobian(src, r1, r2, r3, r4, model.ie, model.ih, Ns)
    if has_precips:
        Z = sparse.diags(y[Ns:])
        Jw = sparse.bmat([[Jc + Jcc, Jcz @ Z], [Jzc, Jzz @ Z]], format='csr')
    else:
        Jw = Jc.tocsr()
    return F, Jw, gross


def _residual(w, y_old, dt, F, gross, floor_v):
    y = np.exp(w)
    sc = 1 / (y + y_old + dt * gross + 1e-300)
    r = sc * (y - y_old - dt * F)
    relevant = (y > floor_v) | (y_old > floor_v)
    return r, sc, float(np.sum(r[relevant] ** 2))


def _drop_negligible(Jw, y, y_old, floor_v, Ns):
    negligible = (y < floor_v) & (y_old < floor_v)
    negligible[:Ns] = False
    if not np.any(negligible):
        return Jw
    coo = Jw.tocoo()
    drop = negligible[coo.row] & negligible[coo.col] & (coo.row != coo.col)
    return sparse.csr_matrix((coo.data[~drop], (coo.row[~drop], coo.col[~drop])), shape=Jw.shape)


def _newton(w, y_old, dt, model, conditions, skT, precips_cells, precips_data, kbb, opt, Ns, floor_v, src):
    n = w.size
    F, Jw, gross = _rhs(w, model, conditions, skT, precips_cells, precips_data, kbb, Ns, True, src)
    r, sc, merit = _residual(w, y_old, dt, F, gross, floor_v)
    it = 0
    for it in range(1, opt.maxit + 1):
        y = np.exp(w)
        Jw = _drop_negligible(Jw, y, y_old, floor_v, Ns)
        A = (sparse.diags(y) - dt * Jw).tocsr()
        A = sparse.diags(sc) @ A
        col_scale = np.asarray(abs(A).max(axis=0).todense()).ravel()
        col_scale[~(col_scale > 0)] = 1
        with np.errstate(all='ignore'):
            dw = -sparse_linalg.spsolve((A @ sparse.diags(1 / col_scale)).tocsc(), r) / col_scale
        limit = np.full(n, 5.0)
        limit[(y < floor_v) & (y_old < floor_v)] = 50
        dw = np.clip(dw, -limit, limit)
        if not np.all(np.isfinite(dw)):
            return w, False, it
        lam = 1.0
        for _ in range(8):
            w_try = np.maximum(w + lam * dw, -650)
            F, Jw_try, gross = _rhs(w_try, model, conditions, skT, precips_cells, precips_data, kbb, Ns, True, src)
            r_try, sc_try, merit_try = _residual(w_try, y_old, dt, F, gross, floor_v)
            if merit_try < merit or merit_try < opt.tol ** 2:
                break
            lam = lam / 2
        w, Jw, r, sc, merit = w_try, Jw_try, r_try, sc_try, merit_try
        relevant = (np.exp(w) > floor_v) | (y_old > floor_v)
        if np.max(np.concatenate([np.abs(r[relevant]), [0]])) < opt.tol and \
                np.max(np.concatenate([np.abs(lam * dw[relevant]), [0]])) < 1e-6:
            return w, True, it
        if opt.debug:
            rr = np.abs(r)
            rr[~relevant] = 0
            iw = int(np.argmax(rr))
            print(f'  newton it {it}: max|r| {rr[iw]:.2e} at {iw} (y {np.exp(w[iw]):.2e}), lambda {lam:.3g}')
    relevant = (np.exp(w) > floor_v) | (y_old > floor_v)
    return w, bool(np.max(np.concatenate([np.abs(r[relevant]), [0]])) < 100 * opt.tol), it


def _record(y, Ns, model, conditions, T, precips_cells, k2, precips_data):
    cv = y[:Ns].copy()
    zv = y[Ns:].copy()
    kT = conditions.kB * T
    ie = model.ie
    x = np.log(cv[ie]) - model.lnN[ie]
    delta, _ = carrier_degeneracy(np.array([[x]]), np.array([True]), np.array([1.0]), conditions)
    EF = model.car_E[ie] + kT * (x + delta[0, 0])
    kbb = np.sqrt(k2)
    if precips_cells:
        kbb = precips_sink_strength(precips_cells, precips_data, zv, k2)
    return cv, zv, T, EF, kbb


# --------------------------------------------------------------------------
# KROGER.DK
# --------------------------------------------------------------------------

def DK(conditions, defects, rxns, precips=None, dbt_params=None):
    """0D defect kinetics (KROGER.DK); see the module help and the MATLAB help for the inputs.

    Returns a Struct: t, T, EF, c (species x times), names, q, k_sink,
    fam_names, fam_members, Cfam, element_names, element_totals_defects,
    nsteps, nrejected, generation_names, generation_rates, light_intensity,
    optical, c_equilibrium/EF_equilibrium (DK_equilibrium_flag 'On') and,
    with precipitates, precips_names, z_names, z, precips_number,
    precips_units, precips_mean_size, precips_mean_radius_nm,
    element_totals_precips, precips_size_grid.
    """
    conditions = Struct(conditions)
    has_ambient = 'DK_mu_T' in conditions and 'DK_mu' in conditions
    temperature = _temperature(conditions)
    if not has_ambient:
        conditions.DK_mu_T = temperature.T[0]
        conditions.DK_mu = np.full((1, int(defects.num_elements)), np.nan)
    opt = _options(conditions, has_ambient, temperature)
    time = np.atleast_1d(np.asarray(conditions.DK_time, dtype=float))
    t0, t_end = time[0], time[-1]
    T0 = _T_at(temperature, t0)
    model = kinetic_network(defects, conditions, T0, rxns)
    Ns = model.Ns
    precips_list = [] if precips is None else ([precips] if isinstance(precips, dict) else list(precips))
    has_precips = len(precips_list) > 0
    precips_cells = precips_setup(precips_list, model, defects) if has_precips else []
    nz = sum(e.nz for e in precips_cells)
    mu0 = _mu_at(conditions, T0)
    sk = _sinks(model, np.isnan(mu0))
    k2_other = opt.k2_other
    fixed_el, fixed_tot = _fixed(conditions, defects)
    c = _initial_state(model, defects, conditions, opt, T0, mu0, fixed_el, fixed_tot)
    sources = _sources(conditions, model)
    light = _light(conditions, defects, model, dbt_params, opt)
    breakpoints = np.unique(np.concatenate([sources.breakpoints, light.breakpoints]))
    breakpoints = breakpoints[(breakpoints > t0) & (breakpoints < t_end)]
    c = np.maximum(c, 1e-300)
    z = np.zeros(nz)
    if has_precips:
        z = precips_initial(precips_cells, precips_list, model, conditions, T0, c)
        if conditions.get('DK_init_precips') is not None and np.size(conditions.DK_init_precips):
            z = np.maximum(z, np.asarray(conditions.DK_init_precips, dtype=float).ravel())
    y = np.concatenate([c, z])
    w = np.log(y)
    rel_w = np.ones(Ns + nz)
    is_z = np.zeros(Ns + nz, dtype=bool)
    mono_all = []
    for e in precips_cells:
        rel_w[Ns + e.off:Ns + e.off + e.nz] = e.units
        is_z[Ns + e.off:Ns + e.off + e.nz] = True
        mono_all.extend(e.mono)
    mono_all = np.unique(np.array(mono_all, dtype=int))

    t_out = opt.t_out
    nout = t_out.size
    C_out = np.zeros((Ns, nout))
    Z_out = np.zeros((nz, nout))
    T_out = np.zeros(nout)
    EF_out = np.zeros(nout)
    k_out = np.zeros(nout)
    io = 0
    precips_data = precips_at_T(precips_cells, precips_list, model, conditions, T0) if has_precips else []
    while io < nout and t_out[io] <= t0:
        C_out[:, io], Z_out[:, io], T_out[io], EF_out[io], k_out[io] = _record(y, Ns, model, conditions, T0, precips_cells,
                                                                              k2_other, precips_data)
        io += 1

    t = t0
    dt = opt.dt0
    nsteps = 0
    nrej = 0
    Tm = T0
    while t < t_end * (1 - 1e-14):
        h = 1e-9 * max(1, t)
        dTdt = abs(_T_at(temperature, min(t + h, t_end)) - _T_at(temperature, t)) / h
        if dTdt > 0:
            dt = min(dt, opt.dT_max / dTdt)
        dt = min(dt, t_end - t)
        if io < nout and t + dt > t_out[io]:
            dt = t_out[io] - t
        later = breakpoints[breakpoints > t * (1 + 1e-12)]
        if later.size and t + dt > later[0]:
            dt = later[0] - t
        t_new = t + dt
        T_new = _T_at(temperature, t_new)
        if abs(T_new - Tm) > 0:
            model = kinetic_network_at_T(model, defects, conditions, T_new)
            Tm = T_new
            if has_precips:
                precips_data = precips_at_T(precips_cells, precips_list, model, conditions, Tm)
        mu = _mu_at(conditions, T_new)
        skT = _sinks_at_T(sk, model, conditions, T_new, mu, k2_other)
        kbb = precips_sink_strength(precips_cells, precips_data, np.exp(w[Ns:]), k2_other) if has_precips else 0.0
        y_old = np.exp(w)
        floor_v = np.full(Ns + nz, opt.c_floor)
        if has_precips:
            U_ref = np.sum(y_old[mono_all]) + np.sum(rel_w[is_z] * y_old[is_z])
            floor_v[is_z] = opt.precips_rel_floor * U_ref / rel_w[is_z]
        src = _sources_now(sources, light, t_new, T_new)
        w_new, ok, nit = _newton(w, y_old, dt, model, conditions, skT, precips_cells, precips_data, kbb, opt, Ns, floor_v, src)
        big = 0.0
        if ok:
            dw = np.abs(w_new - w)
            relevant = np.exp(np.maximum(w_new, w)) > floor_v
            big = float(np.max(np.concatenate([dw[relevant], [0]])))
            if big > opt.dlnc_max:
                ok = False
        if not ok:
            nrej += 1
            dt = dt / 4
            if dt < 1e-30:
                raise RuntimeError(f'KROGER.DK: time step underflow at t = {t:g} s, T = {T_new:g} K')
            continue
        w_prev = w
        w = w_new
        t = t_new
        nsteps += 1
        if opt.verbose > 0 and nsteps % opt.verbose == 0:
            dwv = np.abs(w_new - w_prev)
            dwv[~(np.exp(np.maximum(w_new, w_prev)) > floor_v)] = 0
            iw = int(np.argmax(dwv))
            print(f'KROGER.DK: step {nsteps}  t = {t:.4e} s  T = {T_new:.1f} K  dt = {dt:.3e} s  rejected {nrej}  '
                  f'Newton its {nit}  max dln {dwv[iw]:.2e} at {iw} ({np.exp(w_new[iw]):.3e})')
        y = np.exp(w)
        while io < nout and t_out[io] <= t * (1 + 1e-12):
            C_out[:, io], Z_out[:, io], T_out[io], EF_out[io], k_out[io] = _record(y, Ns, model, conditions, T_new,
                                                                                  precips_cells, k2_other, precips_data)
            io += 1
        grow = min(2, 0.7 * opt.dlnc_max / max(big, 1e-6))
        if nit > 12:
            grow = min(grow, 1)
        dt = dt * max(grow, 0.5)

    sol = Struct()
    sol.problem = 'DK'
    sol.t = t_out
    sol.T = T_out
    sol.names = list(model.names)
    sol.q = model.q
    sol.c = C_out
    sol.EF = EF_out
    sol.k_sink = k_out
    sol.fam_names = list(model.fam_names)
    sol.fam_members = model.fam_members
    sol.Cfam = np.array([C_out[members].sum(axis=0) for members in model.fam_members]).reshape(-1, nout)
    sol.element_names = list(defects.element_names)
    sol.element_totals_defects = model.dm.T @ C_out
    sol.nsteps = nsteps
    sol.nrejected = nrej
    if has_precips:
        sol.precips_names = [e.name for e in precips_cells]
        sol.z_names = [n for e in precips_cells for n in e.var_names]
        sol.z = Z_out
        P = len(precips_cells)
        el_precips = np.zeros((int(defects.num_elements), nout))
        sol.precips_number = np.zeros((P, nout))
        sol.precips_units = np.zeros((P, nout))
        sol.precips_mean_size = np.zeros((P, nout))
        sol.precips_mean_radius_nm = np.zeros((P, nout))
        for p, (e, d) in enumerate(zip(precips_cells, precips_list)):
            iz = slice(e.off, e.off + e.nz)
            units = e.units @ Z_out[iz]
            numbers = Z_out[iz].sum(axis=0)
            sol.precips_number[p] = numbers
            sol.precips_units[p] = units
            sol.precips_mean_size[p] = units / np.maximum(numbers, 1e-300)
            sol.precips_mean_radius_nm[p] = 1e7 * (3 * d.Omega * sol.precips_mean_size[p] / (4 * np.pi)) ** (1 / 3)
            el_precips += np.outer(e.u, units)
        sol.element_totals_precips = el_precips
        sol.precips_size_grid = precips_size_grid(precips_cells, [(3 * d.Omega / (4 * np.pi)) ** (1 / 3) for d in precips_list])
    sol.generation_names = [s.name for s in sources.list]
    sol.generation_rates = np.array([_source_rates(sources, tk) for tk in t_out]).T.reshape(len(sources.list), nout)
    sol.light_intensity = np.array([_intensity(light, tk) for tk in t_out])
    sol.optical = light.table
    if opt.eqflag == 'On':
        sol.c_equilibrium = np.zeros((Ns, nout))
        sol.EF_equilibrium = np.zeros(nout)
        for k in range(nout):
            mk = kinetic_network_at_T(model, defects, conditions, T_out[k])
            eqk = kinetic_equilibrium(mk, conditions, T_out[k], _mu_at(conditions, T_out[k]), fixed_el, fixed_tot)
            sol.c_equilibrium[:, k] = eqk.c
            sol.EF_equilibrium[k] = eqk.EF
    return sol


def SQ(conditions, defects, rxns, precips=None):
    """KROGER.SQ: sequential quenching (cooling from equilibrium with the ambient), run with DK.

    Inputs SQ_time, SQ_T, SQ_ambient (or SQ_mu_T, SQ_mu), SQ_slab_thickness,
    SQ_k2_extra, SQ_t_out, SQ_init_precips; other DK_ settings pass through.
    """
    run = Struct(conditions).copy()
    run.DK_time = conditions.SQ_time
    for field in ('DK_T', 'T_anneal', 'T_anneal_times_s'):
        run.pop(field, None)
    run.T_anneal = conditions.SQ_T
    if np.size(conditions.SQ_T) > 1:
        run.T_anneal_times_s = conditions.SQ_time
    if 'SQ_mu' in conditions:
        run.DK_mu_T = conditions.SQ_mu_T
        run.DK_mu = conditions.SQ_mu
    else:
        T = np.atleast_1d(np.asarray(conditions.SQ_T, dtype=float))
        run.DK_mu_T = np.linspace(T.min(), T.max(), 46)
        run.DK_mu = ambient_mu_table(run.DK_mu_T, conditions.SQ_ambient, conditions, defects)
    run.DK_init = 'equilibrium'
    for name in ('slab_thickness', 'k2_extra', 't_out', 'init_precips'):
        if 'SQ_' + name in conditions:
            run['DK_' + name] = conditions['SQ_' + name]
    if conditions.get('DK_generation') or _defect_generation_entries(conditions):
        raise ValueError('KROGER.SQ: a cooling with generation sources is a KROGER.DK problem')
    sol = DK(run, defects, rxns, precips)
    sol.problem = 'SQ'
    return sol
