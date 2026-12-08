"""Site exclusion (lattice-gas statistics) for KROGER.D3RP1D.

With site exclusion the species on a limited site type s (site density
N_s = conditions.num_sites[s]) cannot exceed the number of sites: the
chemical potential of species i gets the excess term

    kBT*gamma_i,   gamma_i = -sum_s n_is*ln(1 - theta_s),
    theta_s = sum_k n_ks*c_k/N_s   (fraction of the s sites that are occupied),

where n_is = defects.cs_num_each_site (sites of type s used by one defect i).
In equilibrium c_i/(1 - theta_s)^n_is follows the Boltzmann law, so the
concentration on the site saturates at N_s instead of growing without
bound.  D3RP1D carries gamma in the same slot as the degeneracy correction
of the electronic carriers: the Scharfetter-Gummel fluxes are driven by the
gradient of the full electrochemical potential (zero flux in equilibrium),
the surface (Dirichlet) values include the exclusion, and the local
chemical potentials of the post-processing use it.

Inputs: conditions.site_exclusion_site_types (0-based site types to limit;
empty or missing = no site exclusion) and conditions.num_sites (cm^-3,
one entry per site type).

Limitation: reactions that change how many sites of a limited type are
occupied (Frenkel pairs, complex formation with an interstitial, ...) would
need site-blocking factors in their rates; such networks are refused.
Reactions that keep the occupancy (capture and emission, charge transfer
between two species on the same site) are thermodynamically consistent as
they are, because both sides carry the same exclusion term.
"""

import numpy as np

from ..struct import Struct

ONE_MINUS_THETA_FLOOR = 1e-30


def site_exclusion_setup(model, conditions, defects):
    """Site-exclusion data of the model, or None when no site type is limited.

    Returns a Struct with site_types (S), count (S x Ns: sites of each type
    used by one particle of each species), occupancy (S x Ns: count/N_s),
    species (indices of the species on limited sites) and the coupled pairs
    pair_i, pair_k (d gamma_i / d c_k != 0, both orderings and i = k).
    """
    site_types = np.asarray(conditions.get('site_exclusion_site_types', []), dtype=int).ravel()
    if site_types.size == 0:
        return None
    if 'num_sites' not in conditions:
        raise ValueError('site exclusion needs conditions.num_sites (cm^-3, one entry per site type)')
    num_sites = np.asarray(conditions.num_sites, dtype=float).ravel()
    if np.any(site_types < 0) or np.any(site_types >= num_sites.size):
        raise ValueError(f'conditions.site_exclusion_site_types must be 0-based site types below {num_sites.size}')
    density = num_sites[site_types]
    if np.any(~(density > 0)):
        raise ValueError('site exclusion: the limited site types need positive conditions.num_sites')
    sites_used = np.atleast_2d(np.asarray(defects.cs_num_each_site, dtype=float))
    Ns = model.Ns
    count = np.zeros((site_types.size, Ns))
    for i in range(Ns):
        if model.carrier[i] >= 0 or model.code[i] < 0:
            continue
        count[:, i] = sites_used[model.code[i], site_types]
    if np.any(count < 0):
        raise ValueError('site exclusion: cs_num_each_site must not be negative on the limited site types')
    occupancy = count / density[:, None]
    species = np.flatnonzero(np.any(count > 0, axis=0))
    coupling = (count.T @ occupancy) != 0
    pair_i, pair_k = np.nonzero(coupling)

    # reactions must keep the occupancy of the limited sites
    if model.R > 0:
        rx = model.rx
        change = (np.asarray((rx.Mb - rx.Mf) @ count.T)).reshape(model.R, -1)
        bad = np.flatnonzero(np.any(np.abs(change) > 1e-12, axis=1))
        if bad.size:
            listed = ', '.join(str(rx.label[r]) for r in bad[:5])
            raise NotImplementedError(
                f'site exclusion: {bad.size} reaction(s) change the occupancy of a limited site type ({listed}); '
                'site-blocking factors of the rates are not implemented - close these reactions or remove the site type '
                'from conditions.site_exclusion_site_types')
    return Struct(site_types=site_types, count=count, occupancy=occupancy, species=species,
                  pair_i=pair_i, pair_k=pair_k)


def site_exclusion_excess(site_exclusion, c):
    """gamma (Ns x J, units of kBT) and 1 - theta (S x J) for concentrations c (Ns x J)."""
    c = np.asarray(c, dtype=float)
    if c.ndim == 1:
        c = c[:, None]
    free = np.maximum(1 - site_exclusion.occupancy @ c, ONE_MINUS_THETA_FLOOR)
    gamma = -site_exclusion.count.T @ np.log(free)
    return gamma, free


def site_exclusion_coupling(site_exclusion, free):
    """d gamma_i / d c_k (cm^3) for every coupled pair (npairs x J)."""
    count = site_exclusion.count
    occupancy = site_exclusion.occupancy
    weights = count[:, site_exclusion.pair_i] * occupancy[:, site_exclusion.pair_k]
    return weights.T @ (1 / free)


def site_exclusion_surface(site_exclusion, lnc_boltzmann, active):
    """Concentrations (Ns) at a surface with fixed chemical potentials.

    lnc_boltzmann: ln of the dilute (Boltzmann) concentrations of the
    species held at the surface (others ignored); active: boolean mask of
    those species.  Solves c_i = exp(lnc_i)*prod_s (1 - theta_s)^n_is with
    theta from the active species only (Newton in ln(1 - theta)).
    """
    count = site_exclusion.count
    occupancy = site_exclusion.occupancy
    S = count.shape[0]
    lnc = np.where(active, lnc_boltzmann, -np.inf)
    log_free = np.zeros(S)
    for _ in range(200):
        c = np.exp(np.minimum(lnc + count.T @ log_free, 690))
        free = np.exp(log_free)
        residual = free - 1 + occupancy @ c
        if np.max(np.abs(residual / np.maximum(free, ONE_MINUS_THETA_FLOOR))) < 1e-13:
            break
        jacobian = np.diag(free) + (occupancy * c[None, :]) @ count.T
        step = -np.linalg.solve(jacobian, residual)
        log_free = np.minimum(log_free + np.clip(step, -5, 5), 0)
    c = np.exp(np.minimum(lnc + count.T @ log_free, 690))
    c[~active] = 0
    return c
