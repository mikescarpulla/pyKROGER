"""Band parameters and diffusion coefficients of the kinetic models.

MATLAB: core/kinetic_band_params.m, diffusion_coefficients.m,
diffusion_capture_coefficient.m, crystal_direction_vector.m.
"""

import re

import numpy as np

from ..struct import Struct


def kinetic_band_params(T, conditions):
    """Band gap, band edges, Nc, Nv and ni at T (KROGER energy scale, 0 = VBM at 0 K)."""
    kT = conditions.kB * T
    bands = Struct()
    if conditions.T_dep_bands_flag == 'On':
        dEg = (conditions.varshini_a * T**2) / (T + conditions.varshini_b)
        bands.Eg = conditions.Eg0 - dEg
        bands.Ec = conditions.Eg0 - conditions.EcT_fraction * dEg
        bands.Ev = (1 - conditions.EcT_fraction) * dEg
        bands.Nc = conditions.NcRef * (T / conditions.TRef) ** 1.5
        bands.Nv = conditions.NvRef * (T / conditions.TRef) ** 1.5
    else:
        bands.Eg = conditions.EgRef
        bands.Ec = conditions.EvRef + conditions.EgRef
        bands.Ev = conditions.EvRef
        bands.Nc = conditions.NcRef
        bands.Nv = conditions.NvRef
    bands.ni = np.sqrt(bands.Nc * bands.Nv) * np.exp(-bands.Eg / (2 * kT))
    return bands


def _cosd(angle):
    reduced = np.mod(angle, 360.0)
    exact = {0.0: 1.0, 90.0: 0.0, 180.0: -1.0, 270.0: 0.0}
    return exact.get(float(reduced), float(np.cos(np.radians(angle))))


def _sind(angle):
    return _cosd(90.0 - angle)


def crystal_direction_vector(direction, lattice_constants_A, lattice_angles_deg):
    """Unit vector of '[uvw]' (lattice direction) or '(hkl)' (plane normal) in the
    orthonormal crystal frame: e3 along c, e1 along a*, e2 = e3 x e1 (the
    (a*, b, c) frame of Lee, Varley, Scarpulla and Ertekin for beta-Ga2O3)."""
    direction = direction.strip()
    is_direction = len(direction) >= 2 and direction[0] == '[' and direction[-1] == ']'
    is_plane = len(direction) >= 2 and direction[0] == '(' and direction[-1] == ')'
    if not (is_direction or is_plane):
        raise ValueError(f"crystal_direction_vector: '{direction}' is not '[uvw]' (direction) or '(hkl)' (plane normal)")
    body = direction[1:-1]
    pattern = r'[-+]?\d+' if (' ' in body or ',' in body) else r'[-+]?\d'
    tokens = re.findall(pattern, body)
    if len(tokens) != 3:
        raise ValueError(f"crystal_direction_vector: '{direction}' needs three indices")
    indices = np.array([float(t) for t in tokens])
    a, b, c = [float(v) for v in lattice_constants_A]
    cos_alpha = _cosd(lattice_angles_deg[0])
    sin_alpha = _sind(lattice_angles_deg[0])
    cos_beta = _cosd(lattice_angles_deg[1])
    cos_gamma = _cosd(lattice_angles_deg[2])
    a_y = (cos_gamma - cos_alpha * cos_beta) / sin_alpha
    a_x = np.sqrt(1 - cos_beta**2 - a_y**2)
    lattice_vectors = np.array([a * np.array([a_x, a_y, cos_beta]), b * np.array([0, sin_alpha, cos_alpha]),
                                c * np.array([0, 0, 1.0])])
    if is_direction:
        v = lattice_vectors.T @ indices
    else:
        v = np.linalg.solve(lattice_vectors, indices)
    length = np.linalg.norm(v)
    if not length > 0:
        raise ValueError(f"crystal_direction_vector: '{direction}' has zero length")
    return v / length


def _carlson_RF(x, y, z):
    tolerance = 0.0025
    for _ in range(200):
        sx, sy, sz = np.sqrt(x), np.sqrt(y), np.sqrt(z)
        lam = sx * (sy + sz) + sy * sz
        x = 0.25 * (x + lam)
        y = 0.25 * (y + lam)
        z = 0.25 * (z + lam)
        average = (x + y + z) / 3
        dx = (average - x) / average
        dy = (average - y) / average
        dz = (average - z) / average
        if max(abs(dx), abs(dy), abs(dz)) < tolerance:
            break
    e2 = dx * dy - dz**2
    e3 = dx * dy * dz
    return (1 + (e2 / 24 - 0.1 - 3 * e3 / 44) * e2 + e3 / 14) / np.sqrt(average)


def diffusion_capture_coefficient(D_axes):
    """Diffusivity of 3D diffusion-limited capture, sqrt(D1 D2 D3)/R_F(1/D1, 1/D2, 1/D3),
    for each row of principal values D_axes (n x 3).  Equal values give D1;
    a zero value gives 0."""
    D_axes = np.atleast_2d(np.asarray(D_axes, dtype=float))
    out = np.zeros(D_axes.shape[0])
    for r, d in enumerate(D_axes):
        if d[0] == d[1] and d[1] == d[2]:
            out[r] = d[0]
            continue
        if not np.min(d) > 0:
            continue
        Dmax = np.max(d)
        s = d / Dmax
        out[r] = Dmax * np.sqrt(s[0] * s[1] * s[2]) / _carlson_RF(1 / s[0], 1 / s[1], 1 / s[2])
    return out


def diffusion_coefficients(defects, conditions, T):
    """Diffusion coefficients of every chargestate at T: D_reference, D_axes
    (num_cs x 3), D_capture and D_depth (see the MATLAB help).  Anisotropic
    tensors with conditions.diffusion_anisotropy_flag = 'On'."""
    kT = conditions.kB * T
    D_reference = (np.asarray(defects.cs_Do, dtype=float) * np.exp(-np.asarray(defects.cs_Emigration, dtype=float) / kT)).ravel()
    diffusion = Struct()
    diffusion.D_reference = D_reference
    diffusion.D_axes = np.repeat(D_reference[:, None], 3, axis=1)
    diffusion.D_capture = D_reference.copy()
    diffusion.D_depth = D_reference.copy()
    if conditions.get('diffusion_anisotropy_flag', 'Off') != 'On':
        return diffusion
    if 'cs_D_axes_prefactor' not in defects or 'cs_D_axes_Eact' not in defects:
        return diffusion
    prefactor = np.atleast_2d(np.asarray(defects.cs_D_axes_prefactor, dtype=float))
    Eact = np.atleast_2d(np.asarray(defects.cs_D_axes_Eact, dtype=float))
    shape = prefactor * np.exp(-Eact / kT)
    isotropic = np.all(prefactor == prefactor[:, :1], axis=1) & np.all(Eact == Eact[:, :1], axis=1)
    anisotropic = ~isotropic & (D_reference > 0)
    if not np.any(anisotropic):
        return diffusion
    if 'lattice_constants_A' not in conditions or 'lattice_angles_deg' not in conditions:
        raise ValueError('diffusion_coefficients: anisotropic diffusion needs conditions.lattice_constants_A and '
                         'conditions.lattice_angles_deg')
    depth_vector = None
    if conditions.get('depth_direction'):
        depth_vector = crystal_direction_vector(conditions.depth_direction, conditions.lattice_constants_A,
                                                conditions.lattice_angles_deg)
    vectors = {}
    for k in np.flatnonzero(anisotropic):
        name = defects.cs_D_reference_direction[k]
        if not str(name).strip():
            raise ValueError(f'diffusion_coefficients: {defects.cs_names[k]} has an anisotropic diffusion tensor but no '
                             'cs_D_reference_direction')
        if name not in vectors:
            vectors[name] = crystal_direction_vector(name, conditions.lattice_constants_A, conditions.lattice_angles_deg)
        n_ref = vectors[name]
        D_axes = D_reference[k] * shape[k] / np.sum(n_ref**2 * shape[k])
        diffusion.D_axes[k, :] = D_axes
        diffusion.D_capture[k] = diffusion_capture_coefficient(D_axes)[0]
        diffusion.D_depth[k] = np.sum(depth_vector**2 * D_axes) if depth_vector is not None else diffusion.D_capture[k]
    return diffusion
