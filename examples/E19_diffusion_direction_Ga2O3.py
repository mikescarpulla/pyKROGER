"""E19: diffusion along a crystallographic direction in monoclinic beta-Ga2O3
(KROGER.D3RP1D: conditions.depth_direction, diffusion_anisotropy_flag).

The defect database gives each diffusion tensor in the crystal frame e1 = a*,
e2 = b, e3 = c as relative Arrhenius factors scaled by the database D along a
reference direction (kinetics.diffusion_coefficients).  Checks:
  (1) Miller indices -> unit vectors: [010] = (010) normal = b; the (001)
      normal is c* at beta - 90 deg from c; [102] lies in the (-201) plane;
      the (001)/(-201) interplanar angle equals the monoclinic formula
  (2) the capture diffusivity (ellipsoid capacitance, Carlson R_F) equals
      the integral it stands for and the closed forms for spheroids
  (3) n_ref.D.n_ref along each reference direction gives back the database
      cs_Do*exp(-cs_Emigration/kBT)
  (4) with diffusion_anisotropy_flag = 'Off' every D is the database D
then prints the diffusivities normal to (010) = [010], (001) and (-201)
wafers, with the size of the a*-c off-diagonal element the tensors leave out
(bounded by |D13| <= sqrt(D11*D33)).
(MATLAB: examples/E19_diffusion_direction_Ga2O3.m)
"""

import numpy as np
from scipy.integrate import quad

import _setup  # noqa: F401
from pykroger.d3rp import ga2o3
from pykroger.kinetics import crystal_direction_vector, diffusion_capture_coefficient, diffusion_coefficients
from pykroger.loops import report_check


def sind(angle):
    return np.sin(np.radians(angle))


def cosd(angle):
    return np.cos(np.radians(angle))


def acosd(value):
    return np.degrees(np.arccos(value))


def direction(name, lattice, angles):
    return np.ravel(crystal_direction_vector(name, lattice, angles))


conditions, defects, rxns = ga2o3.setup()
lattice = conditions.lattice_constants_A
angles = conditions.lattice_angles_deg
beta = angles[1]

# (1) directions
print('(1) crystal directions (frame a*, b, c)')
n010 = direction('[010]', lattice, angles)
n_010 = direction('(010)', lattice, angles)
n001 = direction('(001)', lattice, angles)
n201 = direction('(-201)', lattice, angles)
v102 = direction('[102]', lattice, angles)
report_check('[010] and (010) normal along b', np.linalg.norm(n010 - [0, 1, 0]) + np.linalg.norm(n_010 - [0, 1, 0]), 1e-14)
report_check('(001) normal: |angle to c - (beta - 90)| (deg)', abs(acosd(n001[2]) - (beta - 90)), 1e-10)
report_check('[102] in the (-201) plane: |[102].n(-201)|', abs(v102 @ n201), 1e-14)
a, b, c = lattice
h1, k1, l1 = 0, 0, 1
h2, k2, l2 = -2, 0, 1
inv_d1 = np.sqrt(h1**2 / a**2 + k1**2 * sind(beta)**2 / b**2 + l1**2 / c**2 - 2 * h1 * l1 * cosd(beta) / (a * c)) / sind(beta)
inv_d2 = np.sqrt(h2**2 / a**2 + k2**2 * sind(beta)**2 / b**2 + l2**2 / c**2 - 2 * h2 * l2 * cosd(beta) / (a * c)) / sind(beta)
cos_phi = (h1 * h2 / a**2 + k1 * k2 * sind(beta)**2 / b**2 + l1 * l2 / c**2 - (l1 * h2 + l2 * h1) * cosd(beta) / (a * c)) / \
    (sind(beta)**2 * inv_d1 * inv_d2)
print(f'    (001)/(-201) interplanar angle {acosd(cos_phi):.3f} deg')
report_check('|angle from vectors - monoclinic formula| (deg)', abs(acosd(n001 @ n201) - acosd(cos_phi)), 1e-10)

# (2) capture diffusivity
print('\n(2) capture diffusivity of anisotropic tensors')
test_tensors = np.array([[1, 1e-3, 3e-4], [1, 0.2, 0.08], [1e-7, 2e-10, 4e-11]])
worst = 0.0
for tensor in test_tensors:
    d = tensor / tensor.max()
    R_F = 0.5 * quad(lambda t: 1 / np.sqrt((t + 1 / d[0]) * (t + 1 / d[1]) * (t + 1 / d[2])), 0, np.inf,
                     epsrel=1e-12, epsabs=0, limit=200)[0]
    D_integral = tensor.max() * np.sqrt(np.prod(d)) / R_F
    worst = max(worst, abs(diffusion_capture_coefficient(tensor)[0] / D_integral - 1))
report_check('max relative difference from the integral', worst, 1e-9)
report_check('isotropic tensor gives D exactly', abs(diffusion_capture_coefficient([2.5e-9, 2.5e-9, 2.5e-9])[0] - 2.5e-9), 0)
# spheroids: prolate (two fast axes, semi-axes 1, 1, A in the scaled space) and oblate (one fast axis)
small = 1e-6
A = 1 / np.sqrt(small)
D_prolate = np.sqrt(small) * np.sqrt(A**2 - 1) / np.arccosh(A)
D_oblate = small * np.sqrt(A**2 - 1) / np.arccos(1 / A)
report_check('two fast axes (prolate spheroid): relative difference', abs(diffusion_capture_coefficient([1, 1, small])[0] / D_prolate - 1), 1e-12)
report_check('one fast axis (oblate spheroid): relative difference', abs(diffusion_capture_coefficient([1, small, small])[0] / D_oblate - 1), 1e-12)

# (3) and (4) the database D along the reference directions; flag Off
T = conditions.T_anneal
diffusion = diffusion_coefficients(defects, conditions, T)
worst = 0.0
for k in range(defects.num_cs):
    if defects.cs_D_reference_direction[k] and diffusion.D_reference[k] > 0:
        n_ref = direction(defects.cs_D_reference_direction[k], lattice, angles)
        worst = max(worst, abs(np.sum(n_ref**2 * diffusion.D_axes[k]) / diffusion.D_reference[k] - 1))
print(f'\n(3) database D along the reference directions at {T:.0f} K')
report_check("max |n_ref'*D*n_ref/D_database - 1|", worst, 1e-13)
conditions_off = conditions.copy()
conditions_off.diffusion_anisotropy_flag = 'Off'
diffusion_off = diffusion_coefficients(defects, conditions_off, T)
print("\n(4) diffusion_anisotropy_flag = 'Off'")
report_check('max |D_depth - D_database| + |D_capture - D_database|',
             np.max(np.abs(diffusion_off.D_depth - diffusion_off.D_reference) + np.abs(diffusion_off.D_capture - diffusion_off.D_reference)), 0)

# table: D normal to the wafers used in the experiments
directions = ['[010]', '(001)', '(-201)']
show = ['V_{Ga2}^{-3}', 'Ga_{i}^{+3}', 'O_{i}^{0}', 'O_{i}^{-2}', 'V_{Ga2}-Sn_{Ga}^{-2}', 'V_{O1}^{+2}']
for T_show in (1273, 1373):
    print(f'\nD (cm^2/s) at {T_show:.0f} K along the depth of the wafer; ratio to the (001) value in brackets;')
    print('largest a*-c off-diagonal contribution relative to the value (not in the tensors)')
    print(f'  {"species":<22s} {directions[0]:<30s} {directions[1]:<30s} {directions[2]:<30s} capture')
    for name in show:
        k = defects.cs_names.index(name)
        values = np.zeros(len(directions))
        off_diagonal = np.zeros(len(directions))
        for m, depth_direction in enumerate(directions):
            conditions_m = conditions.copy()
            conditions_m.depth_direction = depth_direction
            diffusion_m = diffusion_coefficients(defects, conditions_m, T_show)
            values[m] = diffusion_m.D_depth[k]
            n = direction(depth_direction, lattice, angles)
            D_axes = diffusion_m.D_axes[k]
            off_diagonal[m] = 2 * abs(n[0] * n[2]) * np.sqrt(D_axes[0] * D_axes[2]) / values[m]
        is_isotropic = np.all(D_axes == D_axes[0])
        line = f'  {name:<22s}'
        for m in range(len(directions)):
            bound_text = '(isotropic)' if is_isotropic else f'+-{off_diagonal[m]:.2g}'
            line += f' {values[m]:.2e} [{values[m] / values[1]:7.3g}] {bound_text:<11s}'
        print(f'{line} {diffusion_m.D_capture[k]:.2e}')
