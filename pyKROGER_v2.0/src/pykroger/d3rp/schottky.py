"""Reverse leakage current of a Schottky contact (electrons from the metal into
the semiconductor).

Two models, after W. Li, D. Jena and H. G. Xing, "A unified thermionic and
thermionic-field emission (TE-TFE) model for ideal Schottky reverse-bias
leakage current", J. Appl. Phys. 131, 015702 (2022),
https://doi.org/10.1063/5.0070668:

- :func:`schottky_leakage_wkb`: thermionic emission over the barrier plus
  WKB tunneling through it, integrated over electron energy, for the barrier
  E_c(x) - E_F(metal) that the solver computed, with image-force lowering
  (their numerical reference model, applied to any barrier shape: a charge
  layer near the contact that narrows the barrier enters directly);
- :func:`schottky_leakage_closed_form`: their closed-form unified TE-TFE
  expression (Eqs. 1-9 and the compact barrier-shape parameter beta of their
  Table II) for a triangular barrier set by the surface field alone.

Both take the material constants from conditions:
    schottky_tunneling_mass   tunneling effective mass / m0 (e.g. 0.3)
    schottky_ifl_eps_r        relative permittivity for image-force lowering
    schottky_richardson_A_cm2K2  Richardson constant A* (A/cm2/K2)
Currents are in A/cm2, positive for electrons flowing from the metal into the
semiconductor (reverse leakage).
"""

import numpy as np
from scipy.special import erfc

Q = 1.602176634e-19       # C
HBAR = 1.054571817e-34    # J s
M0 = 9.1093837015e-31     # kg
EPS0 = 8.8541878128e-12   # F/m
KB_EV = 8.617333262e-5    # eV/K

# compact model of the barrier-shape parameter beta (Li, Jena, Xing 2022, Table II)
_BETA_A = (0.7519, -0.4214, -0.0456)
_BETA_B = (-0.2719, -0.0059, -0.0011)
_BETA_C = (-0.0233, 0.0023)
_BETA_ETA0 = 0.1724


def _constants(conditions):
    mass = float(conditions['schottky_tunneling_mass'])
    eps_r = float(conditions['schottky_ifl_eps_r'])
    richardson = float(conditions['schottky_richardson_A_cm2K2'])
    return mass, eps_r, richardson


def image_force_lowering_eV(field_V_cm, eps_r):
    """Image-force barrier lowering (eV) at a surface field (V/cm)."""
    field = np.abs(np.asarray(field_V_cm, dtype=float)) * 100.0
    return np.sqrt(Q * field / (4.0 * np.pi * eps_r * EPS0))


def schottky_leakage_closed_form(field_V_cm, barrier_eV, T, conditions):
    """Closed-form unified TE-TFE reverse current (A/cm2) of Li, Jena and Xing
    (2022), Eqs. 1-9: a triangular barrier of height barrier_eV (without image
    force lowering) and surface field field_V_cm.  Returns (J_TE, J_TFE)."""
    mass, eps_r, richardson = _constants(conditions)
    kT = KB_EV * T
    field = np.abs(np.asarray(field_V_cm, dtype=float)) * 100.0       # V/m
    phi = float(barrier_eV)
    dphi = image_force_lowering_eV(field_V_cm, eps_r)
    a = _BETA_A[0] * phi ** _BETA_A[1] * np.exp(_BETA_A[2] * np.log(phi) ** 2)
    b = _BETA_B[0] + _BETA_B[1] * phi + _BETA_B[2] * phi ** 2
    c = _BETA_C[0] + _BETA_C[1] * phi
    beta = min(a * eps_r ** b * np.exp(c * np.log(eps_r) ** 2) * (mass / 0.3) ** _BETA_ETA0, 1.0)
    gamma = beta * phi / (phi - (1.0 - beta) * dphi)
    # theta as the dimensionless field-reduction factor that is 1 without image
    # force (a triangular barrier); the extracted text of Eq. 3 reads 1 - beta dphi
    # over phi_B - (1 - beta) dphi, which is not dimensionless
    theta = (1.0 - beta * dphi / phi) / (1.0 - (1.0 - beta) * dphi / phi)
    field_scale = 2.0 * np.sqrt(2.0 * mass * M0) * (KB_EV * T * Q) ** 1.5 / (Q * HBAR)   # E0 (V/m)
    saturation = richardson * T ** 2 * np.exp(-phi / kT)
    current_te = saturation * np.exp(dphi / kT)
    ratio = theta * field / field_scale
    current_tfe = (saturation * np.exp(gamma * dphi / kT) * 2.0 / np.sqrt(np.pi) * ratio
                   * np.exp(ratio ** 2 / 3.0) * (1.0 - 0.5 * erfc(ratio / 2.0)))
    return current_te, current_tfe


def closed_form_field_limit_V_cm(barrier_eV, T, conditions):
    """Upper field limit of the closed form, E0*sqrt(e phi / kT) (Eq. 15; slightly high)."""
    mass, _eps_r, _richardson = _constants(conditions)
    field_scale = 2.0 * np.sqrt(2.0 * mass * M0) * (KB_EV * T * Q) ** 1.5 / (Q * HBAR) / 100.0
    return field_scale * np.sqrt(barrier_eV / (KB_EV * T))


def schottky_leakage_wkb(x_um, barrier_eV, T, conditions, depth_nm=200.0, energy_floor_eV=-0.6,
                         num_energies=400, step_nm=0.01):
    """Thermionic + WKB tunneling reverse current (A/cm2) through the barrier
    U(x) = E_c(x) - E_F(metal) (eV) given at the depths x_um (um, x = 0 at the
    metal), with image-force lowering -q/(16 pi eps x):

        J = (A* T / kB) * int dE  P(E) ln(1 + exp(-E/kT)),

    E measured from the metal Fermi level, P = 1 above the barrier top and
    exp(-2 int sqrt(2 m (U - E))/hbar dx) below it (backflow from the
    semiconductor neglected: reverse bias).  The barrier is linearly
    interpolated onto a step_nm grid to depth_nm; energies run from
    energy_floor_eV (or the lowest U in that depth) to the barrier top.
    Returns (J_total, J_over, J_tunnel)."""
    mass, eps_r, richardson = _constants(conditions)
    kT = KB_EV * T
    x_nodes = np.asarray(x_um, dtype=float) * 1e3                      # nm
    u_nodes = np.asarray(barrier_eV, dtype=float)
    depth = min(depth_nm, x_nodes[-1])
    x = np.arange(step_nm / 2.0, depth, step_nm)                       # cell centres (nm)
    u = np.interp(x, x_nodes, u_nodes)
    image = Q / (16.0 * np.pi * eps_r * EPS0 * x * 1e-9)               # eV (J/C = V, per electron)
    u_eff = u - image
    top = u_eff.max()
    floor = max(energy_floor_eV, u_eff.min())
    energies = np.linspace(floor, top, num_energies)
    kappa_scale = np.sqrt(2.0 * mass * M0 * Q) / HBAR * 1e-9           # 1/nm per sqrt(eV)
    # tunneling exponent for every energy below the top: only the classically
    # forbidden part between the turning points counts
    excess = np.clip(u_eff[None, :] - energies[:, None], 0.0, None)
    exponent = 2.0 * kappa_scale * np.sqrt(excess).sum(axis=1) * step_nm
    probability = np.exp(-exponent)
    supply = np.logaddexp(0.0, -energies / kT)                         # ln(1 + exp(-E/kT))
    prefactor = richardson * T ** 2 / kT                               # A* T / kB, in A/cm2 per eV
    j_tunnel = np.trapezoid(prefactor * probability * supply, energies)
    # over the barrier (P = 1): A* T^2 ln-supply integrated analytically from the top
    j_over = prefactor * kT * _supply_integral(top / kT)
    return j_over + j_tunnel, j_over, j_tunnel


def _supply_integral(a):
    """int_a^inf ln(1 + exp(-t)) dt (= -Li2(-exp(-a))), by a short series or quadrature."""
    if a > 0:
        k = np.arange(1, 60)
        return float(np.sum((-1.0) ** (k + 1) * np.exp(-k * a) / k ** 2))
    t = np.linspace(a, 40.0, 4001)
    return float(np.trapezoid(np.logaddexp(0.0, -t), t))


def schottky_leakage_result(result, conditions):
    """Schottky reverse leakage of every stored profile of a run, added as
    result.schottky_leakage (when conditions.schottky_tunneling_mass is set and
    the left contact is a Schottky barrier, EFs_ref 'Ec'): t, J (thermionic +
    WKB tunneling through the computed barrier E_c(x) - E_F(metal)), J_over,
    J_tunnel, J_closed_form (Li-Jena-Xing closed form for the same barrier
    height and surface field; NaN above that model's field limit) and field_V_cm (the drop of E_c over the first
    schottky_field_depth_nm, default 10 nm, divided by that depth).  The metal
    Fermi level at the left contact is result.E_ref.  Computed after the run:
    it does not change the solution.  MATLAB twin: D3RP_schottky_leakage_result.m"""
    from ..struct import Struct
    from .geometry import surface_EF_reference
    if 'schottky_tunneling_mass' not in conditions:
        return result
    if surface_EF_reference(conditions, 'left') != 'Ec':
        return result
    field_depth_nm = float(conditions.get('schottky_field_depth_nm', 10.0))
    T = float(conditions.T_anneal)
    t = np.asarray(result.t, dtype=float)
    leak = Struct(t=t, J=np.zeros(t.size), J_over=np.zeros(t.size), J_tunnel=np.zeros(t.size),
                  J_closed_form=np.zeros(t.size), field_V_cm=np.zeros(t.size))
    for k, P in enumerate(result.prof):
        barrier = np.asarray(P.EC, dtype=float) - result.E_ref
        leak.J[k], leak.J_over[k], leak.J_tunnel[k] = schottky_leakage_wkb(P.x_um, barrier, T, conditions)
        drop = barrier[0] - np.interp(field_depth_nm, np.asarray(P.x_um) * 1e3, barrier)
        leak.field_V_cm[k] = drop / (field_depth_nm * 1e-7)
        # the closed form holds only below its field limit (Eq. 15): NaN above it
        leak.J_closed_form[k] = np.nan
        if leak.field_V_cm[k] <= closed_form_field_limit_V_cm(barrier[0], T, conditions):
            te, tfe = schottky_leakage_closed_form(leak.field_V_cm[k], barrier[0], T, conditions)
            leak.J_closed_form[k] = te + tfe
    result.schottky_leakage = leak
    return result
