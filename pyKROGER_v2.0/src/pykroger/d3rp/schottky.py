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
  Table II) for a triangular barrier set by the surface field alone;
- :func:`schottky_field_emission_closed_form`: field emission (FE, tunneling
  of electrons from below the metal Fermi level) through the image-rounded
  triangular (Schottky-Nordheim) barrier, the Murphy-Good expression
  (E. L. Murphy, R. H. Good, Phys. Rev. 102, 1464 (1956),
  https://doi.org/10.1103/PhysRev.102.1464; after R. H. Fowler, L. Nordheim,
  Proc. R. Soc. A 119, 173 (1928), https://doi.org/10.1098/rspa.1928.0091),
  with R. G. Forbes' approximations of the barrier functions v(f) and t(f)
  (Appl. Phys. Lett. 89, 113122 (2006), https://doi.org/10.1063/1.2354582).
  It holds above the TE-TFE closed form's field limit, where c kT < 1.

The WKB integral covers TE, TFE and FE alike: it runs over all electron
energies, from far below the metal Fermi level (FE) to above the barrier (TE).

Both take the material constants from conditions:
    schottky_tunneling_mass   tunneling effective mass / m0 (e.g. 0.3)
    schottky_ifl_eps_r        relative permittivity for image-force lowering
    schottky_richardson_A_cm2K2  Richardson constant A* (A/cm2/K2)
Currents are in A/cm2, positive for electrons flowing from the metal into the
semiconductor (reverse leakage).
"""

import numpy as np
from scipy.special import erfc

from ..constants import BOLTZMANN_EV_K as KB_EV
from ..constants import ELECTRON_MASS_KG as M0
from ..constants import ELEMENTARY_CHARGE_C as Q
from ..constants import REDUCED_PLANCK_J_S as HBAR
from ..constants import VACUUM_PERMITTIVITY_F_M as EPS0

# compact model of the barrier-shape parameter beta (Li, Jena, Xing 2022, Table II)
_BETA_A = (0.7519, -0.4214, -0.0456)
_BETA_B = (-0.2719, -0.0059, -0.0011)
_BETA_C = (-0.0233, 0.0023)
_BETA_ETA0 = 0.1724


def _constants(conditions, constants=None):
    """mass (m0), eps_r and Richardson constant (A/cm2/K2) of the barrier's
    carrier: from constants (pykroger.d3rp.barrier.carrier_constants) when
    given, else the electron values of conditions."""
    if constants is not None:
        return float(constants.mass), float(constants.eps_r), float(constants.richardson)
    mass = float(conditions['schottky_tunneling_mass'])
    eps_r = float(conditions['schottky_ifl_eps_r'])
    richardson = float(conditions['schottky_richardson_A_cm2K2'])
    return mass, eps_r, richardson


def image_force_lowering_eV(field_V_cm, eps_r):
    """Image-force barrier lowering (eV) at a surface field (V/cm)."""
    field = np.abs(np.asarray(field_V_cm, dtype=float)) * 100.0
    return np.sqrt(Q * field / (4.0 * np.pi * eps_r * EPS0))


def schottky_leakage_closed_form(field_V_cm, barrier_eV, T, conditions, constants=None):
    """Closed-form unified TE-TFE reverse current (A/cm2) of Li, Jena and Xing
    (2022), Eqs. 1-9: a triangular barrier of height barrier_eV (without image
    force lowering) and surface field field_V_cm.  Returns (J_TE, J_TFE), NaN
    when the barrier is gone (barrier_eV <= 0)."""
    mass, eps_r, richardson = _constants(conditions, constants)
    if not float(barrier_eV) > 0.0:
        return np.full(np.shape(field_V_cm), np.nan), np.full(np.shape(field_V_cm), np.nan)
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


def closed_form_field_limit_V_cm(barrier_eV, T, conditions, constants=None):
    """Upper field limit of the closed form, E0*sqrt(e phi / kT) (Eq. 15; slightly high);
    NaN when the barrier is gone (barrier_eV <= 0)."""
    mass, _eps_r, _richardson = _constants(conditions, constants)
    if not float(barrier_eV) > 0.0:
        return np.nan
    field_scale = 2.0 * np.sqrt(2.0 * mass * M0) * (KB_EV * T * Q) ** 1.5 / (Q * HBAR) / 100.0
    return field_scale * np.sqrt(barrier_eV / (KB_EV * T))


def schottky_field_emission_closed_form(field_V_cm, barrier_eV, T, conditions, max_ckT=0.8, constants=None):
    """Field-emission reverse current (A/cm2) through a Schottky-Nordheim barrier
    (triangular, height barrier_eV, surface field field_V_cm, with image-force
    rounding), the Murphy-Good expression with the same supply function and
    masses as :func:`schottky_leakage_wkb`:

        J_FE = (A*/kB^2) exp(-b v(f)) / c^2 * pi c kT / sin(pi c kT),
        b = 4 sqrt(2 m) phi^(3/2) / (3 hbar q F),  c = 2 sqrt(2 m phi) t(f) / (hbar q F),
        f = (dphi_IFL / phi)^2,  v ~ 1 - f + (f/6) ln f,  t ~ 1 + f/9 - (f/18) ln f

    (energies in J; with A* = 4 pi q m kB^2 / h^3 this is the Fowler-Nordheim
    q^3 F^2 / (8 pi h phi t^2) exp(-b v)).  Valid while c kT < 1 (the field is
    above the TE-TFE closed form's limit, where c kT = 1); NaN where
    c kT > max_ckT, where the image force removes the barrier (f >= 1), and
    everywhere when the barrier is gone (barrier_eV <= 0, e.g. lowered below
    zero by interface dipoles)."""
    mass, eps_r, richardson = _constants(conditions, constants)
    if not float(barrier_eV) > 0.0:
        return np.full(np.shape(field_V_cm), np.nan)
    field = np.abs(np.asarray(field_V_cm, dtype=float)) * 100.0        # V/m
    phi = float(barrier_eV) * Q                                         # J
    kT = KB_EV * T * Q                                                  # J
    f = (image_force_lowering_eV(field_V_cm, eps_r) / float(barrier_eV)) ** 2
    f_safe = np.clip(f, 1e-300, 1.0)
    v = 1.0 - f_safe + f_safe / 6.0 * np.log(f_safe)
    t = 1.0 + f_safe / 9.0 - f_safe / 18.0 * np.log(f_safe)
    m = mass * M0
    with np.errstate(divide='ignore', invalid='ignore'):
        b = 4.0 * np.sqrt(2.0 * m) * phi ** 1.5 / (3.0 * HBAR * Q * field)
        c = 2.0 * np.sqrt(2.0 * m * phi) * t / (HBAR * Q * field)       # 1/J
        ckT = c * kT
        thermal = np.where(ckT > 0, np.pi * ckT / np.sin(np.pi * ckT), 1.0)
        kB = KB_EV * Q                                                  # J/K
        current = richardson / kB ** 2 * np.exp(-b * v) / c ** 2 * thermal
    return np.where((ckT <= max_ckT) & (f < 1.0), current, np.nan)


def schottky_leakage_wkb(x_um, barrier_eV, T, conditions, depth_nm=200.0, energy_floor_eV=None,
                         num_energies=400, step_nm=0.01, floor_tolerance=1e-9, deepest_eV=-20.0, constants=None):
    """Thermionic + WKB tunneling reverse current (A/cm2) through the barrier
    U(x) = E_c(x) - E_F(metal) (eV) given at the depths x_um (um, x = 0 at the
    metal), with image-force lowering -q/(16 pi eps x):

        J = (A* T / kB) * int dE  P(E) ln(1 + exp(-E/kT)),

    E measured from the metal Fermi level, P = 1 above the barrier top and
    exp(-2 int sqrt(2 m (U - E))/hbar dx) below it (backflow from the
    semiconductor neglected: reverse bias).  The barrier is linearly
    interpolated onto a step_nm grid to depth_nm; energies run from the floor
    to the barrier top.  Field emission is the part from below the metal Fermi
    level (E < 0): by default (energy_floor_eV None) the floor is found for
    each barrier as the energy below which the integrand stays under
    floor_tolerance of its peak (searched down to deepest_eV, and never below
    the lowest U in the depth); a number fixes it.  Returns (J_total, J_over,
    J_tunnel, J_FE), J_FE being the part of J_tunnel from E < 0."""
    mass, eps_r, richardson = _constants(conditions, constants)
    kT = KB_EV * T
    x_nodes = np.asarray(x_um, dtype=float) * 1e3                      # nm
    u_nodes = np.asarray(barrier_eV, dtype=float)
    depth = min(depth_nm, x_nodes[-1])
    x = np.arange(step_nm / 2.0, depth, step_nm)                       # cell centres (nm)
    u = np.interp(x, x_nodes, u_nodes)
    image = Q / (16.0 * np.pi * eps_r * EPS0 * x * 1e-9)               # eV (J/C = V, per electron)
    u_eff = u - image
    top = u_eff.max()
    lowest = u_eff.min()
    kappa_scale = np.sqrt(2.0 * mass * M0 * Q) / HBAR * 1e-9           # 1/nm per sqrt(eV)
    prefactor = richardson * T ** 2 / kT                               # A* T / kB, in A/cm2 per eV

    def integrand(energies):
        # tunneling exponent for every energy below the top: only the
        # classically forbidden part between the turning points counts
        excess = np.clip(u_eff[None, :] - energies[:, None], 0.0, None)
        exponent = 2.0 * kappa_scale * np.sqrt(excess).sum(axis=1) * step_nm
        supply = np.logaddexp(0.0, -energies / kT)                     # ln(1 + exp(-E/kT))
        return prefactor * np.exp(-exponent) * supply

    if energy_floor_eV is None:
        # coarse search for where the integrand falls below floor_tolerance of its peak
        coarse = np.linspace(max(deepest_eV, lowest), top, 200)
        values = integrand(coarse)
        keep = np.nonzero(values >= floor_tolerance * values.max())[0]
        floor = coarse[max(keep[0] - 1, 0)] if keep.size else coarse[0]
    else:
        floor = energy_floor_eV
    floor = max(floor, lowest)
    energies = np.linspace(floor, top, num_energies)
    values = integrand(energies)
    j_tunnel = np.trapezoid(values, energies)
    below = energies <= 0.0
    if below.sum() >= 2:
        e_fe = np.append(energies[below], 0.0) if energies[below][-1] < 0.0 else energies[below]
        j_fe = np.trapezoid(np.interp(e_fe, energies, values), e_fe)
    else:
        j_fe = 0.0
    # over the barrier (P = 1): A* T^2 ln-supply integrated analytically from the top
    j_over = prefactor * kT * _supply_integral(top / kT)
    return j_over + j_tunnel, j_over, j_tunnel, j_fe


def _supply_integral(a):
    """int_a^inf ln(1 + exp(-t)) dt (= -Li2(-exp(-a))), by a short series or quadrature."""
    if a > 0:
        k = np.arange(1, 60)
        return float(np.sum((-1.0) ** (k + 1) * np.exp(-k * a) / k ** 2))
    t = np.linspace(a, 40.0, 4001)
    return float(np.trapezoid(np.logaddexp(0.0, -t), t))


def schottky_leakage_result(result, conditions, model=None):
    """Schottky reverse leakage of every stored profile of a run, added as
    result.schottky_leakage (when conditions.schottky_tunneling_mass is set and
    the left contact is a Schottky barrier, EFs_ref 'Ec'): t, J (thermionic +
    WKB tunneling through the computed barrier E_c(x) - E_F(metal)), J_over,
    J_tunnel, J_FE (the part of J_tunnel from below the metal Fermi level:
    field emission), J_closed_form (closed form for the same barrier height and
    surface field: Li-Jena-Xing TE + TFE up to their field limit, Murphy-Good
    field emission above it where c kT <= 0.8, NaN in between),
    J_closed_form_FE (the Murphy-Good term alone, NaN where c kT > 0.8) and
    field_V_cm (the drop of E_c over the first
    schottky_field_depth_nm, default 10 nm, divided by that depth), and label,
    which says that these currents are post-processed (with
    conditions.schottky_tunneling_feedback the coupled tunneling current of the
    solver is result.currents.J_tunneling).  The metal
    Fermi level at the left contact is result.E_ref.

    With conditions.schottky_barriers (pykroger.d3rp.barrier) and the model,
    result.schottky_leakage_barriers also holds the same currents for every
    named barrier (name, then the fields above), each in its own frame: the
    carrier's band measured from its contact's metal Fermi level (holes
    downwards) and its own constants; each current is the magnitude of the
    carriers' flow from the metal (A/cm2).  Computed after the run: it does
    not change the solution.  MATLAB twin: D3RP_schottky_leakage_result.m"""
    from .geometry import surface_EF_reference
    if 'schottky_tunneling_mass' in conditions and surface_EF_reference(conditions, 'left') == 'Ec':
        frames = [(P.x_um, np.asarray(P.EC, dtype=float) - result.E_ref) for P in result.prof]
        result.schottky_leakage = _leakage_of_frames(result, frames, conditions, None,
                                                     'the coupled tunneling current is currents.J_tunneling')
    if model is not None and 'schottky_barriers' in conditions:
        from .barrier import profile_frame, schottky_barriers
        result.schottky_leakage_barriers = []
        for barrier in schottky_barriers(model, conditions):
            frames = [profile_frame(barrier, P, conditions, result.E_ref) for P in result.prof]
            if any(frame is None for frame in frames) or not np.isfinite(barrier.constants.mass):
                continue
            leak = _leakage_of_frames(result, frames, conditions, barrier.constants,
                                      'the coupled tunneling current of each barrier is currents.J_tunneling_from_metal')
            leak.name = barrier.name
            result.schottky_leakage_barriers.append(leak)
    return result


def _leakage_of_frames(result, frames, conditions, constants, coupled_label):
    """The post-processed leakage fields of schottky_leakage_result for one
    barrier: frames holds, for every stored profile, the positions from the
    contact (um) and the barrier (eV) in the carrier's frame."""
    from ..struct import Struct
    field_depth_nm = float(conditions.get('schottky_field_depth_nm', 10.0))
    T = float(conditions.T_anneal)
    t = np.asarray(result.t, dtype=float)
    label = 'post-processed: computed after the run from the stored barriers, not part of the solution'
    if bool(conditions.get('schottky_tunneling_feedback', False)):
        label += '; ' + coupled_label
    leak = Struct(label=label, t=t, J=np.zeros(t.size), J_over=np.zeros(t.size), J_tunnel=np.zeros(t.size),
                  J_FE=np.zeros(t.size), J_closed_form=np.zeros(t.size),
                  J_closed_form_FE=np.zeros(t.size), field_V_cm=np.zeros(t.size))
    for k, (x_um, barrier) in enumerate(frames):
        leak.J[k], leak.J_over[k], leak.J_tunnel[k], leak.J_FE[k] = schottky_leakage_wkb(
            x_um, barrier, T, conditions, constants=constants)
        drop = barrier[0] - np.interp(field_depth_nm, np.asarray(x_um) * 1e3, barrier)
        leak.field_V_cm[k] = drop / (field_depth_nm * 1e-7)
        # TE + TFE closed form up to its field limit (Eq. 15), Murphy-Good FE above
        # it; NaN when the barrier is gone (barrier[0] <= 0: no closed form)
        if not barrier[0] > 0.0:
            leak.J_closed_form[k] = np.nan
            leak.J_closed_form_FE[k] = np.nan
            continue
        leak.J_closed_form_FE[k] = float(schottky_field_emission_closed_form(
            leak.field_V_cm[k], barrier[0], T, conditions, constants=constants))
        if leak.field_V_cm[k] <= closed_form_field_limit_V_cm(barrier[0], T, conditions, constants=constants):
            te, tfe = schottky_leakage_closed_form(leak.field_V_cm[k], barrier[0], T, conditions, constants=constants)
            leak.J_closed_form[k] = te + tfe
        else:
            leak.J_closed_form[k] = leak.J_closed_form_FE[k]
    return leak
