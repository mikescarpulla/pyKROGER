"""Pieces of the D3RP set-ups shared by every material
(MATLAB: D3RP/D3RP_Set_Solver_Defaults.m, D3RP_constant_ambient_mu.m)."""

import numpy as np

from ..functions import register
from ..struct import Struct


def set_solver_defaults(conditions):
    """Default time-integration and Newton controls of KROGER.D3RP1D (conditions.solver)."""
    conditions.solver = Struct(
        dt0=1e-13, dt_min=1e-20, dt_max=np.inf, dt_growth_max=2, bdf_order=2, rtol=1e-3, atol_conc=1e8,
        newton_maxit=30, chord_rate=0.3, jac_reuse_ratio=3, jac_reuse_maxit=6, newton_tol=1e-8, newton_tol_phi=1e-6,
        newton_floor=1e-5, newton_slow=15, du_limit=5, dphi_limit=20, c_shift=1e3, u_max=np.log(1e26),
        conservation_fixer='On', current_step_control=False, current_atol_A_cm2=1e-12, tunneling_floor_hold=False,
        verbose=1)
    return conditions


def constant_ambient_mu(T, ambient, conditions, defects):
    """Ambient with fixed element chemical potentials: the ambient value is the mu vector
    (NaN for elements the ambient does not set)."""
    return np.asarray(ambient, dtype=float).reshape(int(defects.num_elements))


constant_ambient_mu.kroger_name = 'D3RP_constant_ambient_mu'
register('D3RP_constant_ambient_mu', constant_ambient_mu)
register('constant_ambient_mu', constant_ambient_mu)
