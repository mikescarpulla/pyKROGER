"""Physical constants used by KROGER (MATLAB: core/KROGER_physical_constants.m).

physical_constants() puts the constants of the thermodynamic and kinetic
codes into conditions (CODATA 2010 values).  The SI constants below (CODATA
2018, exact where defined) are the ones of the barrier and tunneling physics
(pykroger.d3rp.barrier, schottky, schottky_tunneling, trap_tunneling,
thermionic_contact), kept in this one place (MATLAB: D3RP/D3RP_si_constants.m).
"""

import numpy as np

from .struct import Struct

ELEMENTARY_CHARGE_C = 1.602176634e-19
REDUCED_PLANCK_J_S = 1.054571817e-34
PLANCK_J_S = 6.62607015e-34
ELECTRON_MASS_KG = 9.1093837015e-31
VACUUM_PERMITTIVITY_F_M = 8.8541878128e-12
BOLTZMANN_J_K = 1.380649e-23
BOLTZMANN_EV_K = 8.617333262e-5
# 4 pi q m0 kB^2 / h^3 in A/cm2/K2 (= 120.17)
FREE_ELECTRON_RICHARDSON_A_CM2K2 = (4 * np.pi * ELEMENTARY_CHARGE_C * ELECTRON_MASS_KG * BOLTZMANN_J_K ** 2
                                    / PLANCK_J_S ** 3) * 1e-4


def physical_constants(conditions=None):
    """Physical constants used by KROGER, D3RP1D and the kinetic codes.

    ``physical_constants()`` starts a new conditions structure;
    ``physical_constants(conditions)`` adds them to an existing one.

    q     elementary charge (C)
    h     Planck constant (J s)
    kB    Boltzmann constant (eV/K)
    mo    free-electron mass (kg)
    eps0  vacuum permittivity (F/cm)
    """
    if conditions is None:
        conditions = Struct()
    conditions.q = 1.602176565e-19
    conditions.h = 6.62606957e-34
    conditions.kB = 8.6173324e-5
    conditions.mo = 9.1093837e-31
    conditions.eps0 = 8.8541878128e-14
    return conditions


KROGER_physical_constants = physical_constants
