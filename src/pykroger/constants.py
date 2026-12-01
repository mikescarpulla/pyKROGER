"""Physical constants used by KROGER (MATLAB: core/KROGER_physical_constants.m)."""

from .struct import Struct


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
