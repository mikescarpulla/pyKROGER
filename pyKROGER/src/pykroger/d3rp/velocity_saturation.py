"""Field-dependent mobility of the carriers (velocity saturation).

MATLAB: D3RP/D3RP_velocity_saturation.m.

Caughey-Thomas form, for band and localized (hopping) carriers alike:
  mu(E) = mu0 / (1 + (mu0*E/v_sat)^beta)^(1/beta)
with mu0 the low-field mobility of the carrier (D/kBT, the Einstein relation
used for its diffusivity) and E = |psi_j+1 - psi_j|/h the field at face
j+1/2 (along the current in 1D).  The diffusivity of the carrier at that face
is scaled by the same factor mu(E)/mu0, so the Scharfetter-Gummel flux keeps
the Einstein relation at every face and tends to c*v_sat at high field.

Inputs (per carrier, in the problem's material section):
  carrier_vsat_cm_s   saturation velocity (cm/s); NaN or Inf = no saturation
  carrier_vsat_beta   Caughey-Thomas exponent (>= 1) of the carriers that
                      have a saturation velocity
Without carrier_vsat_cm_s nothing changes (constant mobility).
"""

import numpy as np

from ..struct import Struct


def velocity_saturation_inputs(conditions, model):
    """The saturating carriers: Struct(species, vsat, beta, mobility) with
    species their model indices, mobility the low-field mobility (cm^2/Vs);
    None when no carrier has a saturation velocity."""
    if conditions.get('carrier_vsat_cm_s', None) is None:
        return None
    icar = np.asarray(model.icar, dtype=int).ravel()
    vsat = np.atleast_1d(np.asarray(conditions.carrier_vsat_cm_s, dtype=float)).ravel()
    if vsat.size != icar.size:
        raise ValueError('velocity_saturation_inputs: carrier_vsat_cm_s needs one entry per carrier (NaN = none)')
    saturates = np.isfinite(vsat) & (vsat > 0)
    if not np.any(saturates):
        return None
    beta = np.atleast_1d(np.asarray(conditions.get('carrier_vsat_beta', np.nan), dtype=float)).ravel()
    if beta.size != icar.size:
        raise ValueError('velocity_saturation_inputs: carrier_vsat_beta needs one entry per carrier')
    if np.any(~(beta[saturates] >= 1)):
        raise ValueError('velocity_saturation_inputs: carrier_vsat_beta must be >= 1 for every carrier with a '
                         'saturation velocity')
    kT = conditions.kB * conditions.T_anneal
    species = icar[saturates]
    return Struct(species=species, vsat=vsat[saturates], beta=beta[saturates],
                  mobility=np.asarray(model.D_depth, dtype=float)[species] / kT)


def caughey_thomas_factor(mobility, field_V_cm, vsat, beta):
    """mu(E)/mu0 = 1 / (1 + (mu0*E/v_sat)^beta)^(1/beta) (any shapes that broadcast)."""
    ratio = (mobility * np.abs(field_V_cm) / vsat) ** beta
    return (1 + ratio) ** (-1 / beta)


def face_mobility_factor(saturation, dphi, h, kT):
    """Factor mu(E)/mu0 at every face (rows: saturation.species) and its
    derivative d ln(factor)/d(dphi), dphi = phi_j+1 - phi_j (psi/kBT)."""
    field = np.abs(dphi) * kT / h
    mobility = saturation.mobility[:, None]
    vsat = saturation.vsat[:, None]
    beta = saturation.beta[:, None]
    ratio = (mobility * field[None, :] / vsat) ** beta
    factor = (1 + ratio) ** (-1 / beta)
    has_field = dphi != 0
    dlnfactor = np.zeros_like(ratio)
    dlnfactor[:, has_field] = -ratio[:, has_field] / (1 + ratio[:, has_field]) / dphi[None, has_field]
    return factor, dlnfactor
