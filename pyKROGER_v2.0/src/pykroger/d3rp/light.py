"""Optical generation of electron-hole pairs for KROGER.D3RP1D and D3RP1D-TD.

Beer-Lambert absorption of a photon flux entering through one face, after
the generation models of Driftfusion (uniform or Beer-Lambert profiles with
time-dependent intensity) and the light-soaking studies of the ASU solvers
(PVRD-FASP).  The photons absorbed in each control volume are integrated
exactly, so the total generation is Phi*(1 - R)*(1 - exp(-alpha*L)) on any
mesh.  The pairs are added to the band electrons (CB) and holes (VB).

Inputs (conditions)
-------------------
light_photon_flux_cm2_s : absorbed-band photon flux on the face (cm^-2 s^-1)
light_absorption_cm     : absorption coefficient alpha (cm^-1)
light_side              : 'left' (x = 0, default) or 'right'
light_reflectance       : front reflectance R (default 0)
light_times_s, light_factors : piecewise-linear relative intensity (default 1;
                          see d3rp.protocols for steps)
generation_function     : instead of the above, a callable or registered
                          name f(x_cm, t, conditions) -> G (cm^-3 s^-1 at the
                          nodes), integrated as G*volume
light_dfactor_max       : largest change of the relative intensity per time
                          step (default 0.05)
"""

import numpy as np

from ..functions import resolve
from .protocols import PiecewiseProtocol


def has_light(conditions):
    return ('light_photon_flux_cm2_s' in conditions) or ('generation_function' in conditions)


class LightSource:
    def __init__(self, conditions):
        self.conditions = conditions
        self.dfactor_max = float(conditions.get('light_dfactor_max', 0.05))
        if 'generation_function' in conditions:
            function = conditions.generation_function
            self._generation = resolve(function) if isinstance(function, str) else function
            self.intensity = PiecewiseProtocol(conditions, times=[0.0], values=[1.0], name='light')
        else:
            self._generation = None
            if 'light_times_s' in conditions:
                self.intensity = PiecewiseProtocol(conditions, times=conditions.light_times_s,
                                                   values=conditions.light_factors, name='light')
            else:
                self.intensity = PiecewiseProtocol(conditions, times=[0.0], values=[1.0], name='light')
        self.breakpoints = self.intensity.breakpoints
        self.jump_times = self.intensity.jump_times

    def cell_generation(self, mesh, t):
        """Pairs generated per unit area in each control volume (cm^-2 s^-1, J)."""
        conditions = self.conditions
        x = mesh.x
        if self._generation is not None:
            return np.asarray(self._generation(x, t, conditions), dtype=float) * mesh.V
        factor = self.intensity.value(t)
        flux = conditions.light_photon_flux_cm2_s * (1 - conditions.get('light_reflectance', 0.0)) * factor
        alpha = conditions.light_absorption_cm
        edges = np.concatenate([[x[0]], 0.5 * (x[1:] + x[:-1]), [x[-1]]])
        if conditions.get('light_side', 'left') == 'left':
            depth = edges - x[0]
            transmitted = np.exp(-alpha * depth)
            return flux * (transmitted[:-1] - transmitted[1:])
        depth = x[-1] - edges
        transmitted = np.exp(-alpha * depth)
        return flux * (transmitted[1:] - transmitted[:-1])


def pair_species(model, conditions):
    """Species indices of the band electron and the band hole."""
    bands = list(conditions.carrier_band_ref)
    electron = hole = None
    for i in np.flatnonzero(model.carrier >= 0):
        band = bands[model.carrier[i]]
        if band == 'CB' and model.q[i] < 0:
            electron = int(i)
        elif band == 'VB' and model.q[i] > 0:
            hole = int(i)
    if electron is None or hole is None:
        raise ValueError('light: the model needs a CB electron and a VB hole carrier')
    return electron, hole
