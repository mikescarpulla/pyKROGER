"""Band-to-band tunneling: the local model of Hurkx et al.

Off by default.  MATLAB twins: D3RP/D3RP_band_to_band_tunneling_setup.m and
D3RP_band_to_band_tunneling_rate.m.

In a strong field an electron of the valence band tunnels into the
conduction band, which makes an electron-hole pair (and the reverse
removes one).  The local model of Hurkx, Klaassen and Knuvers (IEEE Trans.
Electron Devices 39, 331 (1992), https://doi.org/10.1109/16.121690) gives
the net recombination rate at each node as

    U = A |F|^sigma exp(-F0/|F|) D,    D = (n p - ni^2)/((n + ni)(p + ni))

(cm^-3 s^-1; F in V/cm), with the inputs

    conditions.band_to_band_tunneling_prefactor   A (cm^-3 s^-1 (V/cm)^-sigma;
                                                  0 or missing: off)
    conditions.band_to_band_tunneling_field_V_cm  F0 (V/cm)
    conditions.band_to_band_tunneling_power       sigma (default 2)

D is -1 in a depleted region (generation A |F|^sigma exp(-F0/|F|)), 0 in
equilibrium and at most 1, so U never exceeds the tunneling rate.  n and p
are the first band electron and hole; ni^2 = E_b/k_f of their band_to_band
reaction e + h -> 0 (the generator's gen.B_rad: the thermal generation rate
over the rate constant, with the degeneracy correction of k_f), so it
follows the local bands, the degeneracy and the temperature the same way the
radiative recombination does; that reaction has to be in the network.  F is the field at the node
(central difference of the potential, as for the field-enhanced reactions).
The pair is made and removed at its node: the electron and hole currents
carry it to the contacts, so the total current needs no extra term.
"""

import numpy as np

from ..struct import Struct
from .trap_tunneling import node_field

SMALLEST_FIELD_V_CM = 1.0


def band_to_band_tunneling_setup(model, conditions):
    """The inputs of the band-to-band tunneling (None when it is off): the
    band electron and hole, their band_to_band reaction, A, F0 and sigma."""
    prefactor = conditions.get('band_to_band_tunneling_prefactor', None)
    if prefactor is None or float(prefactor) == 0.0:
        return None
    prefactor = float(prefactor)
    field = conditions.get('band_to_band_tunneling_field_V_cm', None)
    power = float(conditions.get('band_to_band_tunneling_power', None) or 2.0)
    if not prefactor > 0:
        raise ValueError('conditions.band_to_band_tunneling_prefactor: give a positive number (or 0 for off)')
    if field is None or not float(field) > 0:
        raise ValueError('conditions.band_to_band_tunneling_field_V_cm: give the positive field F0 (V/cm)')
    if 'ih' not in model or 'ie' not in model:
        raise ValueError('band-to-band tunneling needs a band electron and a band hole')
    ie = int(model.ie)
    ih = int(model.ih)
    rx = model.rx
    Mf = rx.Mf.toarray() if hasattr(rx.Mf, 'toarray') else np.asarray(rx.Mf)
    Mb = rx.Mb.toarray() if hasattr(rx.Mb, 'toarray') else np.asarray(rx.Mb)
    reaction = -1
    for r in range(Mf.shape[0]):
        reactants = np.flatnonzero(Mf[r])
        if (sorted(reactants.tolist()) == sorted([ie, ih]) and np.all(Mf[r, reactants] == 1)
                and not np.any(Mb[r])):
            reaction = r
            break
    if reaction < 0:
        raise ValueError('band-to-band tunneling needs the band_to_band reaction e + h -> 0 of the band '
                         'electron and hole in the network (gen.B_rad > 0 in rxns_generate)')
    return Struct(electron=ie, hole=ih, reaction=reaction, prefactor=prefactor, field_V_cm=float(field),
                  power=power)


def band_to_band_tunneling_rate(setup, phi, x_cm, c, ni2, kT):
    """The net recombination rate U (J) at the nodes and its derivatives:
    (U, dU_dn, dU_dp, left, right, dU_dleft, dU_dright), with left and right
    the neighbours whose phi sets the field at each node; ni2 (J) is n_i^2."""
    field, left, right, dfield_dleft, dfield_dright = node_field(phi, x_cm, kT)
    magnitude = np.abs(field)
    sign = np.sign(field)
    on = magnitude > SMALLEST_FIELD_V_CM
    tunneling = np.zeros_like(magnitude)
    dtunneling = np.zeros_like(magnitude)
    F = magnitude[on]
    tunneling[on] = setup.prefactor * F ** setup.power * np.exp(-setup.field_V_cm / F)
    dtunneling[on] = tunneling[on] * (setup.power / F + setup.field_V_cm / F ** 2)
    n = c[setup.electron]
    p = c[setup.hole]
    ni2 = np.asarray(ni2, dtype=float)
    ni = np.sqrt(np.maximum(ni2, 0.0))
    denominator = (n + ni) * (p + ni)
    D = (n * p - ni2) / np.maximum(denominator, 1e-300)
    U = tunneling * D
    dU_dn = tunneling * ni / np.maximum((n + ni) ** 2, 1e-300)
    dU_dp = tunneling * ni / np.maximum((p + ni) ** 2, 1e-300)
    dU_dleft = dtunneling * D * sign * dfield_dleft
    dU_dright = dtunneling * D * sign * dfield_dright
    return U, dU_dn, dU_dp, left, right, dU_dleft, dU_dright
