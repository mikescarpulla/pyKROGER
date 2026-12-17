"""Image potential of charged species near a metal contact (off by default).

MATLAB: D3RP/D3RP_image_potential_on.m, D3RP_image_potential_shift.m,
D3RP_image_potential_contact_bc.m.

With conditions.image_potential_flag = 'On' (default 'Off'), every charged
species at distance d from a Schottky contact (EFs_ref 'Ec' or 'Ev' at that
side; the right contact only when the mesh has both faces) feels its image
charge in the metal, which lowers its energy by

    E_i(d) = Z_i^2 q / (16 pi eps0 eps_r max(d, d_c))    (eV)

(the classical image energy of a point charge Z_i q in a medium of relative
permittivity eps_r in front of a perfect conductor: Sze and Ng, Physics of
Semiconductor Devices, 3rd ed., Wiley (2007), section 3.2.4,
https://doi.org/10.1002/9780470068328).  Z_i is the charge of the species.
eps_r is conditions.schottky_ifl_eps_r for the band carriers (the
permittivity of the image-force lowering of the barrier) and conditions.eps_r
(the static permittivity) for every other charged species.  The cut-off d_c
= conditions.image_potential_cutoff_nm (default 0.2 nm) keeps the energy
finite at the contact node (d = 0), which takes the value at d_c.
Precipitates feel no image.  With both contacts Schottky the two images add.

The image energy enters the free energy of each species as a position-
dependent shift (model.band_profile.image_g = -E, eV, species x nodes; part
of shift_g, d3rp.layer_bands), so it drives drift and diffusion (the
Scharfetter-Gummel argument), shifts the emission rates of every reaction
(detailed balance at every node) and the carrier quasi-Fermi levels.  The
barrier of the Schottky tunneling and trap-assisted tunneling (d3rp.barrier
frame_energies) leaves it out, since their WKB integrals hold their own exact
image term -q/(16 pi eps x).

At an image contact each species that exchanges with the metal keeps its
surface flux v (c - c_s) consistent with the well at the contact node: c_s
is raised and v lowered by the same factor exp(E_i(d_c)/kT), so v c_s is
unchanged and the flux is zero at equilibrium.  The band carriers drift and
diffuse over the image-lowered barrier of the profile up to its top and are
emitted there (Crowell and Sze, Solid-State Electron. 9, 1035 (1966),
https://doi.org/10.1016/0038-1101(66)90127-4): the thermionic contact
(d3rp.thermionic_contact) keeps its factor exp(dphi/kT), dphi =
sqrt(qF/(4 pi eps_r eps0)) at the field F of the first cell, which is the
height of the barrier top above the bottom of the well at the contact node
less E(d_c), so the emission over the lowered top is counted once.

The image wells of multiply charged ions are deep (Z = 3, eps_r = 10, d_c =
0.2 nm: 1.6 eV at the contact node), so charged mobile defects may pile up at
the metal; the result depends on d_c and eps_r near the contact.
"""

import numpy as np

from .schottky import EPS0, Q
from .thermionic_contact import is_schottky_side

DEFAULT_CUTOFF_NM = 0.2
SWITCH_FIELD = 'image_potential_flag'


def image_potential_on(conditions):
    """True when conditions.image_potential_flag is 'On'."""
    value = conditions.get(SWITCH_FIELD, 'Off')
    if value is None:
        return False
    if str(value) not in ('On', 'Off'):
        raise ValueError("conditions.image_potential_flag must be 'On' or 'Off'")
    return str(value) == 'On'


def image_cutoff_nm(conditions):
    """d_c (nm), conditions.image_potential_cutoff_nm (default 0.2 nm)."""
    value = conditions.get('image_potential_cutoff_nm', None)
    if value is None:
        return DEFAULT_CUTOFF_NM
    value = float(np.asarray(value, dtype=float).ravel()[0])
    if not value > 0:
        raise ValueError('conditions.image_potential_cutoff_nm must be positive')
    return value


def image_sides(conditions, symmetric):
    """The contacts ('left', 'right') whose metal makes images."""
    sides = []
    if is_schottky_side(conditions, 'left'):
        sides.append('left')
    if not symmetric and is_schottky_side(conditions, 'right'):
        sides.append('right')
    return sides


def species_image_permittivity(model, conditions):
    """eps_r of the image energy of every species (Ns values)."""
    eps_r = np.full(model.Ns, float(conditions.eps_r))
    carrier_eps_r = float(np.asarray(conditions.get('schottky_ifl_eps_r', conditions.eps_r), dtype=float).ravel()[0])
    for i in range(model.Ns):
        k = int(model.carrier[i])
        if k >= 0 and bool(model.car_is_band[k]):
            eps_r[i] = carrier_eps_r
    if np.any(~(eps_r > 0)):
        raise ValueError('image potential: the relative permittivities (eps_r, schottky_ifl_eps_r) must be positive')
    return eps_r


def image_energy_eV(charge, eps_r, distance_nm, cutoff_nm):
    """E = Z^2 q / (16 pi eps0 eps_r max(d, d_c)) (eV): charge (Ns), eps_r
    (Ns), distance_nm (J) -> Ns x J."""
    distance = np.maximum(np.asarray(distance_nm, dtype=float), cutoff_nm) * 1e-9
    charge = np.asarray(charge, dtype=float)
    return (charge ** 2 / (16.0 * np.pi * EPS0 * np.asarray(eps_r, dtype=float)))[:, None] * Q / distance[None, :]


def image_shift(model, conditions, x_cm, symmetric):
    """image_g = -E (Ns x J, eV) at the nodes x_cm, the sum over the image
    contacts, or None when the image potential is off or no contact makes
    images."""
    if not image_potential_on(conditions):
        return None
    sides = image_sides(conditions, symmetric)
    if not sides:
        return None
    x = np.asarray(x_cm, dtype=float)
    cutoff = image_cutoff_nm(conditions)
    eps_r = species_image_permittivity(model, conditions)
    charge = np.asarray(model.q, dtype=float)
    image_g = np.zeros((model.Ns, x.size))
    for side in sides:
        distance_nm = (x - x[0]) * 1e7 if side == 'left' else (x[-1] - x) * 1e7
        image_g -= image_energy_eV(charge, eps_r, distance_nm, cutoff)
    if 'precips_index' in model:
        image_g[model.precips_index] = 0.0
    return image_g


def image_contact_bc(bc, model, conditions, side):
    """The surface conditions of one contact (d3rp.geometry.surface_bc) with
    the image potential: off at a contact without images (bc unchanged).
    Every exchanging species gets c_s * exp(-image_g/kT) and v *
    exp(+image_g/kT) at the contact node."""
    if not image_potential_on(conditions):
        return bc
    profile = model.get('band_profile', None)
    image_g = profile.get('image_g', None) if profile is not None else None
    if image_g is None or side not in image_sides(conditions, bool(profile.get('symmetric', False))):
        return bc
    kT = conditions.kB * conditions.T_anneal
    node = 0 if side == 'left' else -1
    ln_factor = -image_g[:, node] / kT
    exchanging = np.asarray(bc.type) > 0
    bc.c = np.where(exchanging, np.asarray(bc.c, dtype=float) * np.exp(np.minimum(ln_factor, 690.0)), bc.c)
    robin = np.asarray(bc.type) == 2
    bc.v = np.where(robin, np.asarray(bc.v, dtype=float) * np.exp(-ln_factor), bc.v)
    return bc


def image_potential_problems(conditions):
    """Pre-run checks of the image potential: (errors, warnings, notes)."""
    errors, warnings, notes = [], [], []
    value = conditions.get(SWITCH_FIELD, None)
    if value is None:
        if conditions.get('image_potential_cutoff_nm', None) is not None:
            notes.append('conditions.image_potential_cutoff_nm is set but image_potential_flag is not On: no image '
                         'potential')
        return errors, warnings, notes
    if str(value) not in ('On', 'Off'):
        errors.append("conditions.image_potential_flag must be 'On' or 'Off'")
        return errors, warnings, notes
    if str(value) == 'Off':
        return errors, warnings, notes
    try:
        cutoff = image_cutoff_nm(conditions)
    except (ValueError, TypeError):
        errors.append('conditions.image_potential_cutoff_nm must be a positive number (nm)')
        return errors, warnings, notes
    symmetric = str(conditions.get('symmetry_flag', 'Off')) == 'On'
    if not image_sides(conditions, symmetric):
        warnings.append('conditions.image_potential_flag is On but no contact is a Schottky contact (EFs_ref Ec or '
                        'Ev): no image potential')
    unsupported = []
    for k, layer in enumerate(conditions.get('layers', []) or []):
        flag = layer.get('insulator_flag', 'Off') if isinstance(layer, dict) else getattr(layer, 'insulator_flag', 'Off')
        if str(flag) == 'On':
            unsupported.append(f'insulator layers (layer {k + 1})')
            break
    if len(conditions.get('interface_defects', []) or []) > 0:
        unsupported.append('interface states (interface_defects)')
    if len(conditions.get('interfaces', []) or []) > 0:
        unsupported.append('interface reactions (interfaces)')
    if str(conditions.get('surface_growth_flag', 'Off')) == 'On':
        unsupported.append('surface growth')
    if unsupported:
        errors.append('the image potential (image_potential_flag) does not work yet with ' + ', '.join(unsupported))
    if cutoff < 0.1:
        warnings.append(f'conditions.image_potential_cutoff_nm = {cutoff:g} nm: wells this deep at the contact node '
                        'make the exchange with the metal hard to solve accurately (0.1 nm or more)')
    try:
        eps_r = float(conditions.eps_r)
        depth = Q / (16.0 * np.pi * EPS0 * eps_r * cutoff * 1e-9)
        notes.append(f'image potential: a charge 1 species has a well {depth:.2f} eV deep at the contact node '
                     f'(eps_r {eps_r:g}, cut-off {cutoff:g} nm), a charge Z species Z^2 times that; mobile charged '
                     'defects may pile up at the metal')
    except (AttributeError, KeyError, TypeError, ValueError):
        pass
    return errors, warnings, notes
