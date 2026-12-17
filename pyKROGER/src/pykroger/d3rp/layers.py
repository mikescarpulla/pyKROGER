"""Layered wafers of KROGER.D3RP1D and D3RP1D-TD.

MATLAB: D3RP/D3RP_layers.m, D3RP_layer_nodes.m, D3RP_insulator_nodes.m.

conditions.layers is a list (one entry per layer, from the front face x = 0 to
the back face x = L) of Structs or dicts with

- ``name``: label (text)
- ``thickness_um``: thickness (um)
- ``donor_density_cm3``: ionized donors N_D (cm^-3), fixed positive charge
- ``acceptor_density_cm3``: ionized acceptors N_A (cm^-3), fixed negative charge
- ``fixed_element_concs`` (optional): totals of conditions.fixed_element_names
  in this layer (cm^-3, one per element; default conditions.fixed_element_concs).
  A total of 0 leaves the element out of the layer.
- ``electron_affinity_eV``, ``band_gap_eV``, ``Nc_cm3``, ``Nv_cm3``, ``eps_r``
  (optional): the layer's own bands and permittivity, a number or a
  [front, back] pair for a graded layer (pykroger.d3rp.layer_bands).  A layer
  that gives none of them has the material's own.
- ``insulator_flag`` (optional, 'On' or 'Off', default 'Off'): the layer is an
  insulator, such as the gate oxide of a MOS capacitor.  It holds no species
  (no band carriers and no defects: its element totals are 0) and no species
  crosses a face that touches one of its nodes, so only Poisson's equation is
  solved there, with the layer's permittivity and its doping as a fixed
  charge (oxide charge).  A contact on an insulator layer is a gate: its
  surface Fermi level (conditions.EFs_ref 'Ec' and EFs_<side>_eV, measured
  from the insulator's own conduction band) sets the potential, and no
  current but the displacement current flows through it.  The nodes of the
  layer are those of the band profile (pykroger.d3rp.layer_bands: the node
  on an interface belongs to the front layer), so an insulator in front of a
  semiconductor leaves the semiconductor's surface one mesh step
  (conditions.mesh_h0_nm) behind the interface.

The doping is a fixed, fully ionized background charge (no dopant species, no
freeze-out); it enters Poisson's equation and the charge balance of each
layer's bulk state (pykroger.d3rp.initial.initial_bulk).  The wafer thickness
is the sum of the layer thicknesses.  Every layer has the same defects and
reactions; the doping, the defect totals and (with the optional band fields)
the bands and permittivity differ.
"""

import numpy as np

from ..struct import Struct


def _get(layer, name, default=None):
    if isinstance(layer, dict):
        value = layer.get(name, default)
    else:
        value = getattr(layer, name, default)
    if value is None or (isinstance(value, (list, tuple, np.ndarray)) and np.size(value) == 0):
        return default
    return value


def layers(conditions):
    """The layers of conditions.layers, or None without layers.

    Returns a Struct with count, names, thickness_cm (n), interfaces_cm (n + 1,
    0 .. L), net_doping (n, N_D - N_A, cm^-3), fixed_element_concs (nfixed x n),
    insulator (n, True for an insulator layer) and reference (0-based index of the layer at the back face, whose bulk
    Fermi level is E_ref).
    """
    source = conditions.get('layers') if isinstance(conditions, dict) else getattr(conditions, 'layers', None)
    if source is None or len(source) == 0:
        return None
    fixed_names = list(conditions.get('fixed_element_names', []))
    default_totals = np.atleast_1d(np.asarray(conditions.get('fixed_element_concs', []), dtype=float))
    n = len(source)
    out = Struct()
    out.count = n
    out.names = []
    out.thickness_cm = np.zeros(n)
    out.net_doping = np.zeros(n)
    out.fixed_element_concs = np.zeros((len(fixed_names), n))
    out.insulator = np.zeros(n, dtype=bool)
    for k, layer in enumerate(source):
        out.names.append(str(_get(layer, 'name', f'layer {k + 1}')))
        thickness = float(_get(layer, 'thickness_um'))
        if thickness <= 0:
            raise ValueError(f'conditions.layers[{k}].thickness_um must be positive')
        out.thickness_cm[k] = thickness * 1e-4
        donors = float(_get(layer, 'donor_density_cm3', 0.0))
        acceptors = float(_get(layer, 'acceptor_density_cm3', 0.0))
        out.net_doping[k] = donors - acceptors
        flag = str(_get(layer, 'insulator_flag', 'Off'))
        if flag not in ('On', 'Off'):
            raise ValueError(f"conditions.layers[{k}].insulator_flag must be 'On' or 'Off'")
        out.insulator[k] = flag == 'On'
        if out.insulator[k]:
            # an insulator holds no defects
            totals = np.atleast_1d(np.asarray(_get(layer, 'fixed_element_concs', np.zeros(len(fixed_names))),
                                              dtype=float))
            if np.any(totals != 0):
                raise ValueError(f'conditions.layers[{k}] is an insulator (insulator_flag On): its '
                                 f'fixed_element_concs must be 0')
        else:
            totals = np.atleast_1d(np.asarray(_get(layer, 'fixed_element_concs', default_totals), dtype=float))
        if totals.size != len(fixed_names):
            raise ValueError(f'conditions.layers[{k}].fixed_element_concs needs one total per element of '
                             f'conditions.fixed_element_names ({len(fixed_names)})')
        out.fixed_element_concs[:, k] = totals
    out.interfaces_cm = np.concatenate([[0.0], np.cumsum(out.thickness_cm)])
    out.reference = n - 1
    thickness_um = conditions.get('thickness_um')
    if thickness_um is not None and np.size(thickness_um) > 0:
        if abs(float(thickness_um) * 1e-4 - out.interfaces_cm[-1]) > 1e-9 * out.interfaces_cm[-1]:
            raise ValueError(f'conditions.thickness_um ({float(thickness_um):g} um) differs from the sum of the layer '
                             f'thicknesses ({1e4 * out.interfaces_cm[-1]:g} um); leave thickness_um out with layers')
    return out


def node_layer(layer_info, x):
    """Layer (0-based) of each node x (cm): the node on an interface belongs
    to the front layer, as in the band profile (pykroger.d3rp.layer_bands)."""
    x = np.asarray(x, dtype=float).ravel()
    interfaces = layer_info.interfaces_cm
    tolerance = 1e-9 * interfaces[-1]
    index = np.searchsorted(interfaces[1:] + tolerance, x, side='left')
    return np.minimum(index, layer_info.count - 1)


def insulator_nodes(conditions, x):
    """The nodes and faces of the insulator layers (insulator_flag On) of a
    mesh with nodes x (cm), or None without insulator layers.

    Returns a Struct with nodes (J, True at a node of an insulator layer) and
    faces (J - 1, True at a face that touches such a node: no species crosses
    it).
    """
    layer_info = layers(conditions)
    if layer_info is None or not np.any(layer_info.insulator):
        return None
    nodes = layer_info.insulator[node_layer(layer_info, x)]
    faces = nodes[:-1] | nodes[1:]
    return Struct(nodes=nodes, faces=faces)


def layer_nodes(layer_info, x):
    """Layer content of the control volumes of a mesh with nodes x (cm).

    The control volume of node j runs from the midpoint with node j-1 to the
    midpoint with node j+1 (the faces at x[0] and x[-1] are the outer faces).
    Returns a Struct with weights (n x J: fraction of the control volume of
    node j in layer k, each column summing to 1) and fixed_charge (J: net
    fixed doping N_D - N_A averaged over the control volume, cm^-3).
    """
    x = np.asarray(x, dtype=float).ravel()
    mid = 0.5 * (x[:-1] + x[1:])
    volume_start = np.concatenate([[x[0]], mid])
    volume_end = np.concatenate([mid, [x[-1]]])
    volume = volume_end - volume_start
    n = layer_info.count
    weights = np.zeros((n, x.size))
    for k in range(n):
        top = layer_info.interfaces_cm[k]
        bottom = layer_info.interfaces_cm[k + 1]
        overlap = np.minimum(volume_end, bottom) - np.maximum(volume_start, top)
        weights[k] = np.maximum(overlap, 0) / volume
    missing = weights.sum(axis=0) < 0.5
    if np.any(missing):
        weights[0, missing & (x <= layer_info.interfaces_cm[0])] = 1
        weights[n - 1, missing & (x >= layer_info.interfaces_cm[-1])] = 1
    weights = weights / weights.sum(axis=0)
    return Struct(weights=weights, fixed_charge=layer_info.net_doping @ weights)
