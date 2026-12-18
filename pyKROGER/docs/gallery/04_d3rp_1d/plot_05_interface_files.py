r"""
Interface files: one pair of materials, two orientations
========================================================

An interface file (``pykroger.d3rp.interface_files``; MATLAB
``D3RP_interface_*.m``) describes one specific interface: the materials on
either side, its orientation and termination, its fixed dipoles, its
electronic states, and how carriers cross it.  The same two materials with
another orientation are another interface, with a file of its own.

There is no band offset field.  The band offset is the difference of the
electron affinities of the two materials plus the step of the interface's
fixed dipoles.  The number of dipoles per area and the length of each are
separate inputs (one dipole is one positive and one negative charge), and
the step is

.. math:: \Delta V = \frac{N\,q\,q_e\,d}{\varepsilon_0\,\varepsilon_r},

with electrons on the side of the positive charges lower in energy by
:math:`q\Delta V`.  Two orientations of one pair differ through their
dipoles.  The running offset also moves with the charge of the interface
states, which the solver computes.

A wafer places interfaces with ``conditions.layer_interfaces``: each entry
names an interface and its location, ``'left'``, ``'right'`` or a pair of
neighbouring layer names.  Before a run the materials of every interface are
checked against those of the layers on either side.  Between two layers the
default transport is thermionic emission of the band carriers over the band
step; ``transport = {'model': 'drift_diffusion'}`` turns it off.

Here the hypothetical p-n heterojunction of the material-files example
(AB / AB-wide, placeholder values, not real materials) with two made-up
interfaces: "(001)", whose dipoles have their positive ends toward the n
side, and "(100)", with twice as many dipoles pointing the other way.
"""

import contextlib
import copy
import io
import os
import tempfile

import matplotlib.pyplot as plt
import numpy as np

from pykroger.d3rp import hypothetical_ab
from pykroger.d3rp.interface_files import interface_conditions, load_interface, save_interface
from pykroger.d3rp.material_files import MATERIAL_FIELDS, material_from_conditions
from pykroger import D3RP1D_TD
from pykroger.struct import Struct


def quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


# %%
# The materials and the wafer
# ---------------------------

parameters = hypothetical_ab.default_parameters()
parameters.acceptor_total_cm3 = 1e5
parameters.donor_total_cm3 = 1e5
parameters.donor_mobility_cm2_Vs = 0.0
parameters.right_donor_concentration_cm3 = 1e5
conditions, defects, rxns = quiet(hypothetical_ab.setup, parameters)
conditions.electron_affinity_eV = 4.0
conditions.EFs_ref = ['bulk', 'bulk']
conditions.mesh_hmax_um = 0.02
conditions.steady_state = True
conditions.t_out = [1e-9, 1e-6]
conditions.bias_times_s = [0.0]
conditions.bias_voltages_V = [0.0]
conditions.bias_series_resistance_ohm = 0.0
conditions.device_area_cm2 = 1.0
ab = material_from_conditions(conditions, 'AB', 'hypothetical AB (placeholder values)')
wide = copy.deepcopy(ab)
wide.name = 'AB-wide'
wide.EgRef = ab.EgRef + 0.3
wide.electron_affinity_eV = ab.electron_affinity_eV - 0.1
materials = {'AB': ab, 'AB-wide': wide}
for field in MATERIAL_FIELDS:
    conditions.pop(field, None)
conditions.pop('thickness_um', None)
conditions.layers = [dict(name='p', thickness_um=1.0, acceptor_density_cm3=1e17, material='AB'),
                     dict(name='n', thickness_um=2.0, donor_density_cm3=1e16, material='AB-wide')]

# %%
# Two interface files for the same pair of materials
# --------------------------------------------------

along_001 = Struct(name='AB/AB-wide (001)', description='made-up interface for this example', orientation='(001)',
                   termination='A-terminated', materials=['AB', 'AB-wide'],
                   dipoles=[Struct(name='bond dipoles', count_cm2=1e13, separation_nm=0.2, eps_r=5.0)])
along_100 = Struct(name='AB/AB-wide (100)', description='made-up interface for this example', orientation='(100)',
                   termination='mixed', materials=['AB', 'AB-wide'],
                   dipoles=[Struct(name='bond dipoles', count_cm2=2e13, separation_nm=-0.2, eps_r=5.0)])
folder = tempfile.mkdtemp()
for interface in (along_001, along_100):
    save_interface(os.path.join(folder, interface.orientation.strip('()') + '.json'), interface)
interfaces = [load_interface(os.path.join(folder, '001.json')), load_interface(os.path.join(folder, '100.json'))]
q, eps0 = conditions.q, conditions.eps0
for interface in interfaces:
    dipole = interface.dipoles[0]
    step = dipole.count_cm2 * q * dipole.separation_nm * 1e-7 / (eps0 * dipole.eps_r)
    print(f'{interface.name}: {dipole.count_cm2:.0e} dipoles per cm2 of {dipole.separation_nm:+.1f} nm, '
          f'step {step:+.3f} eV')

# %%
# The runs
# --------
# Without an interface the conduction band steps up by the 0.1 eV
# difference of affinities from AB to AB-wide; each interface adds its
# dipole step.

results = {'no interface file': quiet(D3RP1D_TD, interface_conditions(conditions, materials, []), defects, rxns)}
for interface in interfaces:
    placed = copy.deepcopy(conditions)
    placed.layer_interfaces = [Struct(interface=interface.name, location=['p', 'n'])]
    run = interface_conditions(placed, materials, interfaces)
    offset = float(run.electron_affinity_eV) - run.layers[0].electron_affinity_eV
    print(f'{interface.orientation}: conduction band offset from p to n {-offset:+.3f} eV')
    results[interface.orientation] = quiet(D3RP1D_TD, run, defects, rxns)

# %%
# The materials are checked: an interface of other materials is refused
try:
    wrong = copy.deepcopy(conditions)
    wrong.layer_interfaces = [Struct(interface='AB/XY', location=['p', 'n'])]
    interface_conditions(wrong, materials, [Struct(name='AB/XY', materials=['AB', 'XY'])])
except ValueError as error:
    print('refused:', error)

fig, ax = plt.subplots(figsize=(6.4, 4.2))
for k, (label, result) in enumerate(results.items()):
    last = result.prof[-1]
    z = np.asarray(last.x_um)
    window = (z > 0.6) & (z < 1.6)
    ax.plot(z[window], last.EC[window], color=f'C{k}', label=label)
    ax.plot(z[window], last.EV[window], color=f'C{k}')
ax.axvline(1.0, color='0.6', lw=0.8, ls=':')
ax.set_xlabel('depth (µm)')
ax.set_ylabel('energy (eV)')
ax.set_title('AB (p) / AB-wide (n): two orientations, two offsets')
ax.legend(frameon=False)
fig.tight_layout()
plt.show()
