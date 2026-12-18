r"""
A defect database for each layer
================================

Each layer of a 1D wafer may name its own defect database and reaction
database (``pykroger.d3rp.layer_databases``; MATLAB
``D3RP_layer_database_*.m``), as a heterostructure needs: a defect can
have another level in the other material, or not exist there at all.  A
layer names its databases with ``defect_database`` and
``reaction_database`` (a material file names none, so one material can
be run with different databases); a layer that names none uses the
problem's.  The run takes one set of the databases,
``layer_database_set``, in place of the defect and reaction databases.

The species are the union by name over the layers' databases.  A level
that differs between two layers enters the position-dependent shifts, as a
band offset does, so each layer keeps detailed balance with its own values;
a species a layer's database leaves out is held at zero there and does not
cross into it.

Here the hypothetical AB wafer, two layers of 1 um each, at zero bias:

* the same database in both layers,
* a back layer whose database puts the acceptor 0.2 eV deeper,
* a back layer whose database has no donor.

The values are placeholders for illustration, not a real material.
"""

import contextlib
import copy
import io
import os
import tempfile
import warnings

import matplotlib.pyplot as plt
import numpy as np

from pykroger import D3RP1D_TD
from pykroger.d3rp import hypothetical_ab
from pykroger.d3rp.layer_databases import layer_database_set
from pykroger.defects_db import defects_db_select
from pykroger.io import load_rxns, save_rxns


def quiet(function, *args, **kwargs):
    # the reactions of the donor are left out of the layer whose database has
    # no donor: the warnings that say so are expected here
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        return function(*args, **kwargs)


# %%
# The wafer and its databases
# ---------------------------
# The AB wafer with an immobile donor, two layers, a steady state at zero
# bias.  The reaction database goes into the set as stored in its file
# (each layer's run loads it against the defects it has).

parameters = hypothetical_ab.default_parameters()
parameters.donor_mobility_cm2_Vs = 0.0
conditions, defects, rxns = quiet(hypothetical_ab.setup, parameters)
del conditions['thickness_um']
conditions.EFs_ref = ['bulk', 'bulk']
conditions.carrier_vsat_cm_s = [np.nan, np.nan]
conditions.carrier_vsat_beta = [np.nan, np.nan]
conditions.bias_series_resistance_ohm = 0.0
conditions.device_area_cm2 = 1.0
conditions.steady_state = True
conditions.mesh_hmax_um = 0.02
conditions.bias_times_s = [0.0]
conditions.bias_voltages_V = [0.0]
conditions.t_out = [1e-9, 1e-6]
conditions.layers = [dict(name='front', thickness_um=1.0), dict(name='back', thickness_um=1.0)]
folder = tempfile.mkdtemp()
quiet(save_rxns, os.path.join(folder, 'rxns.json'), rxns)
raw_rxns = load_rxns(os.path.join(folder, 'rxns.json'))

deeper = copy.deepcopy(defects)
deeper.cs_Eform = np.asarray(deeper.cs_Eform, dtype=float).copy()
deeper.cs_Eform[list(deeper.cs_names).index('X_{B}^{-1}')] += 0.2
without_donor = defects_db_select(defects, ['X_{B}'])

cases = {'same database': ('', defects), 'acceptor 0.2 eV deeper in the back layer': ('deeper', deeper),
         'no donor in the back layer': ('no donor', without_donor)}
results = {}
for label, (name, database) in cases.items():
    named = copy.deepcopy(conditions)
    named.layers[1]['defect_database'] = name
    databases = layer_database_set({'': defects, name: database} if name else {'': defects}, {'': raw_rxns})
    results[label] = quiet(D3RP1D_TD, named, databases, databases)

# %%
# The profiles
# ------------
# The deeper acceptor ionizes less in the back layer, and the potential
# steps to its new bulk Fermi level across the layer boundary; without a
# donor, the back layer holds none, and its acceptors set the Fermi level.

fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
for label, result in results.items():
    profile = result.prof[-1]
    x = np.asarray(profile.x_um)
    names = list(result.names)
    axes[0].plot(x, profile.psi, label=label)
    axes[1].semilogy(x, profile.C[:, names.index('X_{B}^{-1}')], label=label)
    axes[2].semilogy(x, np.maximum(profile.C[:, names.index('M_{i}^{+1}')], 1e10), label=label)
axes[0].set_ylabel('potential (V)')
axes[1].set_ylabel('ionized acceptor X$_B^-$ (cm$^{-3}$)')
axes[2].set_ylabel('ionized donor M$_i^+$ (cm$^{-3}$)')
for axis in axes:
    axis.set_xlabel('depth (um)')
    axis.axvline(1.0, color='0.7', lw=0.8)
axes[0].legend(fontsize=8)
plt.show()

# %%
# The union of the species
# ------------------------
# The species of a run are the union over the layers: here the back layer's
# database (the reference) first, then the donor, which only the front
# layer's database has.

from pykroger.d3rp.layer_databases import resolve_layer_databases

named = copy.deepcopy(conditions)
named.layers[1]['defect_database'] = 'no donor'
databases = layer_database_set({'': defects, 'no donor': without_donor}, {'': raw_rxns})
union, union_rxns, info = quiet(resolve_layer_databases, named, databases, databases)
print('species:', list(union.cs_names))
print('reactions:', list(union_rxns.rxn_names))
