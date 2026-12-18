r"""
Material files, a heterojunction and the results record
=======================================================

Each layer of a 1D wafer can name a material instead of holding material
values (``pykroger.d3rp.material_files``; MATLAB ``D3RP_material_*.m``).
A material file is plain JSON (format ``KROGER material 1``) with the band
fields (``EgRef``, ``EvRef``, ``NcRef``, ``NvRef`` at ``TRef``, the
temperature dependence, ``electron_affinity_eV``, ``eps_r``), the carrier,
lattice and site fields, a description and its sources.  It names no
database: the layers do.  A layer holds only what is its own: its name,
thickness, mesh, doping, ``material`` and, if it needs them, its own
databases.

The band offset between two layers comes only from the two materials: the
conduction band steps by the difference of their electron affinities and
the valence band by that plus the difference of their gaps, both taken at
the run temperature.  There is no band-offset input, so the offset cannot
disagree with the materials.  Interface dipoles, when an interface file
defines them, add to this (see "Interface files: one pair of materials, two
orientations").

The materials are kept in memory as ordinary structures, keyed by their
names.  A sweep changes a value in memory and runs again under the same
name; ``save_material(path, material)`` writes a changed material as a new
file and refuses to overwrite one unless ``overwrite=True``.

``run_problem_results`` runs a problem and returns one record holding
complete copies of the problem, every material the layers used, the defect
and reaction databases, and every run with its conditions; given a file
name it saves the record as JSON too.  ``load_results`` reads it back, and
the run can be repeated from the record alone.

Here a hypothetical p-n heterojunction: a p layer of the AB material and an
n layer of "AB-wide", whose gap is 0.3 eV wider and electron affinity 0.1
eV smaller (placeholder values for illustration, not a real material).
"""

import contextlib
import copy
import io
import os
import tempfile

import matplotlib.pyplot as plt
import numpy as np

from pykroger.d3rp import hypothetical_ab
from pykroger.d3rp.material_files import MATERIAL_FIELDS, load_material, material_from_conditions, save_material
from pykroger.d3rp.problem import load_results, problem_from_conditions, run_problem_results
from pykroger.io import save_defects, save_rxns
from pykroger.struct import Struct


def quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


# %%
# Two materials
# -------------
# The AB set-up gives the first material; the second is a copy with a
# wider gap and a smaller electron affinity, saved under its own name.

parameters = hypothetical_ab.default_parameters()
parameters.acceptor_total_cm3 = 1e5
parameters.donor_total_cm3 = 1e5
parameters.donor_mobility_cm2_Vs = 0.0
parameters.right_donor_concentration_cm3 = 1e5
conditions, defects, rxns = quiet(hypothetical_ab.setup, parameters)
conditions.electron_affinity_eV = 4.0
conditions.EFs_ref = ['bulk', 'bulk']
conditions.mesh_hmax_um = 0.02
ab = material_from_conditions(conditions, 'AB', 'hypothetical AB (placeholder values)')
wide = copy.deepcopy(ab)
wide.name = 'AB-wide'
wide.description = 'hypothetical AB with a wider gap (placeholder values)'
wide.EgRef = ab.EgRef + 0.3
wide.electron_affinity_eV = ab.electron_affinity_eV - 0.1

folder = tempfile.mkdtemp()
save_material(os.path.join(folder, 'AB.json'), ab)
save_material(os.path.join(folder, 'AB-wide.json'), wide)
try:
    save_material(os.path.join(folder, 'AB.json'), ab)
except FileExistsError as error:
    print('not overwritten:', error)
print(load_material(os.path.join(folder, 'AB-wide.json')).EgRef)

# %%
# Layers that name materials, and the problem
# -------------------------------------------
# The material fields leave the conditions; each layer names its material
# and the problem names the material files.

for field in MATERIAL_FIELDS:
    conditions.pop(field, None)
for field in ('thickness_um', 't_out', 'bias_times_s', 'bias_voltages_V'):
    conditions.pop(field, None)
conditions.layers = [dict(name='p', thickness_um=1.0, acceptor_density_cm3=1e17, material='AB'),
                     dict(name='n', thickness_um=2.0, donor_density_cm3=1e16, material='AB-wide')]
quiet(save_defects, os.path.join(folder, 'defects.json'), defects)
quiet(save_rxns, os.path.join(folder, 'rxns.json'), rxns)
stage = Struct(name='steady', output_times_s=[1e-9, 1e-6], bias_times_s=[0.0], bias_voltages_V=[0.0],
               steady_state=True, bias_series_resistance_ohm=0.0)
problem = problem_from_conditions(conditions, [stage], 'defects.json', 'rxns.json', 'AB/AB-wide junction',
                                  material_files={'AB': 'AB.json', 'AB-wide': 'AB-wide.json'})

# %%
# The run and its record
# ----------------------

record_file = os.path.join(folder, 'results.json')
record = quiet(run_problem_results, problem, folder, record_file, accept_warnings=True)
print(record.format, '| materials in the record:', sorted(record.materials))
profile = record.runs[0].result.prof[-1]
z_um = np.asarray(profile.x_um)
p_side = z_um <= 1.0
step = (profile.EC + profile.psi)[~p_side][0] - (profile.EC + profile.psi)[p_side][-1]
print(f'conduction-band step without the potential: {step:+.3f} eV (AB-wide has a 0.1 eV smaller affinity)')

# %%
# A sweep in memory
# -----------------
# The affinity of AB-wide changes in memory, under the same name, and the
# problem runs again with the materials passed in.  The record of the
# first run keeps its own copy.

materials = {'AB': ab, 'AB-wide': wide}
sweep = {}
for chi in (3.8, 3.9, 4.0):
    wide.electron_affinity_eV = chi
    run = quiet(run_problem_results, problem, folder, accept_warnings=True, materials=materials)
    sweep[chi] = run.runs[0].result
print('AB-wide affinity in the record:', record.materials['AB-wide'].electron_affinity_eV)

# %%
# Repeating the run from the saved record alone
loaded = load_results(record_file)
again = quiet(run_problem_results, loaded.problem, folder, accept_warnings=True, materials=loaded.materials,
              defects=loaded.defect_database, rxns=loaded.reaction_database)
print('repeated run differs by', float(np.max(np.abs(again.runs[0].result.prof[-1].psi - profile.psi))), 'V')

fig, ax = plt.subplots(figsize=(6.4, 4.2))
for k, (chi, result) in enumerate(sweep.items()):
    last = result.prof[-1]
    z = np.asarray(last.x_um)
    ax.plot(z, last.EC, color=f'C{k}', label=fr'$\chi$ = {chi} eV')
    ax.plot(z, last.EV, color=f'C{k}')
ax.axvline(1.0, color='0.6', lw=0.8, ls=':')
ax.set_xlabel('depth (µm)')
ax.set_ylabel('energy (eV)')
ax.set_title('AB (p) / AB-wide (n): affinity of AB-wide swept in memory')
ax.legend(frameon=False)
fig.tight_layout()
plt.show()
