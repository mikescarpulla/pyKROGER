"""
Choosing a solver, and chaining runs
====================================

``pykroger.solvers.solve(name, conditions, defects, rxns, start=...)`` runs
a problem by its solver name.  Each name runs an existing engine, so the
result is exactly what the engine gives when called directly:

=========  ====================  ============================================
Name       Engine                Problem
=========  ====================  ============================================
``0D.EQ``  ``EQ``                defect equilibrium (``T_equilibrium``)
``0D.SS``  ``qfl_steady_state``  chargestates at fixed quasi-Fermi levels
``0D.TR``  ``DK``                0D kinetics, one temperature, constant drive
``0D.TD``  ``DK`` or ``SQ``      0D kinetics with a temperature history,
                                 timed generation or light
``1D.EQ``  (not built yet)       the wafer in equilibrium
``1D.SS``  ``D3RP1D_TD``         the wafer's steady state under the drive at
                                 t = 0 (``conditions.steady_state``)
``1D.TR``  ``D3RP1D`` or         a wafer under constant drive (an anneal, or
           ``D3RP1D_TD``         constant bias and light)
``1D.TD``  ``D3RP1D_TD``         bias, light or generation that change in time
=========  ====================  ============================================

``solver_choice(conditions)`` reads the conditions and names the solver that
fits them; ``solve`` checks the name you give against the conditions and
stops with an explanation when they do not fit.  With ``name = 'auto'`` it
uses the choice.
"""

import contextlib
import copy
import io

import matplotlib.pyplot as plt
import numpy as np

from pykroger.d3rp import hypothetical_ab
from pykroger.solvers import NOT_BUILT, solve, solver_choice
from pykroger.struct import Struct


def quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


# %%
# What ``solver_choice`` reads
# ----------------------------
#
# Only the fields that each engine needs decide the choice.  These sketches
# hold just those fields.

sketches = {
    'equilibrium': Struct(T_equilibrium=[1273.0]),
    'quasi-Fermi levels': Struct(qfl_T=300),
    'DK at one temperature': Struct(DK_time=[0, 100], T_anneal=300),
    'DK while cooling': Struct(DK_time=[0, 100], T_anneal=[1273, 300], T_anneal_times_s=[0, 100]),
    'SQ cooling history': Struct(SQ_time=[0, 100], SQ_T=[1273, 300]),
    'wafer anneal': Struct(T_anneal=1273, t_out=[1, 10]),
    'device at a constant bias': Struct(T_anneal=300, t_out=[1], bias_times_s=[0], bias_voltages_V=[1.0]),
    'device bias sweep': Struct(T_anneal=300, t_out=[1], bias_times_s=[0, 1], bias_voltages_V=[0.0, 1.0]),
    'device steady state': Struct(T_anneal=300, t_out=[1], bias_times_s=[0], bias_voltages_V=[1.0],
                                  steady_state=True),
}
for label, sketch in sketches.items():
    choice = solver_choice(sketch)
    print(f'{label:28s} -> {choice.name}: {choice.reason}')
print(f'not built yet: {", ".join(NOT_BUILT)}')

# %%
# A chain on a device: anneal, bias step, steady state
# ----------------------------------------------------
#
# The made-up AB semiconductor of ``pykroger.d3rp.hypothetical_ab``: 10 um,
# p-type (1e16 cm\ :sup:`-3` acceptors, 0.9e16 mobile donors :math:`M_i^+`),
# the front face pinned at midgap (a Schottky contact for holes), an ohmic
# back face that holds :math:`M_i` at its bulk value.
#
# 1. **1D.TR**: the wafer floats at 300 K until the donors have drifted out
#    of the depletion region of the front contact (to 1e4 s).
# 2. **1D.TD**: from that state, 1 V of reverse bias is switched on in 1 us
#    and held; the current first rises, to about 3e-2 A/cm2, then falls to
#    about 2e-10 A/cm2 by 1e4 s as the donors settle.
# 3. **1D.SS**: the steady state at 1 V found directly from the state of
#    step 1, without the transient.  It must be where step 2 ends.

conditions, defects, rxns = quiet(hypothetical_ab.setup)
conditions.t_out = np.logspace(-12, 4, 33)
annealed = quiet(solve, '1D.TR', conditions, defects, rxns)

step = copy.deepcopy(conditions)
step.bias_times_s = [0, 1e-6, 1e4]
step.bias_voltages_V = [0, 1.0, 1.0]
step.bias_series_resistance_ohm = 0.0
step.device_area_cm2 = 1.0
step.t_out = np.logspace(-9, 4, 27)
transient = quiet(solve, '1D.TD', step, defects, rxns, start=annealed, accept_warnings=True)

held = copy.deepcopy(step)
held.bias_times_s = [0.0]
held.bias_voltages_V = [1.0]
held.steady_state = True
held.t_out = [1e-9]
steady = quiet(solve, '1D.SS', held, defects, rxns, start=annealed, accept_warnings=True)

names = list(transient.names)
end, direct = transient.prof[-1], steady.prof[-1]
worst = 0.0
for i in range(len(names)):
    shown = direct.C[:, i] > 1e4
    if shown.any():
        worst = max(worst, np.max(np.abs(end.C[shown, i] / direct.C[shown, i] - 1)))
print(f'end of the 1D.TD run vs 1D.SS: largest relative difference {worst:.1e} (species above 1e4 cm^-3)')

i_M = names.index('M_{i}^{+1}')
fig, (profiles, current) = plt.subplots(1, 2, figsize=(10, 4))
profiles.semilogy(annealed.prof[-1].x_um, annealed.prof[-1].C[:, i_M], label='1D.TR: floating, 1e4 s')
profiles.semilogy(end.x_um, end.C[:, i_M], label='1D.TD: 1 V, 1e4 s')
profiles.semilogy(direct.x_um, direct.C[:, i_M], 'k:', label='1D.SS: 1 V')
profiles.set_xlim(0, 2)
profiles.set_ylim(1e8, 2e16)
profiles.set_xlabel('Depth (um)')
profiles.set_ylabel('$M_i^+$ (cm$^{-3}$)')
profiles.legend(fontsize=8)
profiles.grid(True, which='major', alpha=0.4)
current.loglog(transient.currents.t[1:], np.abs(transient.currents.J_total[1:]))
current.axhline(abs(steady.currents.J_total[-1]), color='k', linestyle=':', label='1D.SS')
current.set_xlabel('Time after the bias step (s)')
current.set_ylabel('|J| (A cm$^{-2}$)')
current.legend()
current.grid(True, which='major', alpha=0.4)
fig.tight_layout()

# %%
# How a chain passes state
# ------------------------
#
# ``start=`` hands a whole result to the next run: its last profile of
# every species and, for a device, its contact voltage and any interface
# states.  Each run reads its own ``conditions``, so the drive, the times
# and the temperature are set fresh for each step.  Chains in 0D work the
# same way through ``DK_init = 'user'`` and ``DK_init_c`` (the
# concentrations a previous run ended with); the Sn-vacancy example among
# the quenching examples does this.
