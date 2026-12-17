r"""
Self-heating of a forward-biased diode
======================================

A device that carries current warms up, and a warmer Schottky diode
carries more current.  With ``self_heating_flag = 'On'`` in a stage of a
problem (off by default; ``pykroger.d3rp.self_heating``) the wafer has one
uniform temperature :math:`T_w` from the heat balance with its heat sink,

.. math::

    C \frac{dT_w}{dt} = A J V + P_\mathrm{other} - \frac{T_w - T_\mathrm{sink}}{R_\mathrm{th}},

with the stage fields ``self_heating_thermal_resistance_K_W``
(:math:`R_\mathrm{th}`, K/W), ``self_heating_heat_capacity_J_K``
(:math:`C`, J/K) and optionally ``self_heating_power_W`` (other heat,
such as an ion beam, one value or a table with
``self_heating_power_times_s``) and ``self_heating_dT_max_K`` (default 1
K).  :math:`A J V` is the electrical power delivered to the device
(``device_area_cm2`` times the total current density times the voltage
across the device), all of it counted as heat; :math:`T_\mathrm{sink}` is
the stage's temperature (its ``T_anneal`` table, or ``T_anneal``).

``run_problem`` runs the stage as short pieces, each a ``D3RP1D_TD`` run at
one temperature, and updates :math:`T_w` between them, outside the Newton
iteration: each piece is long enough for :math:`T_w` to change by about
``self_heating_dT_max_K``, the heat balance is integrated exactly over it,
and a piece that changed by more than 1.5 times that is run again at half
the length.  Every piece's result holds ``result.self_heating``, and
``self_heating_history`` gathers them.

Here the AB wafer with a 1 eV Schottky barrier at 0.5 V forward bias
(the voltage is negative on this contact), 1 cm\ :sup:`2`, with
:math:`R_\mathrm{th}` = 100 K/W and :math:`C` = 1e-6 J/K, so
:math:`R_\mathrm{th}C` = 0.1 ms.  The wafer settles where the heat that
leaves through :math:`R_\mathrm{th}` equals the electrical power at that
temperature, :math:`T_w = T_\mathrm{sink} + R_\mathrm{th} A J V`.  With
:math:`R_\mathrm{th}` = 1000 K/W the same diode was still warming, faster
and faster, 37 K above the sink after 10 :math:`R_\mathrm{th}C`: the
current grows with temperature faster than the heat can leave (thermal
runaway).
"""

import contextlib
import io
import os
import tempfile

import matplotlib.pyplot as plt
import numpy as np

from pykroger.d3rp import hypothetical_ab
from pykroger.d3rp.problem import SECTIONS, problem_from_conditions, run_problem
from pykroger.d3rp.self_heating import self_heating_history
from pykroger.io import save_defects, save_rxns
from pykroger.struct import Struct


def quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


# %%
# The wafer and the problem
# -------------------------
# The databases go to files, which the problem names; the stage holds the
# bias table and the self-heating fields.

conditions, defects, rxns = quiet(hypothetical_ab.setup)
conditions.EFs_ref = ['Ec', 'bulk']
conditions.EFs_left_eV = 1.0
conditions.schottky_tunneling_mass = 0.3
conditions.schottky_ifl_eps_r = 10.0
conditions.schottky_richardson_A_cm2K2 = 41.0
conditions.mesh_h0_nm = 0.2
conditions.device_area_cm2 = 1.0
T_sink = float(conditions.T_anneal)
for field in list(conditions.keys()):
    if (field in SECTIONS.stage and field not in SECTIONS.material) or field == 't_out':
        conditions.pop(field)

folder = tempfile.mkdtemp()
quiet(save_defects, os.path.join(folder, 'ab_defects.json'), defects)
quiet(save_rxns, os.path.join(folder, 'ab_rxns.json'), rxns)
end_s = 1e-3
stage = Struct(name='forward', output_times_s=[1e-5, 1e-4, end_s], bias_times_s=[0.0, 1e-9, end_s],
               bias_voltages_V=[0.0, -0.5, -0.5], bias_series_resistance_ohm=0.0,
               self_heating_flag='On', self_heating_thermal_resistance_K_W=100.0,
               self_heating_heat_capacity_J_K=1e-6)
problem = problem_from_conditions(conditions, [stage], 'ab_defects.json', 'ab_rxns.json', 'AB self-heating')
results = quiet(run_problem, problem, folder, accept_warnings=True)[0]
history = self_heating_history(results)

# %%
# The same stage without self-heating, at the sink temperature
plain = Struct(stage, name='plain', self_heating_flag='Off')
plain_problem = problem_from_conditions(conditions, [plain], 'ab_defects.json', 'ab_rxns.json', 'AB at T_sink')
fixed = quiet(run_problem, plain_problem, folder, accept_warnings=True)[0][-1]
J_fixed = -float(np.ravel(fixed.currents.J_total)[-1])

# %%
# The wafer temperature and the power
# -----------------------------------

J_end = -float(np.ravel(results[-1].currents.J_total)[-1])
print(f'{len(results)} pieces; the wafer ends {history.T_K[-1] - T_sink:.4f} K above the sink')
print(f'T_sink + R_th A J V = {100.0 * J_end * 0.5:.4f} K above the sink')
print(f'J at the end: {J_end:.4e} A/cm2 with self-heating, {J_fixed:.4e} A/cm2 at T_sink '
      f'({100 * (J_end / J_fixed - 1):.1f} % more)')

fig, (top, bottom) = plt.subplots(2, 1, figsize=(6.4, 6.0), sharex=True)
top.semilogx(history.t_s[1:], history.T_K[1:] - T_sink, 'o-', ms=3, color='C3', label='wafer, end of each piece')
top.axhline(100.0 * J_end * 0.5, color='k', ls='--', lw=1, label=r'$R_{th}AJV$ at the end')
top.set_ylabel(r'$T_w - T_{sink}$ (K)')
top.legend(frameon=False)
middle = 0.5 * (history.t_from_s + history.t_to_s)
bottom.semilogx(middle[3:], history.electrical_power_W[3:] * 1e3, 'o-', ms=3, label='mean over each piece')
bottom.axhline(J_fixed * 0.5 * 1e3, color='0.5', ls=':', label='at the sink temperature')
bottom.set_xlabel('time (s)')
bottom.set_ylabel('electrical power (mW)')
bottom.legend(frameon=False)
fig.tight_layout()
plt.show()
