r"""
A smooth exit for the tunneled electrons
========================================

With ``schottky_tunneling_feedback`` the electrons that tunnel through a
Schottky barrier at energy :math:`E` are added to the solution at their
exit point :math:`x_t(E)`, the deepest point where the barrier falls below
:math:`E`.  When a second hump of the barrier deeper in (for example a
pile of mobile charge near the contact) rises through :math:`E`, that
point jumps from the first hump to the second.  The source term jumps with
it, and the Newton iteration of a run can cycle between the two sides of
the jump until the time step collapses.

``schottky_tunneling_exit_spread`` :math:`= \tau` (off by default) lets
the electrons of each energy bin leave from every forbidden sub-point
:math:`t` of the barrier, with the share

.. math::

    w_t = \frac{e^{-R_t/\tau}\left(1 - e^{-\theta_t/\tau}\right)}{1 - e^{-\Theta/\tau}},

where :math:`\theta_t = 2\kappa_t\,\Delta x_t` is the sub-point's part of
the WKB exponent, :math:`R_t` the exponent still ahead of it (deeper in)
and :math:`\Theta = -\ln P` the whole exponent.  The shares add to one,
nearly all of them sit at the deepest turning point once the exponent
beyond the other sub-points is a few :math:`\tau`, and each share sees
:math:`E_{Fn}` at its own exit.  A sub-point leaves at the turning point
when the next one is allowed and at the next sub-point otherwise, so every
share and exit point moves continuously with the barrier.
:math:`\tau \to 0` gives the deepest exit back.

Here a triangular barrier at 4 MV/cm with a bump at 3 nm and a second hump
of height :math:`h` at 12 nm.  As :math:`h` rises, the mean depth at which
the electrons appear moves in jumps with the deepest exit, one jump each
time the exit of an energy bin moves from the first hump to the second.
With :math:`\tau = 1` it moves smoothly, and it stays nearer the first
hump: where the second hump's exponent is below :math:`\tau`, the
electrons that leave the first hump pass it almost freely.  The current
through the barrier is nearly the same either way (it changes only through
the backflow at the exits).
"""

import matplotlib.pyplot as plt
import numpy as np

from pykroger.d3rp.schottky_tunneling import tunneling_floor_eV, tunneling_source
from pykroger.struct import Struct

T = 300.0
x_nm = np.concatenate([np.arange(0, 20) * 0.1, 2 * 1.15 ** np.arange(0, 40)])
x_nm = x_nm[x_nm < 400]
EFn = -0.3 + 0.25 * np.exp(-x_nm / 5)     # E_Fn - E_F(metal), rising toward the contact


def barrier(height):
    return (np.maximum(1.0 - 4e6 * x_nm * 1e-7, -0.05) + 0.1 * np.exp(-((x_nm - 3) / 1.5) ** 2)
            + height * np.exp(-((x_nm - 12) / 2.0) ** 2))


deepest = Struct(schottky_tunneling_mass=0.3, schottky_ifl_eps_r=10.0, schottky_richardson_A_cm2K2=36.0)
smooth = Struct(**dict(deepest.items()), schottky_tunneling_exit_spread=1.0)
floor = tunneling_floor_eV(x_nm, barrier(0.25), EFn, T, deepest)

# %%
# The mean exit depth and the current as the second hump rises
# ------------------------------------------------------------

heights = np.linspace(0.05, 0.15, 201)
mean_exit = {'deepest exit': [], r'$\tau$ = 1': []}
current = {'deepest exit': [], r'$\tau$ = 1': []}
for label, conditions in (('deepest exit', deepest), (r'$\tau$ = 1', smooth)):
    for height in heights:
        source = tunneling_source(x_nm, barrier(height), EFn, T, conditions, floor, False)
        generation = source.generation
        mean_exit[label].append((generation * x_nm[:source.num_nodes]).sum() / generation.sum())
        current[label].append(source.J_net_A_cm2)

fig, (top, bottom) = plt.subplots(2, 1, figsize=(6.4, 6.0), sharex=True)
for label, style in (('deepest exit', '-'), (r'$\tau$ = 1', '--')):
    top.plot(heights, mean_exit[label], style, label=label)
    bottom.plot(heights, current[label], style, label=label)
top.set_ylabel('mean exit depth (nm)')
top.legend(frameon=False)
bottom.set_xlabel('height of the second hump (eV)')
bottom.set_ylabel(r'net tunneling current (A cm$^{-2}$)')
fig.tight_layout()
plt.show()

# %%
# Where the electrons appear
# --------------------------
# The deepest exit puts each bin's electrons at one point, at the first hump
# or beyond the second; the spread puts them on both humps' far sides.

fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.4), sharey=True)
for axis, height in zip(axes, (0.0925, 0.0928)):
    for label, conditions, style in (('deepest exit', deepest, '-'), (r'$\tau$ = 1', smooth, '--')):
        source = tunneling_source(x_nm, barrier(height), EFn, T, conditions, floor, False)
        axis.semilogy(x_nm[:source.num_nodes], np.maximum(source.generation, 1e10), style, label=label)
    axis.set_xlim(0, 30)
    axis.set_title(f'h = {height} eV')
    axis.set_xlabel('depth (nm)')
axes[0].set_ylabel(r'generation (cm$^{-2}$ s$^{-1}$ per node)')
axes[0].legend(frameon=False)
fig.tight_layout()
plt.show()
