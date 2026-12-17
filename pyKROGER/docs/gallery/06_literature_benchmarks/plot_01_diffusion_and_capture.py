"""
Diffusion from a surface and diffusion-limited capture
======================================================

**1. Diffusion from a fixed surface concentration.**  A species that
enters a semi-infinite solid through a face held at concentration
:math:`c_s` has the profile

.. math::

    c(x, t) = c_s\\,\\mathrm{erfc}\\left(\\frac{x}{2\\sqrt{Dt}}\\right)

(J. Crank, *The Mathematics of Diffusion*, 2nd ed., Oxford University
Press (1975), ISBN 978-0-19-853411-2, ch. 3).  D3RP solves drift and
diffusion of every chargestate with Poisson's equation, so this checks the
transport, the surface condition and the time integration together.  The
mobile donor :math:`M_i` of the made-up AB semiconductor diffuses in from
the back face of a 50 um n-type wafer (1e17 cm\\ :sup:`-3` donors), where it
is held at 1e14 cm\\ :sup:`-3`.  At that low level it does not change the
electric field, so its two chargestates, which share one diffusivity,
move together as one species with :math:`D = \\mu kT/q`.

**2. Diffusion-limited capture between charged defects.**  Two defects
that react whenever they come within a capture radius :math:`r_c` do so
at the rate constant :math:`k = 4\\pi r_c (D_A + D_B)` (Smoluchowski);
when they are charged, the Coulomb force changes the effective radius to

.. math::

    r_{eff} = \\frac{r_O}{\\exp(r_O/r_c) - 1}, \\qquad
    r_O = \\frac{q_A q_B e^2}{4\\pi\\varepsilon_0\\varepsilon_r kT}

(Debye, Trans. Electrochem. Soc. 82, 265 (1942),
https://doi.org/10.1149/1.3071413).  KROGER uses this for every
``diffusion`` reaction with ``coulomb_flag`` on.  Frodason et al. fitted
the capture of :math:`V_{Ga}^{3-}` by :math:`Sn_{Ga}^{+}` in
:math:`\\beta`-Ga\\ :sub:`2`\\ O\\ :sub:`3` to their Sn diffusion profiles
and found effective radii of 28-32 Angstrom at 1050-1250 C (APL Mater.
11, 041121 (2023), https://doi.org/10.1063/5.0142671).  The database
has no fitted radius: it uses :math:`r_c` = 5 Angstrom with
:math:`\\varepsilon_r` = 10 and the Debye factor.
"""

import contextlib
import io

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import erfc

from pykroger import D3RP1D
from pykroger.d3rp import ga2o3, hypothetical_ab
from pykroger.kinetics import kinetic_network


def quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


# %%
# 1. The erfc profile
# -------------------

parameters = hypothetical_ab.default_parameters()
parameters.acceptor_total_cm3 = 1e5          # the material's own dopants: negligible
parameters.donor_total_cm3 = 1e5             # almost no M_i at the start
parameters.donor_mobility_cm2_Vs = 1e-6      # D = mu kT/q = 2.6e-8 cm2/s at 300 K
conditions, defects, rxns = quiet(hypothetical_ab.setup, parameters)
del conditions['thickness_um']
conditions.layers = [dict(name='n', thickness_um=50.0, donor_density_cm3=1e17)]
conditions.EFs_ref = ['bulk', 'bulk']        # ohmic faces
c_s = 1e14
hypothetical_ab.set_right_donor_contact(conditions, defects, rxns, c_s)
conditions.t_out = [1.0, 10.0, 30.0]
result = quiet(D3RP1D, conditions, defects, rxns, accept_warnings=True)
D = parameters.donor_mobility_cm2_Vs * conditions.kB * parameters.T_K

i_M = list(result.fam_names).index('M_{i}')
fig, ax = plt.subplots(figsize=(7, 4.5))
for k, t in enumerate(result.t):
    if t == 0:
        continue
    profile = result.prof[k]
    depth = (profile.x_um[-1] - profile.x_um) * 1e-4          # from the back face, cm
    c = profile.Cfam[:, i_M]
    exact = c_s * erfc(depth / (2 * np.sqrt(D * t)))
    line, = ax.semilogy(1e4 * depth, c, 'o', markersize=3, label=f'pyKROGER, t = {t:g} s')
    ax.semilogy(1e4 * depth, exact, '-', color=line.get_color())
    errors = [np.max(np.abs(c[exact > level * c_s] / exact[exact > level * c_s] - 1)) for level in (1e-1, 1e-2, 1e-3)]
    print(f't = {t:4g} s: largest |c/c_erfc - 1| where c_erfc > 0.1, 0.01, 0.001 c_s: '
          + ', '.join(f'{e:.4f}' for e in errors))
ax.set_xlim(0, 20)
ax.set_ylim(1e9, 2e14)
ax.set_xlabel('Depth from the back face (um)')
ax.set_ylabel('$M_i$ (cm$^{-3}$)')
ax.set_title('symbols: pyKROGER; lines: $c_s$ erfc$(x/2\\sqrt{Dt})$', fontsize=10)
ax.legend()
ax.grid(True, which='major', alpha=0.4)
fig.tight_layout()

# %%
# 2. The capture radius of V_Ga + Sn_Ga
# -------------------------------------
#
# ``kinetic_network`` builds every rate constant at a temperature; the
# effective radius is the forward rate constant divided by
# :math:`4\pi(D_A + D_B)`.

with contextlib.redirect_stdout(io.StringIO()):
    conditions, defects, rxns = ga2o3.setup()
temperatures_C = np.array([1050, 1150, 1250])
radius = []
for T in temperatures_C + 273.15:
    model = kinetic_network(defects, conditions, T, rxns)
    names = list(model.names)
    for k in range(len(model.rx.label)):
        reactants = sorted(names[i] for i in np.atleast_1d(model.rx.reac[k]))
        if reactants == sorted(['V_{Ga1,ic}^{-3}', 'Sn_{Ga}^{+1}']):
            D_sum = sum(model.D[i] for i in np.atleast_1d(model.rx.reac[k]))
            radius.append(np.exp(model.rx.lkf[k]) / (4 * np.pi * D_sum) * 1e8)
            break
for T, r in zip(temperatures_C, radius):
    kT = conditions.kB * (T + 273.15)
    r_O = -3 * 14.39964548 / (10 * kT)                 # Angstrom; e^2/(4 pi eps0) = 14.40 eV Angstrom
    debye = r_O / np.expm1(r_O / 5.0)
    print(f'{T} C: r_eff = {r:.1f} Angstrom in KROGER, {debye:.1f} from the Debye formula')
print('Frodason et al. (2023), fitted: 28-32 Angstrom at 1050-1250 C')

# %%
# What this shows
# ---------------
#
# * The surface-source profile follows the erfc solution to 0.2 % where
#   the concentration is above a tenth of the surface value, 0.5 % above a
#   hundredth and 3 % above a thousandth (printed above).  The error in the
#   far tail is the time integration, whose default relative tolerance is
#   2 % (``conditions.solver.rtol = 0.02``): with ``rtol = 1e-4`` and
#   ``atol_conc = 1e5`` the three numbers fall to 0.05 %, 0.2 % and 0.7 %
#   at 1 s (and the run takes five times longer).
# * KROGER's capture radius is exactly the Debye formula, 38 to 33
#   Angstrom from 1050 to 1250 C, 15 to 20 % above the 28-32 Angstrom that
#   Frodason et al. fitted to their Sn profiles, with nothing fitted.  The
#   pairing of V_Ga and Sn in the database is therefore about that much
#   faster than in their fit.
