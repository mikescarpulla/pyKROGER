9. Analytical benchmarks of the 1D device solver
-------------------------------------------------

How close does D3RP (``D3RP1D_TD``, steady state and transient) come to the
problems whose answers are known in closed form?  Each page sets up one
textbook problem in the made-up semiconductor of
``pykroger.d3rp.hypothetical_ab`` (band gap 2 eV, round-number parameters),
solves it, and prints and plots the difference from the closed form.

=====================================  =========================================  ===================================
Problem                                Closed form                                Agreement
=====================================  =========================================  ===================================
pn diode, long and short, contact S    Shockley with finite surface velocity      1e-4 above 1.1 V
Schottky diode, mobility 5 to 5e4      Crowell-Sze thermionic emission-diffusion  0.02 % to 4 %
Two mobile ions, blocking faces        Gouy-Chapman and Grahame                   4e-4 (potential), 4e-3 (charge)
Space-charge-limited current           Mott-Gurney, exact drift-diffusion SCLC    4e-4; trap knee at Lampert V_TFL
Trap emission after a reverse step     exp(-e_n t), detailed balance              1e-3 over one time constant
Diffusion from a fixed surface         Fick, erfc                                 4e-4
Frenkel-pair recombination             mean-field 4 pi r D, Waite                 0.6 % at rtol 2e-4
Haynes-Shockley pulse                  drifting, spreading, decaying Gaussian     1e-3 with the pulse resolved
Abrupt p/n heterojunction              Anderson, depletion approximation          V_bi exact; split 2e-4 V
Graded band gap                        Haynes-Shockley in the quasi-field         4e-3
Auger and radiative decay              low- and high-injection closed form        2e-4 to 5e-4
Band-to-band tunneling, reverse bias   depletion approximation, Hurkx local rate  1 % to 2.5 %
MOS capacitor, gate sweep              exact Poisson-Boltzmann, quasi-static C-V  0.1 mV to 3 mV in psi_s
Schottky diode with image potential    thermionic emission, Schottky lowering     0.6 %
=====================================  =========================================  ===================================

Where the solver and the formula differ, it is for one of four reasons,
each named on its page:

* **The formula's own approximation**: the depletion approximation in the
  pn and Schottky diodes, the drift-only Mott-Gurney and Lampert laws, and
  the Crowell-Sze interpolation between thermionic emission and diffusion.
  The solver keeps the terms these leave out, so it is the formula that is
  off.
* **The current noise floor**: a current read from a steady state carries
  an absolute error near 1e-12 A cm\ :sup:`-2` (the small difference of
  large drift and diffusion fluxes), so currents below about 1e-10
  A cm\ :sup:`-2` are not resolved.
* **Time-step error**: the transient keeps the local error of each step
  under ``conditions.solver.rtol`` (default 1e-3, 0.02 before December
  2026).  The global error of a
  decay followed over many time constants falls only as rtol\ :sup:`0.5`
  to rtol\ :sup:`0.6`: for both the trap emission (at four time
  constants) and the bimolecular Frenkel decay it is about 10 % at rtol
  0.02 and about 2 % at the default 1e-3.  Use rtol 2e-4 to get below
  1 %, and keep ``solver.dt_max`` below a tenth of the
  width of any short pulse.
* **Physics the code leaves out on purpose**: KROGER's diffusion-limited
  rate is the mean-field (steady) Smoluchowski rate, without Waite's
  transient term, which matters only within r\ :sup:`2`/D of the start.
