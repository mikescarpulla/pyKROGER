9. Generation of carriers and defects
-------------------------------------

Sources that make electron-hole pairs or defects inside the material.

* **Photons** (``light_photon_flux_cm2_s``, ``light_absorption_cm``,
  ``light_side``, ``light_reflectance``, ``light_times_s`` /
  ``light_factors``): Beer-Lambert absorption through one face, integrated
  exactly over each control volume, in the 1D solvers.  In 0D the same
  pairs come from ``DK_light`` or a ``DK_generation_source`` of
  ``e^{-}`` and ``h^{+}`` (section 3).
* **Particles that make electron-hole pairs** (an electron or ion beam,
  any depth profile): ``generation_function``, a function f(x, t) of the
  pair generation rate.
* **Particles that make defects** (Frenkel pairs, implanted atoms with
  their carriers): ``conditions.defect_generation`` in 1D, with a depth
  profile and a time table, and ``DK_generation`` in 0D (the Frenkel and
  antisite pairs of section 2).
