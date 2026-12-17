9. Generation of carriers and defects
-------------------------------------

Sources that make electron-hole pairs or defects inside the material.

* **Photons** (``light_photon_flux_cm2_s``, ``light_absorption_cm``,
  ``light_side``, ``light_reflectance``, ``light_times_s`` /
  ``light_factors``): Beer-Lambert absorption through one face, integrated
  exactly over each control volume, in the 1D solvers.  In 0D the same
  pairs come from ``DK_optical_transitions`` or ``DK_band_to_band``
  (rates from the dbt optics package), scaled in time by the same
  ``light_times_s`` / ``light_factors``, or from ``defect_generation``
  with species ``e^{-}`` and ``h^{+}`` (section 3).
* **Particles that make electron-hole pairs** (an electron or ion beam,
  any depth profile): ``generation_function``, a function f(x, t) of the
  pair generation rate.
* **Particles that make defects** (Frenkel pairs, implanted atoms with
  their carriers): ``conditions.defect_generation``, one field for every
  solver: in 1D with a depth profile, in 0D without one (the Frenkel and
  antisite pairs of section 2).  The temperature history is
  ``T_anneal`` with ``T_anneal_times_s`` in both.  The older 0D names
  (``DK_T``, ``DK_generation``, ``DK_light_time`` /
  ``DK_light_intensity``) still work, with a note.
