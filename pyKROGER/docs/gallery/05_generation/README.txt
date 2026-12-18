5. Generation by light and particles
------------------------------------

Sources that make electron-hole pairs or defects inside the material,
such as illumination and ion or electron beams.  They drive a crystal or
device away from equilibrium, and the same inputs work in 0D and 1D:

* **Light**: Beer-Lambert absorption through one face
  (``light_photon_flux_cm2_s``, ``light_absorption_cm``, ``light_side``,
  ``light_reflectance``, timed by ``light_times_s`` / ``light_factors``).
  In 0D the pairs come from ``DK_optical_transitions`` or
  ``DK_band_to_band`` (the dbt optics package), or from
  ``defect_generation`` with species ``e^{-}`` and ``h^{+}``.
* **Beams that make electron-hole pairs**: ``generation_function``, a rate
  f(x, t).
* **Beams that make defects** (Frenkel pairs, implanted atoms):
  ``defect_generation``, one field for every solver, with a depth profile
  in 1D.  The temperature history is ``T_anneal`` with
  ``T_anneal_times_s``.
