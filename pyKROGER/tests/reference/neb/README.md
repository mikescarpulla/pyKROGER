NEB example files for tests/test_neb_import.py, written by tools/make_neb_examples.py with atomate2 0.1.8,
emmet-core 0.88.5, jobflow 0.4.0, pymatgen 2026.10.24 and pymatgen-analysis-diffusion 2026.9.23.

- atomate2_ase_emt_Cu_vacancy_job.json: a real atomate2 run, EmtNebFromImagesMaker (ASE climbing-image NEB with
  ASE's EMT potential) on a nearest-neighbour vacancy hop in a 2x2x2 fcc Cu cell (31 atoms, endpoints relaxed
  with ASE BFGS); the jobflow job document of the NEB job (run_locally, MemoryStore), output = emmet NebResult.
- pymatgen_NEBAnalysis_Cu_vacancy.json: the same images and energies as a pymatgen NEBAnalysis (dumpfn).
- atomate2_NebTaskDoc_CdTe_VCd.json: emmet NebTaskDoc (atomate2's VASP NEB schema) made with emmet's class: a Cd
  jump into a neighbouring Cd vacancy in a 64-site CdTe cell, structures charged -2. MADE-UP energies (1.35 eV
  barrier); not a VASP result.
- atomate2_NebPathwayResult_CdTe_Cdi.json: emmet NebPathwayResult (ApproxNEB schema) with one Cd interstitial hop
  from the tetrahedral site with Te neighbours to the one with Cd neighbours. MADE-UP energies (end 0.25 eV higher).
- atomate2_intermediate_images_CdTe.json: emmet NebIntermediateImagesDoc with the image energies of the V_Cd hop
  but no endpoints (no barrier can be taken from it).
- diffusion_MigrationGraph_LiF.json.gz: pymatgen-analysis-diffusion MigrationGraph of Li in rock-salt LiF
  (MigrationGraph.with_distance, 3 A) with a MADE-UP barrier of 0.71 eV added to its unique hop
  (add_data_to_similar_edges(label, {"barrier": 0.71})).
- diffusion_summary_LiF.json: the same graph's get_summary_dict(added_keys=['barrier', 'hop_distance']).
