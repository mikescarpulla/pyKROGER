# Example files of point-defect programs (tests of pykroger.defect_import)

Written by `tools/make_defect_program_examples.py` with each program's own code; `program_concentrations.json`
holds the program's own dilute concentrations for the check.

- `pydefect/`: MgO written with pydefect's classes (DefectEnergySummary, SupercellInfo, Degeneracies, Unitcell);
  energies made up.
- `sc_fermi/`: CdTe, one py-sc-fermi DefectSystem written as yaml (as_dict) and as an SC-Fermi input-fermi.dat;
  energies and DOS made up.
- `spinney/`: GaN energies written by Spinney's DefectiveSystem.write_formation_energies; made up.
- `pydef/`: CdTe studies in the layout of PyDEF 2.0's DefectStudy.export; made up.
- `pymatgen_legacy/`: GaN in the layout of pymatgen 2022.0 DefectEntry.as_dict (PyCDT 2 compile_all); made up.
- `aiida_defects/`: Li3ClO-like Dicts in the layout of AiiDA-defects' DefectChemistry outputs; made up.
- `pymatgen_defects/`: Mg_Ga in GaN made by pymatgen-analysis-defects from the VASP files of its own tests
  (https://github.com/materialsproject/pymatgen-analysis-defects, tests/test_files/Mg_Ga), Freysoldt corrected;
  the Mg_Ga+v_N complex in the same file reuses those supercell energies (made up, to have a complex).
- `defap/`: the PuO2 and Si examples of DefAP (https://github.com/DefAP/defap, MIT licence, Copyright (c) 2022
  DefAP).
