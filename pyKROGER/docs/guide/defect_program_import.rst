Importing defects from other programs
=====================================

Besides doped (:doc:`doped_import`), the converter window reads the output of
eight point-defect programs and turns it into the two KROGER files a problem
needs, a defect database and a material file:

.. code-block:: console

   python -m pykroger.gui.defect_import                          # asks for the file and the program
   python -m pykroger.gui.defect_import defect_energy_summary.json --program pydefect
   python -m pykroger.gui.defect_import input-fermi.dat --program sc_fermi --formula CdTe

MATLAB users open the same window with ``KROGER_defect_program_converter`` and
load its files with ``defects_db_load`` and ``D3RP_material_load``.  The window
is the doped converter's window (same Defects, Sites, Complexes, Host
material and Check and save tabs, same typed fields with KROGER's MATLAB
syntax, same recipe and rebuild) with two tabs more: *Species and cell* and
*Energy reference*.  A saved recipe rebuilds the files without the window
and without the program that wrote the original file:

.. code-block:: console

   python -m pykroger.defect_import CdTe_sc_fermi_recipe.json out_folder

What each program writes, and the two questions
------------------------------------------------

Read in each program's own source and documentation (December 2026):

.. list-table::
   :header-rows: 1
   :widths: 16 30 22 32

   * - program (file)
     - what its file gives KROGER
     - migration paths or barriers?
     - complex constituents?
   * - `pymatgen-analysis-defects <https://github.com/materialsproject/pymatgen-analysis-defects>`_ and
       atomate2: JSON of ``FormationEnergyDiagram`` / ``MultiFormationEnergyDiagram`` (needs
       ``pip install pymatgen-analysis-defects``)
     - formation energies against the elemental references (from the phase-diagram entries) with
       corrections, defect sites in the bulk cell, multiplicities, VBM, band gap, chemical potential
       limits; no spin or orientational degeneracy
     - No (``pymatgen-analysis-diffusion`` makes NEB start paths, computes no barriers)
     - Yes for ``DefectComplex`` (its ``defects`` list); matched to the database's defects
   * - `pydefect <https://github.com/kumagai-group/pydefect>`_: ``defect_energy_summary.json`` with
       ``supercell_info.json``, ``degeneracies.yaml``, ``unitcell.yaml``, ``total_dos.json``,
       ``defect_in.yaml`` beside it
     - formation energies against the standard states with corrections, ``atom_io``, shallow flags,
       target-vertex chemical potentials, sites, site and spin degeneracies, dielectric tensor,
       effective masses
     - No
     - Partly: complexes of vacancies and substitutions made by pydefect (``replaced_sites`` in
       ``defect_in.yaml``)
   * - `SC-Fermi <https://github.com/jbuckeridge/sc-fermi>`_ ``input-fermi.dat`` /
       `py-sc-fermi <https://github.com/bjmorgan/py-sc-fermi>`_ ``.yaml``
     - names, charges, formation energies with one condition's chemical potentials folded in,
       degeneracy per charge state, sites per cell, band gap, volume, DOS
     - No
     - No (names such as ``V_Cd+Cl_Te`` are split into parts)
   * - `Spinney <https://gitlab.com/Marrigoni/spinney>`_: ``write_formation_energies`` text
     - names (folder names), charges, formation energies with Spinney's (absolute) chemical
       potentials folded in
     - No
     - No
   * - `DefAP <https://github.com/DefAP/defap>`_: ``<seed>.input`` and ``<seed>.defects``
     - supercell total energies, host supercell energy, E_VBM, band gap, tabulated and
       point-charge corrections, atoms added and removed, multiplicities per formula unit
     - No
     - No (the "group" column is for plots)
   * - `PyDEF <https://github.com/PyDEF2/PyDEF-2.0>`_ 1.1 and 2.0: "Export results" text of a defect
       study (or a folder of them)
     - host energy and band edges, each defect's atoms and type, total energies and corrections, the
       chemical potentials used
     - No
     - Yes: a study with several defects lists its parts
   * - PyCDT / legacy pymatgen ``DefectEntry`` (pymatgen before 2022.5, atomate's first defect
       workflows): JSON (needs ``pip install pymatgen``)
     - E_defect - E_bulk, corrections, VBM, sites and multiplicities in the bulk cell, band gap,
       dielectric constant, PyCDT's chemical potential facets
     - No
     - No (the old classes had no complexes)
   * - `AiiDA-defects <https://github.com/epfl-theos/aiida-defects>`_: JSON export of a
       ``DefectChemistry`` workchain's Dicts (snippet in
       :mod:`pykroger.defect_import.aiida_defects_reader`)
     - species changes, sites per unit cell, formation energies at the self-consistent Fermi level and
       chemical potentials of each case, reference energies when exported
     - No
     - No

None of the programs computes migration barriers: they come from NEB or
experiment, and the window asks for ``D0`` and ``Em`` of each mobile defect
(one value or one per charge state; the rest stay immobile).  PyLada-defects
was surveyed too and is left out: it supplies structure generation and
corrections, and its users compute formation energies in their own scripts,
so it writes no results file to read.  ShakeNBreak (structure searching) and
the correction codes (sxdefectalign, CoFFEE) write no formation energies.

Energy reference
----------------

Every KROGER formation energy is at :math:`E_F` = VBM with every element at its
elemental reference.  The programs give their energies in one of three ways,
and the *Energy reference* tab asks for what is missing:

============================  =====================================  ==========================================
programs                      their energies                         asked for
============================  =====================================  ==========================================
pymatgen-analysis-defects     formation energies against the         nothing
pydefect                      elemental references
DefAP, PyDEF, PyCDT,          total energies (absolute chemical      the elemental reference energies
AiiDA-defects                 potentials)                            :math:`E_{\mathrm{ref},i}` (eV/atom, same
                                                                     DFT set-up); hints from the file
SC-Fermi, py-sc-fermi,        formation energies at the chemical     those chemical potentials,
Spinney                       potentials of one condition            :math:`\mu_i - E_{\mathrm{ref},i}`
============================  =====================================  ==========================================

For the last group KROGER's formation energy is :math:`E_\mathrm{file} +
\sum_i \Delta m_i \mu_i` (atoms added :math:`\Delta m_i > 0`); KROGER's own
conditions then set the chemical potentials again.

Species and cell
----------------

Where a program records no element changes (SC-Fermi, Spinney), they are read
from the names: ``V_Cd``, ``v_Cd_1``, ``Va_O1``, ``Vac_Cd(3)``, ``Cd_i``,
``Cd_i_Td_Te2.83``, ``Int_Cd_1``, ``Cl_Te``, ``Subs(Te(1)_by_Cl(1))``,
``V_Cd+Cl_Te``, ``Va_Mg1_Va_O1`` and other common spellings.  Names that cannot
be read are marked "?" on the *Species and cell* tab, where the type, the
element changes (``Cl:1 Te:-1``: atoms added positive) and the host site of
every group can be set.  Where a program gives no structure, the sites are
made per host element; the tab takes the cell volume and the number of each
host site per cell (proposed from the formula and the file, or read from a
POSCAR or CIF with *Read cell from structure file*).  DefAP's cell is one
formula unit, so its multiplicities per formula unit are used as they are.

Checks
------

The converted databases give each program's own dilute concentrations
(:math:`N = g\,N_\mathrm{site}\exp(-\Delta G/kT)` at 1000 K and mid-gap), computed
with the program's code where it has a function for them: pydefect (22 charge
states at two target vertices), py-sc-fermi (11 charge states) within
:math:`10^{-7}`; pymatgen-analysis-defects (Mg\ :sub:`Ga` in GaN from the VASP files of
its own tests, three chemical potential limits) within :math:`10^{-3}` of
pymatgen's Fermi-Dirac value of the lowest charge state; DefAP's formation
energy of its Si example reproduced from its formula (supercell energies,
:math:`E_\mathrm{VBM}`, Makov-Payne correction).  The window's *Check and
save* tab repeats the comparison whenever the file holds what it needs.  The
test files are in ``tests/reference/defect_programs``, written with each
program's own code by ``tools/make_defect_program_examples.py``.

Complexes and binding energies
------------------------------

As in the doped converter, a KROGER complex has two constituents and its
binding energy is defined against them:
:math:`E_b = E_\mathrm{form}(A^{q_A}) + E_\mathrm{form}(B^{q_B}) - E_\mathrm{form}(AB^{q})`
for every :math:`q_A + q_B = q`.  Where the program records the two parts of a
complex (pymatgen ``DefectComplex``, pydefect ``replaced_sites``, a PyDEF
study with two defects, or a name that splits into two point defects) and
each part matches one defect of the database, the constituents are chosen
automatically and the complex is named from them (``V_{Cd}-Cl_{Te}``).
Otherwise, or when a part is not in the database, the *Complexes* tab lists
the pairs whose atoms add up to the complex and asks which pair forms it.
