Importing defects from doped
============================

`doped <https://github.com/SMTG-Bham/doped>`_ (Kavanagh et al., *J. Open
Source Softw.* 2024) sets up and parses DFT supercell calculations of point
defects and stores the results as a ``DefectThermodynamics`` object (JSON).
The converter window turns that file into the two KROGER files a problem
needs: a defect database and a material file.

.. code-block:: console

   pip install doped                          # only to read the doped file
   python -m pykroger.gui.doped CdTe_thermo.json.gz     # or: pykroger-doped

The main window opens it too (*From doped...* beside the defect database).
MATLAB users run the same window from KROGER with ``KROGER_doped_converter``
and load its files with ``defects_db_load`` and ``D3RP_material_load``.

What is done automatically
--------------------------

====================================  ==============================================================
KROGER field                          from doped
====================================  ==============================================================
``cs_Eform``                          formation energy at EF = VBM with every formal chemical
                                      potential zero (relative to doped's ``el_refs``), corrections
                                      included
``cs_q``, ``cs_dm``                   charge state, ``element_changes`` (atoms added > 0)
``cs_degen_factor_elec``              spin degeneracy
``cs_degen_factor_config``            orientational degeneracy x doped site concentration / density
                                      of the KROGER site type
``cs_num_each_site``, ``num_sites``   one site type per inequivalent bulk site (symmetry class of the
                                      primitive cell, numbered as doped numbers them) and per
                                      interstitial site
``EgRef``, ``eps_r``                  band gap of the thermodynamics object, trace / 3 of the
                                      dielectric tensor of the charge corrections
``NcRef``, ``NvRef``                  Boltzmann integrals of the bulk DOS at 300 K (when the file has
                                      one); the thermal masses follow from them
``lattice_constants_A``               conventional cell of the bulk structure
====================================  ==============================================================

With these, KROGER's dilute concentrations
:math:`N = g_e g_c N_\mathrm{site} \exp(-\Delta G/kT)`,
:math:`\Delta G = E_\mathrm{form} + qE_F - \Delta m\cdot\mu`, equal doped's own
for every charge state: the converter checks this against doped's
concentrations at 1000 K, mid-gap Fermi level and every chemical potential
limit of the file (CdTe, Sb\ :sub:`2`\ S\ :sub:`3`, Se with 11 dopants,
Cu\ :sub:`2`\ SiSe\ :sub:`3` and MgO examples of the doped repository: within
:math:`10^{-6}` relative).  doped caps a concentration at its site density;
KROGER does not, so points with a negative formation energy are reported
apart.

Each doped defect group (the charge states and metastable configurations
doped clusters together) becomes one KROGER defect with a proposed name
(``V_{Cd}``, ``Cl_{Te}``, ``Cd_{i,Te}`` for a Cd interstitial whose nearest
neighbour is Te); a group doped made from two inequivalent sites is split by
site.  Giving two groups the same KROGER name merges them; in every defect
the lowest-energy configuration of each charge state is kept (or, by
choice, the others become defects of their own).

What doped does not give
------------------------

**Migration.**  doped computes no migration paths or barriers.  It writes
linearly interpolated structures between two configurations
(``doped.utils.configurations``: starting paths for NEB and
configuration-coordinate calculations); the NEB runs and the barriers come
from outside doped.  The window asks for ``D0`` and ``Em`` of each mobile
defect (one value, or one per charge state); the others stay immobile
(``D0 = 0``).

**Complexes.**  doped 3.2 generates and parses point defects only
(vacancies, substitutions, interstitials); complexes are on its development
list.  A complex built with pymatgen's ``DefectComplex`` keeps its parts and
they are used.  For any other entry whose atoms do not fit one point defect,
the window lists the pairs of defects of the database whose atoms add up to
it, and asks which pair forms it.  KROGER complexes have two constituents
(``defect_constituents``); ``rxns_generate`` forms the complex by
:math:`A + B \to AB` for every charge combination
:math:`q_A + q_B = q` and dissociates it by the detailed-balance back
reaction, so the binding energy of each reaction is

.. math::

   E_b = E_\mathrm{form}(A^{q_A}) + E_\mathrm{form}(B^{q_B}) - E_\mathrm{form}(AB^{q}),

the same at every Fermi level and chemical potential, and always defined
against the two constituents chosen.  The window shows this table for the
chosen pair.  A complex doped did not compute is added from its two
constituents, the constituent charge states for each of its charge states
(the lowest-energy pairs are filled in on request) and the binding energy
against them: its formation energy, atoms and sites follow from the
constituents; its orientations and spin degeneracy are asked for.  A complex
whose constituents are both immobile gets no forming reaction, and the
window says so.

**Host values.**  The temperature dependence of the gap (Varshni), the
carrier mobilities, ``vibent_T0`` and, without a bulk DOS, ``NcRef`` and
``NvRef``; elemental reference energies doped did not store.

Typed fields
------------

Every field states the kind of value it takes and shows an example under
the box, and turns red with the reason when what is typed cannot be read:

==========================  ============================================
kind                        syntax
==========================  ============================================
name                        ``V_{Cd}``, ``Cl_{Te}-V_{Cd}`` (no charge:
                            KROGER adds ``^{+1}``, ``^{0}``, ...)
number                      ``0.35``, ``1e-3``
vector                      ``[1.6 2.1 2.6]``, ``2:-1:-1`` (one number for
                            all items, or one per item)
matrix                      ``[1 -1; 1 -2]`` (rows separated by ``;``)
==========================  ============================================

Files
-----

*Save files* writes, into the chosen folder:

* ``<base>_defects.json`` (and ``.mat``), the KROGER defect database;
* ``<material>.json``, the material file (format "KROGER material 1");
* ``<base>_doped_extract.json``, the numbers read from doped (no doped
  needed to reopen it);
* ``<base>_doped_recipe.json``, every choice and value given in the window,
  each once.

``python -m pykroger.doped_import <base>_doped_recipe.json [folder]``
rebuilds the database and material file from a recipe; opening the recipe
in the window continues where it was left.  The reactions are built as for
any database, with ``rxns_generate`` (MATLAB ``rxns_generate.m``) from the
material and the generation parameters.

From Python
-----------

.. code-block:: python

   from pykroger.doped_import import read_doped, default_recipe, build
   from pykroger.io import save_defects

   extract = read_doped('CdTe_thermo.json.gz')
   recipe = default_recipe(extract)
   recipe['defects']['V_{Cd}'].update(D0_cm2_s=1e-3, Em_eV=1.2)
   recipe['added_complexes'].append({
       'name': 'V_{Cd}-Te_{Cd}', 'constituents': ['V_{Cd}', 'Te_{Cd}'],
       'charges': [0, -1], 'constituent_charges': [[0, 0], [-2, 1]],
       'binding_energy_eV': [0.3, 0.4], 'orientations': 4})
   defects, material, log = build(extract, recipe)
   save_defects('CdTe_defects.json', defects)
