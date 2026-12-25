Importing defects from DASP
===========================

`DASP <https://hzwtech.com/files/software/dasp/EN/1.html>`_, the Defect and
Dopant ab-initio Simulation Package of Shiyou Chen's group (Huang *et al.*,
*J. Semicond.* **43**, 042101 (2022)), runs VASP defect calculations and
writes their formation energies, transition levels and chemical potentials
as plain text.  The DASP converter window turns a DASP run into the two
KROGER files a problem needs: a defect database and a material file.  It is
the :doc:`doped converter <doped_import>` with DASP's own reading in front,
so the tabs, the typed fields, the complex matching and the files are the
same.

.. code-block:: console

   python -m pykroger.gui.dasp CdTe_run          # the DASP run folder; or: pykroger-dasp

DASP's output is plain text, so nothing beyond pyKROGER is needed.  MATLAB
users run the same window from KROGER with ``KROGER_DASP_converter`` and load
its files with ``defects_db_load`` and ``D3RP_material_load``.

DASP is commercial and its source is not public; the converter follows the
formats its manual documents (DASP documentation, Hongzhiwei Technology,
2023-11-29, chapters 3 and 4).  It has been tested on a DASP-format run
written from doped's CdTe example (``tests/reference/dasp``), not yet on
output of DASP itself.

What DASP writes and what is read
---------------------------------

``ddc/DefectParams.txt``
   The input of DASP's DDC module, written by DEC, and the core of the
   import: the growth and working temperatures, the electron and hole
   masses, the band gap, and one line per defect with its site density
   ``Nsites`` (cm\ :sup:`-3`), the degeneracy factor of each charge state, the
   transition levels :math:`\varepsilon(0/q)` for :math:`q = \pm 1 \dots \pm 4`
   (``x`` where DASP has no such state), and the formation energy of the
   neutral defect at the two chemical potential points :math:`p_1, p_2` of the
   DDC run.  The formation energy of charge :math:`q` is

   .. math::

      E_\mathrm{form}(q, E_F; p) = E_\mathrm{form}(0; p) - q\,\varepsilon(0/q) + q E_F .

``dasp.in``
   ``epsilon`` (static dielectric constant), ``impurity``, ``ddc_path`` (the
   numbers of the two TSC points DDC runs between) and the other settings.
``tsc/``
   the chemical potentials (relative to the elemental phases) of the points
   of the stable region: ``stable_recalc.out``, ``stable.out``,
   ``stable_recalc_2d.out``, ``stable_2d.out`` and the hull points of
   ``materials_info*.yaml`` (with PyYAML installed).
``POSCAR``
   the cell (lattice constants, volume) and the formula.

What is done automatically
--------------------------

====================================  ==============================================================
KROGER field                          from DASP
====================================  ==============================================================
``cs_Eform``                          :math:`E_\mathrm{form}(0;p_1) - q\,\varepsilon(0/q) +
                                      \Delta m\cdot\mu(p_1)`: the formation energy at
                                      :math:`E_F` = VBM with every chemical potential zero
``cs_q``, ``cs_dm``                   the charge states DASP computed; the element changes read from
                                      the defect name
``cs_degen_factor_elec``              DASP's degeneracy factor :math:`g_q`
``cs_degen_factor_config``            DASP's ``Nsites`` / density of the KROGER site type (1 unless
                                      the site type is shared)
``cs_num_each_site``, ``num_sites``   one site type per host site DASP numbers in its names (``Cd1``,
                                      ``Te1``; ``N1``, ``N2``) and per interstitial label
                                      (``i_Te_3`` for ``Te_i-3``), with ``Nsites`` as density
``EgRef``, ``eps_r``                  band gap of ``DefectParams.txt``, ``epsilon`` of ``dasp.in``
``NcRef``, ``NvRef``                  parabolic bands with DASP's masses at 300 K
``lattice_constants_A``               the POSCAR cell
====================================  ==============================================================

With these, KROGER's dilute concentrations
:math:`N = g_e g_c N_\mathrm{site} \exp(-\Delta G/kT)` equal DASP's own
:math:`N = N_\mathrm{sites}\, g_q \exp(-\Delta E/kT)` at both points.  The
window checks this for every charge state at the growth temperature and
mid-gap Fermi level; at :math:`p_2` the check also tests every composition
and the chosen chemical potentials, because DASP's :math:`p_2` energies are
independent numbers.  For the CdTe test run the KROGER concentrations equal
doped's own for the same defects.

Defect names: the composition
-----------------------------

DASP stores no composition for a defect, only its name, so the composition
is read from the name (tab *2 Defect names*):

===================  ==========================================================
DASP name            reading
===================  ==========================================================
``V_Cd1``            vacancy on host site Cd1 (``Cd -1``)
``Cl_Te1``           Cl on Te1, a dopant or antisite (``Cl +1, Te -1``)
``Te_i-3``           Te interstitial, label 3 (``Te +1``); site type ``i_Te_3``
``V_Cd1+Cl_Te1``     a complex of the two (parts joined by ``+ & , - _``)
===================  ==========================================================

A name that cannot be read (``complexA``), or reads two ways (``V_Ga1`` when
vanadium is an element of the calculation: a vacancy, or V on Ga), is listed
under *Still needed*; select it, pick the reading or give its kind, site and
element changes as a KROGER ``dm`` vector (``[-1 -1 1]`` for the elements in
the order shown).  The *p1 -> p2 fit* column shows
:math:`E_\mathrm{form}(0;p_2) - E_\mathrm{form}(0;p_1) + \Delta m\cdot(\mu(p_2)-\mu(p_1))`
for each defect: zero when its composition and the two points are right.

Chemical potentials of p1 and p2
--------------------------------

DASP gives each formation energy at :math:`p_1` and :math:`p_2`; KROGER wants
it at :math:`\mu = 0`.  The manual does not say which TSC file numbers the
points of ``ddc_path``, so the window tries every pair of points of every
TSC point set and takes the one that explains the :math:`p_1 \to p_2` change
of every defect (``ddc_path`` first when it fits as well).  Tab *3 Chemical
potentials* shows the choice and takes typed values for any element, which
replace the TSC point: a dopant the 2D files leave out must be typed.  A 2D
point set that leaves out one host element gets it from the host formation
energy of ``materials_info*.yaml`` when that file is read.

What DASP does not give
-----------------------

**Migration.**  DASP computes no migration paths or barriers: its modules
are TSC (stability and chemical potentials), DEC (formation energies and
transition levels), DDC (defect and carrier densities, Fermi level) and CDC
(photoluminescence and carrier capture), and neither its manual nor its paper
mentions NEB or diffusion.  The window asks for ``D0`` and ``Em`` of each
mobile defect; the others stay immobile (``D0 = 0``).

**Complexes.**  DASP generates vacancies, antisites, interstitials and one
dopant's substitutions and interstitials.  Its paper says donor-acceptor
complexes "can also be considered", but a complex is a calculation the user
sets up and names; DASP neither generates complexes nor records their parts.
So the parts are read from the name: when a complex name reads as two parts
that are both in the database, they are proposed as its constituents and
listed under *Still needed* until confirmed on the *Complexes* tab;
otherwise the tab lists the pairs of defects whose atoms add up to the
complex and you choose.  As with doped, KROGER forms a complex by
:math:`A + B \to AB` (``rxns_generate``), and its binding energy

.. math::

   E_b = E_\mathrm{form}(A^{q_A}) + E_\mathrm{form}(B^{q_B}) - E_\mathrm{form}(AB^{q})

is always defined against the two constituents you choose; the tab shows it
for every charge combination.  A complex DASP did not compute is added from
its constituents and binding energies, as in the doped window.

**Host values.**  The temperature dependence of the gap (Varshni), the
carrier mobilities and ``vibent_T0``.

**Not used.**  DDC's own results (``Fermi.dat``, ``Carrier.dat``,
``Defect_charge.dat``): the manual does not give the column order of the
charge states in ``Defect_charge.dat``.

Files
-----

*Save files* writes ``<base>_defects.json`` (and ``.mat``), ``<material>.json``,
``<base>_dasp_read.json`` (the numbers read from DASP) and
``<base>_dasp_recipe.json`` (every choice, each once).
``python -m pykroger.dasp_import <base>_dasp_recipe.json [folder]`` rebuilds the
database and material file; opening the recipe in the window continues where
it was left.

From Python
-----------

.. code-block:: python

   from pykroger.dasp_import import read_dasp, default_recipe, update, build
   from pykroger.io import save_defects

   read = read_dasp('CdTe_run')                  # folder with dasp.in, ddc/, tsc/
   recipe = default_recipe(read)
   recipe['chemical_potentials']['typed_p1_eV'] = {'Cl': -1.5}   # the dopant
   recipe['chemical_potentials']['typed_p2_eV'] = {'Cl': -1.5}
   extract, recipe = update(read, recipe)
   recipe['defects']['V_{Cd}'].update(D0_cm2_s=1e-3, Em_eV=1.1)
   defects, material, log, extract = build(read, recipe)
   save_defects('CdTe_defects.json', defects)
