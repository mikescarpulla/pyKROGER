Migration barriers from NEB results
===================================

None of the defect programs the converters read (doped, DASP,
pymatgen-analysis-defects, pydefect, SC-Fermi, Spinney, DefAP, PyDEF, PyCDT,
AiiDA-defects) computes migration, so the diffusion inputs of each defect,
:math:`D = D_0 \exp(-E_m / k_B T)`, were typed on the Defects tab.  The
**Migration (NEB)** tab of every converter window
(:doc:`doped <doped_import>`, :doc:`other programs <defect_program_import>`,
:doc:`DASP <dasp_import>`) reads nudged-elastic-band results instead, matches
each hop to a defect and charge state, and fills :math:`E_m` from its barrier.
:math:`D_0` is not in an NEB result and stays on the Defects tab.

.. code-block:: console

   python -m pykroger.neb_import neb_output.json --host CdTe     # lists the hops of files, no window

Reading the JSON files needs nothing beyond pyKROGER; only a VASP NEB folder
needs pymatgen.  MATLAB users open the same tab in the converter windows
(``KROGER_doped_converter``, ``KROGER_defect_program_converter``,
``KROGER_DASP_converter``) and read the hops of a file into a struct with
``KROGER_NEB_barriers``.

What each tool records
----------------------

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - File
     - What a hop holds
     - What it does not record
   * - atomate2 ASE or machine-learned-potential NEB (``atomate2.ase.neb``,
       ``atomate2.forcefields.neb``): emmet ``NebResult``
     - the images (pymatgen structures, endpoints included), their energies,
       ``forward_barrier`` and ``reverse_barrier`` (emmet takes them from a cubic
       spline through the energies, clamped flat at the endpoints), state,
       method, tags, identifier, folder
     - which defect, which charge state (these potentials have no charge)
   * - atomate2 VASP NEB (``atomate2.vasp.jobs.neb``): emmet ``NebTaskDoc``
     - the same, and the VASP calculations (NELECT); the structures carry a
       charge when pymatgen could set it from NELECT and the POTCARs
     - which defect
   * - atomate2 VASP NEB without endpoint runs: ``NebIntermediateImagesDoc``
     - the energies of the intermediate images only
     - a barrier (no endpoint energies)
   * - atomate2 ApproxNEB: emmet ``NebPathwayResult``
     - a ``NebResult`` per hop (``"0+1"``, ...), the barriers per hop, the host
       structure and the working-ion species
     - which defect, which charge state
   * - pymatgen ``NEBAnalysis`` (JSON), or a VASP NEB folder (``00``,
       ``01``, ... with OUTCARs; the folders that pymatgen-analysis-diffusion's
       ``MVLCINEBSet`` writes), read with ``NEBAnalysis.from_dir``
     - the images, their energies, distances and tangent forces
     - a barrier (taken from the highest image), which defect, the charge
   * - pymatgen-analysis-diffusion ``MigrationGraph`` (JSON) or its
       ``get_summary_dict``; emmet ``MigrationGraphDoc``
     - the migrating species, the unique hops (label, distance, start and end
       positions) and any data added to them: a barrier the user stored with
       ``add_data_to_similar_edges`` (keys ``barrier``, ``migration_barrier``,
       ``E_barrier``, ...), or ``energy_struct_info`` with ``max_barrier``
       where emmet matched NEB results to the graph
     - a barrier of its own (it computes none), the defect, the charge

The JSON may be a document saved with monty's ``dumpfn``, a jobflow job
document (the NEB job's output is under ``output``), a list of either (a maggma
``JSONStore`` file) or a dict of documents; ``.json.gz`` is read too.  A
``cost`` on a MigrationGraph hop is not read as a barrier, because
``assign_cost_to_graph`` sets it to the hop distance unless told otherwise.

How a hop is matched to a defect
--------------------------------

No tool records which defect a hop belongs to, so it is worked out from the
images:

* the **moving atom** is the one displaced most between the two endpoints
  (with the periodic images), and its displacement is shown;
* the **element changes** of the defect are the supercell composition minus a
  whole number of host formula units (31 Cd + 32 Te in CdTe: 32 units, so
  :math:`\Delta n_\mathrm{Cd} = -1`, a Cd vacancy); for a MigrationGraph the
  migrating species sits on its own sites, so a hop is taken as one added atom
  of that species and you confirm the defect;
* the **charge** is the structures' charge when it is not zero.  A zero is also
  what an uncharged or unset pymatgen structure shows, so a zero is never taken
  as the charge.

A hop is assigned by itself only when exactly one defect of the database has
its element changes and its charge is one of that defect's kept charge states.
Every other hop is listed on the tab and on the Start tab's list of what is
still needed; you pick:

* the **defects** the hop is for: several when one hop serves several KROGER
  defects, such as a Cd interstitial jumping between the tetrahedral site next
  to Te and the one next to Cd, which KROGER keeps as two defects;
* the **charge states** its barrier is for (each must be kept for every chosen
  defect; one barrier from a neutral ASE run can be given to several);
* the **direction**: ``max`` (transition state minus the lower endpoint, the
  barrier of motion back and forth along the hop, the default and emmet's
  ``max_barriers``), ``forward`` (minus the first image) or ``reverse`` (minus
  the last image).

Which barrier
-------------

``Barrier from: tool`` takes what the tool recorded (emmet's spline barrier)
and falls back on the highest image; ``highest_image`` takes the highest image
energy minus the endpoint and falls back on what the tool recorded.  With
climbing-image NEB the highest image is the saddle point; the spline can lie a
little above it.

When several hops are given to one charge state, its :math:`E_m` is the highest
of their barriers: a long-range path that needs every one of those hops is
limited by the highest.  Leave a hop out (Clear) when it is not needed for
long-range motion.

Where the choices are kept
--------------------------

The recipe of the converter gains one section, ``migration``:

.. code-block:: json

   "migration": {
     "neb_extract_file": "CdTe_neb_extract.json",
     "barrier_source": "tool",
     "assignments": [
       {"hop_id": "atomate2_NebTaskDoc_CdTe_VCd.json: NebTaskDoc", "defect": "V_{Cd}",
        "charges": [-2], "direction": "max"}
     ]
   }

and the hops read from the files are saved beside it as
``<base>_neb_extract.json`` (format ``KROGER NEB extract 1``), so a recipe
reopens without the NEB files.  :math:`E_m` itself is written into the
defect's ``Em_eV`` (one value per kept charge state) and goes into
``cs_Emigration`` of the database as before; the charge states no hop is
given to keep what was typed.  When :math:`E_m` is typed over an NEB value
on the Defects tab, the Migration tab says so.

From a script:

.. code-block:: python

   from pykroger.doped_import import convert
   from pykroger.doped_import.extract import load_extract
   from pykroger.neb_import import read_neb, set_assignments, with_migration

   extract = load_extract('CdTe_doped_extract.json')
   recipe = convert.default_recipe(extract)
   neb = read_neb('atomate2_NebTaskDoc_CdTe_VCd.json')
   recipe, log = with_migration(extract, recipe, neb)       # V_{Cd}^{-2}: Em from the hop
   recipe['defects']['V_{Cd}']['D0_cm2_s'] = 1e-3          # D0 from elsewhere
   defects, material, build_log = convert.build(extract, recipe)

What has been checked
---------------------

``tests/test_neb_import.py`` reads example files written by
``tools/make_neb_examples.py`` with each tool's own code: a real atomate2 run
(ASE NEB with the EMT potential, a vacancy hop in 31-atom fcc Cu; barrier
0.77 eV), the same images as a pymatgen ``NEBAnalysis``, and emmet
``NebTaskDoc``, ``NebPathwayResult`` and ``NebIntermediateImagesDoc``
documents and a pymatgen-analysis-diffusion ``MigrationGraph`` made with
those packages' classes from CdTe and LiF structures with made-up energies.
The tests match those hops to the doped CdTe example and to the DASP-format
CdTe example and check the :math:`E_m` that reaches the database.  No real
VASP NEB folder or MLIP run was tried.
