Faces, contacts and interfaces
==============================

This page describes how carriers and defects behave at the faces of a
wafer (contacts or free surfaces) and at the boundaries between its
layers.

Much of what happens in a device happens at these planes: a Schottky
barrier limits the current, a free surface exchanges atoms with the
ambient, interface states trap charge.  Each effect has one control, so
that no effect is counted twice, and every option is off until its field
is set.  The full field reference is ``D3RP/README_D3RP.md`` in
the KROGER repository.

Free surfaces in an anneal
--------------------------

During an anneal the faces of a wafer exchange atoms with the ambient gas,
which is how defects enter or leave it.

* **Atoms.**  Each face is held in equilibrium with its ambient at the
  anneal temperature.  ``conditions.ambient_mu_function`` returns the
  element chemical potentials from ``conditions.ambient_left`` and
  ``ambient_right`` (for Ga\ :sub:`2`\ O\ :sub:`3`, from pO\ :sub:`2`).  A
  mobile species whose elements all have a chemical potential at that face
  is held at its surface equilibrium value (``surface_exchange_flag =
  'Dirichlet'``) or exchanges at a finite velocity (``'Robin'``,
  ``surface_velocity_cm_s``).  Species with an element the ambient does not
  set (Sn in Ga\ :sub:`2`\ O\ :sub:`3`), localized carriers such as self-trapped holes (STH),
  and immobile species have no flux through the face: Sn never leaves.
  ``mu_surface_extra`` overrides single entries.
* **Fermi level.**  ``EFs_ref`` sets the surface Fermi level of each face:
  ``'Ec'`` or ``'Ev'`` (pinned a given energy, ``EFs_left_eV`` /
  ``EFs_right_eV``, below :math:`E_c` or above :math:`E_v`), ``'bulk'``
  (ohmic: the bulk Fermi level of the layer at that face), or
  ``'equilibrium'`` (not pinned: no surface charge, the Fermi level solved
  at every step; symmetric half wafers only).
* **Growth.**  With ``growth_element`` (Ga in Ga\ :sub:`2`\ O\ :sub:`3`),
  atoms of that element that leave through a face form new crystal with the
  ambient, and with ``surface_growth_flag = 'On'`` the mesh grows by new
  nodes in equilibrium with the ambient.  ``growth_balance_error`` checks
  the bookkeeping.
* **Floating wafer.**  Without a bias the wafer floats: zero total current
  (conduction, ionic and displacement), exact by symmetry when both faces
  are alike, and otherwise through the extra unknown ``vR``, the voltage
  between the faces.

Contacts in a device run (D3RP1D_TD)
------------------------------------

In a device the faces are metal contacts, which apply the bias and pass
current.  They are either ohmic or Schottky.

* **Bias.**  V is the potential of the left contact relative to the right,
  through the series resistance ``bias_series_resistance_ohm`` (required,
  0 for none) and the area ``device_area_cm2``.
* **Ohmic contacts** (``EFs_ref = 'bulk'``) hold the carriers at their bulk
  densities.  Finite surface recombination is set per carrier by
  ``carrier_surface_velocity_left_cm_s`` / ``_right_cm_s``.
* **Schottky contacts** (``EFs_ref = 'Ec'`` or ``'Ev'``) pin the band edge
  at the barrier height.  With ``schottky_thermionic_emission_contact`` the
  band carriers there cross by thermionic emission (Crowell and Sze; see
  the Schottky diode benchmark), with image-force lowering from
  ``schottky_ifl_eps_r``.  Localized carriers cannot enter the metal and
  keep an explicit velocity.
* **Barriers for either carrier at either face**: ``schottky_barriers``
  (``'left electron'``, ``'left hole'``, ``'right electron'``,
  ``'right hole'``).  Each barrier can have its post-processed WKB leakage
  (``schottky_tunneling_mass``), tunneling fed back into the solution
  (``schottky_tunneling_feedback``), and traps near the contact that trade
  carriers with the metal through the barrier
  (``schottky_trap_tunneling_reactions``).
* **Mobile defects at a contact** pile up against it when the contact does
  not take their element; with ``site_exclusion_site_types`` their density
  cannot exceed the site density.

Changing a barrier
------------------

Measured barriers often differ from the ideal metal-semiconductor value.
In KROGER a Schottky barrier changes in one of two ways only, so that no
effect is counted twice:

* its **height** (``EFs_left_eV`` / ``EFs_right_eV``), and
* an **interface dipole**: a sheet species of ``conditions.interfaces``
  with ``dipole_separation_nm``, ``dipole_charge_e`` and ``dipole_eps_r``
  adds a potential step :math:`q\,q_d\,n\,d/(\varepsilon_0\varepsilon_r)`
  across its face, at either face.  The sign is the same at both faces:
  :math:`d > 0` puts the positive ends toward +x, and the potential is
  higher on that side.  So :math:`d > 0` lowers the barrier at the left
  contact by the step and raises the barrier at the right face by it.

Charge held in contact states without a dipole does not move the barrier;
it acts as a path for capture and recombination.

Image potential
---------------

A charge near a metal is attracted by its own image, which lowers a
Schottky barrier and pulls charged defects toward the contact.  With
``image_potential_flag = 'On'`` (default ``'Off'``;
``pykroger.d3rp.image_potential``) every charged species near a Schottky
contact, band carriers and defects alike, feels its image in the metal:
:math:`E = -Z^2 q/(16\pi\epsilon_0\epsilon_r \max(d, d_c))`, with
:math:`\epsilon_r` = ``schottky_ifl_eps_r`` for band carriers and
``eps_r`` for defects and :math:`d_c` = ``image_potential_cutoff_nm``
(default 0.2 nm).  The energy enters the bands like the position-dependent
bands of layers, sets the concentrations at the contact node, and moves the
trap levels of trap-assisted tunneling, Hurkx and Poole-Frenkel by the
image energies of the trap's own charge states.  It does not change the
barrier height: for the band electrons it is the same Schottky lowering as
the thermionic contact's field-based one (see the Schottky diode with image
potential page of the analytical benchmarks).  The well goes as
:math:`Z^2`: a charge-3 ion in :math:`\epsilon_r` = 10 sits 1.6 eV deep at
0.2 nm, so mobile ions collect at the metal.

States and species on faces and layer boundaries
------------------------------------------------

Real surfaces and interfaces hold electronic states and adsorbed species
that bulk databases do not describe.  These are given as sheet densities
on a plane.

* ``interface_defects``: electronic states as sheet densities (amphoteric,
  donor or acceptor, spread over an energy range) at the left contact
  (``location = 'left'``), at the back face (``'right'``) or on a boundary
  between two layers.  They capture and emit carriers with detailed
  balance, and at either contact may exchange with that contact's metal
  (``metal_exchange_rate_s``).  The metal of the right contact has its
  Fermi level moved by the device voltage, so the exchange there follows
  the bias.  Their charge enters Poisson's equation at
  their node.  In a steady-state run (``steady_state``) their occupancies
  are unknowns of the steady equations, with the total of each energy bin
  held, so Newton solves them directly (tests/test_d3rp_steady_interface_states.py).
  States and dipoles at the back face behave as the mirror image of the
  same states and dipoles at the front: a diode turned round, with its
  Schottky contact, states and dipole moved to the right face and the bias
  reversed, gives the same potential, occupancies and current read from
  the other end (tests/test_d3rp_back_face_interfaces.py; MATLAB
  ``examples/E44_back_face_interfaces.m``).  An interfacial layer stays at
  the left contact only.
* ``interfaces``: chemical species on a face or a layer boundary, made and
  removed by reactions with the bulk species at the face (``X@face``), the
  band carriers there (``e^{-}@face``), the sheet itself (``S@sheet``) and
  the reservoir beyond it (``El@metal``, ``El@ambient``, ``e^{-}@metal``).
  Every reaction must balance atoms, sites and charge; the checker names
  what does not.  Back rates follow from the standard energies by detailed
  balance unless a reaction is marked ``irreversible``.  On a boundary
  between layers the bulk species of each side are named separately (next
  section).  In a steady-state run the sheet densities are unknowns of the
  steady equations: each total that the reactions conserve, such as the
  occupants of a site, is held at its start value, so Newton solves them
  directly (tests/test_d3rp_steady_interface_states.py).  A reaction that
  moves a bulk species held by a conservation law of the bulk falls back to
  pseudo-transient time integration.

Sheet species and reactions at a layer boundary
-----------------------------------------------

An ``interfaces`` entry can also sit on the boundary between two layers,
with sheet species, reactions and rules for which species may cross.

A heterojunction can hold adsorbed or segregated species, traps that
exchange carriers with both sides, or a barrier that some defects cannot
cross by plain diffusion.  These need the bulk species on each side to be
named separately, because the two sides have different bands and, with
layer databases, different species.

* **Where.**  ``location = k`` puts the entry on the boundary between layers
  k and k+1 (counted from the front, from 1).  The reservoir must be
  ``'none'``.
* **Which side.**  A reaction names a bulk species of the front layer as
  ``X@front`` and one of the back layer as ``X@back``; ``X@face`` is for the
  faces only.  ``h^{+}@front`` is the hole density in the last node of the
  front layer, ``h^{+}@back`` that in the first node of the back layer.
  Each term takes the bands and the database of its own side, so a trap
  that exchanges holes with the front layer, the back layer or both reaches
  the same equilibrium: the band offset enters both sides consistently.
* **Crossing rules.**  ``blocked_species`` lists bulk species that cross the
  boundary only through the entry's reactions: drift and diffusion across
  the boundary face are switched off for them.  A velocity reaction
  ``X@front -> X@back`` then sets the crossing rate.  A fast one gives the
  same result as unblocked drift and diffusion; a slow one keeps each
  layer's amount.  Species that move by mediated diffusion cannot be
  blocked.
* **Currents.**  What the reactions move across the boundary is added to
  the flux of that face in the results, so the currents and the
  conservation checks see a continuous current.
* **Not allowed here.**  Dipole sheet species (a dipole between two layers
  is given in an interface file and steps the electron affinity), carriers
  at the metal, and the image potential together with interface reactions.
  The steady state with blocked species falls back to pseudo-transient
  time integration and says why.

Checks: tests/test_d3rp_layer_boundary_interfaces.py and MATLAB
``examples/E45_layer_boundary_interfaces.m`` (the Jacobian against finite
differences; the same equilibrium from either side; fast and slow
crossing; continuous currents; the checker's messages; interface files on
a boundary; MATLAB and Python agree to 5e-10).

Boundaries between layers
-------------------------

A heterostructure joins layers of different materials or doping.
Carriers and defects cross a layer boundary by drift and diffusion like
anywhere else.  The mesh puts a node on every boundary and refines there.
A layered wafer has both faces (no symmetric half) and no surface growth.
Layers usually name materials ("Files and structures"), and each may use
its own databases.

A layer may also give its own bands and permittivity directly:
``electron_affinity_eV``, ``band_gap_eV``, ``Nc_cm3``, ``Nv_cm3`` and
``eps_r``, each a number or a ``[front, back]`` pair for a graded layer
(linear in depth; ``Nc`` and ``Nv`` linear in their logarithm).  A layer
that leaves a field out keeps the material value; an affinity is measured
against the material's own, ``conditions.electron_affinity_eV``.  The
values are those at ``conditions.TRef``, and the temperature dependence of
the material bands carries over to every layer.  The conduction band
follows the affinity (vacuum level continuous, Anderson's rule), the
valence band follows it and the gap, and every defect level follows the
local valence band, so the bulk state of each layer, its quasi-Fermi
levels and detailed balance all hold with the local bands.  Poisson's
equation uses the permittivity of each face, so the displacement is
continuous at an abrupt step.  Drift-diffusion takes an abrupt band step
over the first cell past the boundary; with
``conditions.heterojunction_thermionic_flag = 'On'`` (default ``'Off'``)
the band carriers cross each boundary by thermionic emission from the
higher side instead.  See the heterojunction and graded-gap pages of the
analytical benchmarks.

Trap-assisted tunneling, field-enhanced emission and Poole-Frenkel
lowering use the local trap levels.  Interface states at a boundary follow
the bands of their node: each depth is measured from the conduction band
there, and the reactions of an interface entry on a boundary follow the
bands of each side.  Position-dependent bands do not work yet with
precipitates or surface growth; the run stops and names the feature.  Interface files (next section) are the usual way to put states,
dipoles and a transport model on a boundary.  A layer with
``insulator_flag = 'On'`` is an insulator (see the MOS capacitor page).
Not yet available: tunneling through internal barriers.

Interface files
---------------

The same pair of materials can meet in different ways (another
orientation, another process), with different dipoles, states and
transport.  So each specific interface is described by its own file.  An
interface file (format ``KROGER interface 1``,
``pykroger.d3rp.interface_files``; MATLAB ``D3RP_interface_*.m``) describes
one specific interface: the materials on either side (``materials``, front
then back; at a contact the outer side is the metal or the ambient), its
``orientation`` and ``termination``, its fixed ``dipoles``, its electronic
``states`` (entries of ``interface_defects`` without a location), its sheet
species, reactions and ``blocked_species`` (the fields of an ``interfaces``
entry; ``blocked_species`` between layers only), and its ``transport``.  The same two materials
with another orientation or termination are another interface, with a file
of its own.

There is no band offset field.  The band offset between two layers is the
difference of the electron affinities of their materials plus the step of
the interface's fixed dipoles.  Each dipole entry gives the number of
dipoles per area (``count_cm2``) and the length of each (``separation_nm``,
positive with the positive charge toward the back side) as separate inputs,
with the charge of each end (``charge_e``, default 1) and the permittivity
across it (``eps_r``, default that of the back side).  One dipole is one
positive and one negative charge, and the step is
:math:`N q q_e d/(\varepsilon_0\varepsilon_r)`, electrons on the side of
the positive charges being lower.  The running offset also moves with the
charge of the interface states.

``conditions.layer_interfaces`` places interfaces: each entry names one
(``interface``) and its ``location``: ``'left'``, ``'right'`` or a pair of
neighbouring layer names.  The layers must name materials, and the
materials of each interface are checked against those of the layers on
either side before the run (an interface placed the other way round is used
with its dipoles reversed).  Between two layers the default transport is
thermionic emission over the band step, only across that boundary;
``transport = {'model': 'drift_diffusion'}`` turns it off.  Its sheet
species, reactions and blocked species become one ``interfaces`` entry at
that boundary; placed the other way round, ``X@front`` and ``X@back`` swap
in its reactions.  At either
contact the states and dipoles go on that contact (a fixed dipole is a
dipole sheet species with no reactions; its permittivity defaults to that
of the semiconductor at the contact).

At either contact ``transport`` says how the carriers cross into the metal.
``'thermionic'`` (the default model when ``transport`` is given; a
Schottky contact only, ``EFs_ref`` ``'Ec'`` or ``'Ev'`` at that side): the
band carriers cross by thermionic emission over the image-force lowered
barrier, with ``richardson_A_cm2K2`` and ``richardson_hole_A_cm2K2``
(default :math:`120.17\,m^*_{th}` A/cm²/K²) and ``image_force_eps_r``
(needed, here or in the conditions); localized carriers there take their
velocity from ``surface_velocity_cm_s`` (NaN for the band carriers).
``'equilibrium'``: the carriers at the contact node are held at their
equilibrium with the metal.  ``'surface_velocity'``: each carrier
exchanges with the metal at its velocity in ``surface_velocity_cm_s``.
The file's transport turns ``schottky_thermionic_emission_contact`` on at
that contact only (a ``[left, right]`` pair) or sets
``carrier_surface_velocity_<side>_cm_s``; the conditions must not give the
same contact's transport too, and a Richardson constant or image-force
permittivity is one value for both contacts.  A contact interface without
``transport`` keeps the transport of the conditions, and the barrier
height stays in the conditions (``EFs_left_eV``, ``EFs_right_eV``).
The problem names its files in ``problem.interface_files`` (or a script
passes them in memory as ``interfaces``), and the results record holds a
copy of every interface used.  See the gallery page "Interface files: one
pair of materials, two orientations".
