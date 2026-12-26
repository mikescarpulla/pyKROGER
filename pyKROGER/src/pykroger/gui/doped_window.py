"""KROGER: import from doped (the converter window).

    python -m pykroger.gui.doped [doped file or recipe]     (or pykroger-doped)

turns the output of doped (Kavanagh et al.: a DefectThermodynamics JSON
file, or a dict of DefectEntry objects) into a KROGER defect database and a
KROGER material file.  Reading the doped file needs doped installed (pip
install doped); everything after that works from the extract
(pykroger.doped_import.extract), so a saved recipe reopens without doped.

The window does automatically what doped settles (formation energies,
charge states, degeneracies, site densities, band gap, dielectric
constant, effective densities of states from the bulk DOS) and then asks,
on its tabs, for what doped does not give:

  1 Start             what was read, what is still needed, and what doped
                      gives on migration and complexes
  2 Reference energies elemental reference energies (eV/atom) doped did not store
  3 Defects           KROGER names, which charge states to keep, merging of
                      doped groups, diffusion (D0, Em; doped computes no
                      migration barriers)
  4 Migration (NEB)   Em from NEB results (atomate2 / emmet, pymatgen
                      NEBAnalysis or a VASP NEB folder, pymatgen-analysis-
                      diffusion MigrationGraph; pykroger.gui.migration_tab):
                      each hop matched to a defect and charge state
  5 Sites             interstitial sites per primitive cell
  6 Complexes         the two constituents of each complex (KROGER forms a
                      complex A-B from A + B in rxns_generate) and its
                      binding energies against them; complexes doped did
                      not compute, from constituents and binding energies
  7 Host material     band, carrier and lattice values for the material file
  8 Check and save    build, compare with doped's concentrations, save

Every field says what kind of value it takes and shows an example; numbers
and vectors use the MATLAB notation of the other KROGER windows
(pykroger.gui.typed_fields).  All choices are kept in a recipe (format
"KROGER doped recipe 1"), saved with the outputs, from which
``python -m pykroger.doped_import recipe.json`` rebuilds them.
"""

import os
import tkinter as tk
from tkinter import ttk

import numpy as np

from ..doped_import import convert
from ..doped_import.extract import load_extract, read_any, save_extract
from ..io import save_defects
from .migration_tab import MigrationTabMixin
from .typed_fields import TypedField, value_text
from .widgets import Window, tk_root, tooltip

QUESTIONS_TEXT = (
    'Does doped compute migration paths or barriers?  No.  doped writes linearly interpolated structures between two '
    'defect configurations (doped.utils.configurations: start paths for NEB and configuration-coordinate '
    'calculations), but the NEB runs and the barriers come from outside doped.  Give D0 and Em for each mobile defect '
    'on the Defects tab, or read Em from NEB results (atomate2, pymatgen, pymatgen-analysis-diffusion) on the '
    'Migration tab; defects you leave at D0 = 0 are immobile.\n\n'
    'Does doped say which defects make up a complex?  No, not for doped\'s own files: doped 3.2 generates and parses '
    'point defects only (vacancies, substitutions, interstitials); complexes are on its development list.  A complex '
    'built with pymatgen\'s DefectComplex keeps its parts, and those are used.  Otherwise this window proposes the '
    'pairs of defects whose atoms add up to those of the complex, and you choose the pair on the Complexes tab.  The '
    'binding energy of a complex is always given against the two constituents you choose.')

MATERIAL_FIELDS = (
    # field, kind, units, count, help
    ('name', 'text', '', None, 'Material name (the layers of a D3RP problem name it).'),
    ('description', 'text', '', None, 'One line on what this material file holds.'),
    ('sources', 'text', '', None, 'Where the values come from (the doped calculation, papers).'),
    ('TRef', 'positive', 'K', None, 'Temperature at which EgRef, NcRef and NvRef are given.'),
    ('EgRef', 'positive', 'eV', None, 'Band gap at TRef (doped gives the gap of its calculation).'),
    ('EvRef', 'number', 'eV', None, 'VBM at TRef on the energy scale of the formation energies (0: the doped VBM).'),
    ('NcRef', 'positive', 'cm^-3', None, 'Effective conduction-band density of states at TRef (from the doped bulk DOS '
                                         'when the file has one).'),
    ('NvRef', 'positive', 'cm^-3', None, 'Effective valence-band density of states at TRef.'),
    ('T_dep_bands_flag', 'choice', '', None, 'On: Varshni band gap and T^1.5 densities of states; Off: the TRef values '
                                             'at every temperature.'),
    ('Eg0', 'positive', 'eV', None, 'Band gap at 0 K (Varshni).'),
    ('varshini_a', 'nonnegative', 'eV/K', None, 'Varshni alpha (0: no temperature dependence).'),
    ('varshini_b', 'positive', 'K', None, 'Varshni beta.'),
    ('EcT_fraction', 'number', '', None, 'Fraction of the gap shrinkage that moves the CBM (the rest moves the VBM).'),
    ('eps_r', 'positive', '', None, 'Static relative permittivity (doped: the trace / 3 of the dielectric tensor of '
                                    'its charge corrections).'),
    ('vibent_T0', 'positive', 'K', None, 'Temperature scale of the per-atom vibrational entropy estimate (about the '
                                         'Debye temperature).'),
    ('lattice_constants_A', 'vector', 'Angstrom', 3, 'a, b, c of the conventional cell (from the doped bulk cell).'),
    ('lattice_angles_deg', 'vector', 'degrees', 3, 'alpha, beta, gamma of the conventional cell.'),
    ('carrier_mu300', 'vector', 'cm^2/Vs', 2, 'Electron and hole mobilities at 300 K, e.g. [1000 80].'),
    ('carrier_mu_Texp', 'vector', '', 2, 'Exponents of the T dependence of the two mobilities, e.g. [-1.5 -1.5].'),
)


class DopedWindow(MigrationTabMixin, Window):
    """The doped to KROGER converter."""

    def __init__(self, path=None, master=None):
        super().__init__('KROGER: import from doped', '1150x780', master)
        self.extract = None
        self.recipe = None
        self.extract_path = ''
        self.db = None
        self.material = None
        self.log = []
        self.check_rows = []
        self.unit_fields = []
        self.defect_fields = {}
        self.complex_fields = {}
        bar = ttk.Frame(self.top)
        bar.pack(fill='x', padx=4, pady=4)
        for text, command, help_text in (
                ('Open doped file...', self.open_doped, 'A doped DefectThermodynamics JSON (.json or .json.gz), a dict '
                                                        'of DefectEntry objects, or a saved extract.'),
                ('Open recipe...', self.open_recipe, 'A recipe saved by this window (its extract is read from the same '
                                                     'folder).'),
                ('Save recipe...', self.save_recipe_dialog, 'Saves every choice made so far (and the extract).')):
            tooltip(ttk.Button(bar, text=text, command=command), help_text).pack(side='left', padx=2)
        self.status = ttk.Label(bar, text='Open a doped file to start.')
        self.status.pack(side='left', padx=12)
        self.notebook = ttk.Notebook(self.top)
        self.notebook.pack(fill='both', expand=True, padx=4, pady=4)
        self.tabs = {}
        for key, title in (('start', '1 Start'), ('refs', '2 Reference energies'), ('defects', '3 Defects'),
                           ('migration', '4 Migration (NEB)'), ('sites', '5 Sites'), ('complexes', '6 Complexes'),
                           ('material', '7 Host material'), ('save', '8 Check and save')):
            frame = ttk.Frame(self.notebook)
            self.notebook.add(frame, text=title)
            self.tabs[key] = frame
        self._build_start_tab()
        self._build_defects_tab()
        self._build_migration_tab()
        self._build_complexes_tab()
        self._build_save_tab()
        if path:
            self.load(path)

    # ------------------------------------------------------------------
    # loading
    # ------------------------------------------------------------------
    def open_doped(self):
        path = self.ask_open('doped file', (('doped JSON', '*.json *.json.gz'), ('all files', '*')))
        if path:
            self.load(path)

    def open_recipe(self):
        path = self.ask_open('Recipe', (('recipe JSON', '*.json'), ('all files', '*')))
        if path:
            self.load_recipe(path)

    def load(self, path):
        """Reads a doped file (or a saved extract, or a recipe) and fills every tab."""
        try:
            with open(path, 'rb') as handle:
                head = handle.read(4096)
            if b'KROGER doped recipe 1' in head:
                self.load_recipe(path)
                return
            self.status.configure(text=f'Reading {os.path.basename(path)} ...')
            self.update_idletasks()
            self.extract = read_any(path)
        except Exception as error:  # reported in the window
            self.error(f'Could not read {path}: {error}')
            self.status.configure(text='Open a doped file to start.')
            return
        self.extract_path = path
        self.recipe = convert.default_recipe(self.extract, path)
        self.refresh()
        if self.neb_extract is not None:
            self.match_neb_again()

    def load_recipe(self, path):
        try:
            recipe = convert.load_recipe(path)
            folder = os.path.dirname(os.path.abspath(path))
            extract_file = recipe.get('extract_file', '')
            candidates = [extract_file, os.path.join(folder, os.path.basename(extract_file))]
            extract = None
            for candidate in candidates:
                if candidate and os.path.exists(candidate):
                    extract = read_any(candidate)
                    self.extract_path = candidate
                    break
            if extract is None:
                raise ValueError(f'the extract {extract_file} named by the recipe was not found')
        except Exception as error:  # reported in the window
            self.error(f'Could not open the recipe {path}: {error}')
            return
        self.extract = extract
        self.recipe = convert.sync_recipe(extract, recipe)
        self._neb_files_for_recipe(path)
        self.refresh()

    def refresh(self):
        host = self.extract['host']
        self.status.configure(text=f"{host['formula']}: {len(self.extract['entries'])} doped entries from "
                                   f"{os.path.basename(self.extract.get('source_file', ''))}")
        self._fill_start()
        self._fill_refs()
        self._fill_units()
        self._fill_sites()
        self._fill_complexes()
        self._fill_material()
        self._fill_migration()

    # ------------------------------------------------------------------
    # 1 start
    # ------------------------------------------------------------------
    def _build_start_tab(self):
        frame = self.tabs['start']
        self.summary = tk.Text(frame, height=22, wrap='word')
        self.summary.pack(fill='both', expand=True, padx=4, pady=4)
        ttk.Label(frame, text='Still needed from you:').pack(anchor='w', padx=4)
        self.needs_list = tk.Listbox(frame, height=8)
        self.needs_list.pack(fill='x', padx=4, pady=4)
        self.needs_list.bind('<Double-1>', self._go_to_need)
        tooltip(self.needs_list, 'Double-click an item to go to its tab.')
        self.needs = []

    def _fill_start(self):
        x = self.extract
        host = x['host']
        lines = [f"Host: {host['formula']} ({host.get('space_group', '')}), primitive cell "
                 f"{host['primitive_volume_A3']:.4g} A^3",
                 f"Band gap {host.get('band_gap_eV')} eV, VBM {host.get('vbm_eV')} eV (doped)",
                 f"Elements: {', '.join(host['all_elements'])}",
                 f"Elemental reference energies (eV/atom): {host.get('el_refs') or 'none in the file'}",
                 f"Chemical potential limits: {', '.join(host.get('chempot_limits') or {}) or 'none in the file'}",
                 f"Bulk sites: {', '.join(s['name'] + ' ' + s['wyckoff'] for s in host['sites'])}"]
        dos = host.get('dos') or {}
        if 'Nc_300K_cm3' in dos:
            lines.append(f"Bulk DOS: Nc = {dos['Nc_300K_cm3']:.3g}, Nv = {dos['Nv_300K_cm3']:.3g} cm^-3 at 300 K "
                         f"(DOS gap {dos['dos_gap_eV']:.3f} eV)")
        else:
            lines.append('Bulk DOS: not in the file (give NcRef and NvRef on the Host material tab)')
        units = convert.units_of(x)
        lines.append(f"{len(x['entries'])} entries in {len(units)} defect groups; doped software {x.get('doped_version')}")
        lines += ['', QUESTIONS_TEXT]
        self.summary.configure(state='normal')
        self.summary.delete('1.0', 'end')
        self.summary.insert('end', '\n'.join(lines))
        self.summary.configure(state='disabled')
        self._fill_needs()

    def _fill_needs(self):
        self.needs = self.missing_items()
        self.needs_list.delete(0, 'end')
        for _tab, text in self.needs:
            self.needs_list.insert('end', text)
        if not self.needs:
            self.needs_list.insert('end', 'Nothing: build and save on the Check and save tab.')

    def missing_items(self):
        """(tab, text) for every input still needed or worth a look."""
        if self.extract is None:
            return []
        items = []
        refs = self.recipe['el_refs']
        for element in self.extract['host']['all_elements']:
            if element not in refs:
                items.append(('refs', f'Reference energy of {element} (eV/atom)'))
        for field in convert.missing_material_inputs(self.recipe):
            items.append(('material', f'Host material: {field}'))
        for name, item in self.recipe['complexes'].items():
            if not all(item['constituents']):
                items.append(('complexes', f'Constituents of the complex {name}'))
        reviewed = self.recipe.setdefault('reviewed_same_species', [])
        for group in convert.same_species_units(self.extract):
            names = sorted({self.recipe['groups'][u]['kroger_name'] for u in group})
            if len(names) > 1 and not any(u in reviewed for u in group):
                items.append(('defects', f"Same species on different sites: {', '.join(names)} (keep apart, or give "
                                         'them one name to merge them)'))
        mobile = [n for n, s in self.recipe['defects'].items() if np.any(np.asarray(s['D0_cm2_s'], dtype=float) > 0)]
        if not mobile:
            items.append(('defects', 'Diffusion: every defect is immobile (doped has no migration barriers; give D0 '
                                     'and Em of the mobile ones, or read Em from NEB results on the Migration tab)'))
        items += self.migration_missing_items()
        return items

    def _go_to_need(self, _event=None):
        selection = self.needs_list.curselection()
        if selection and selection[0] < len(self.needs):
            self.notebook.select(self.tabs[self.needs[selection[0]][0]])

    # ------------------------------------------------------------------
    # 2 reference energies
    # ------------------------------------------------------------------
    def _fill_refs(self):
        frame = self.tabs['refs']
        for child in frame.winfo_children():
            child.destroy()
        ttk.Label(frame, wraplength=900, justify='left', text=(
            'KROGER formation energies are given at EF = VBM with every chemical potential at its elemental reference '
            '(mu = 0 is the element in its standard phase).  doped stores the DFT energies of those phases (el_refs); '
            'give the energy per atom (eV, same DFT set-up as the defect calculations) of any element doped did not '
            'store.')).grid(row=0, column=0, columnspan=2, sticky='w', padx=4, pady=6)
        self.ref_fields = {}
        stored = self.extract['host'].get('el_refs') or {}
        for k, element in enumerate(self.extract['host']['all_elements']):
            source = 'from doped' if element in stored else 'not in the doped file'
            field = TypedField(frame, 1 + 2 * k, f'{element} ({source}):', 'number',
                               self.recipe['el_refs'].get(element), units='eV/atom',
                               example='e.g. -4.4707 (DFT energy per atom of the elemental phase)',
                               on_change=lambda e=element: self._ref_changed(e))
            self.ref_fields[element] = field

    def _ref_changed(self, element):
        field = self.ref_fields[element]
        if field.text().strip() and field.valid():
            self.recipe['el_refs'][element] = field.get()
        else:
            self.recipe['el_refs'].pop(element, None)
        self._fill_needs()

    # ------------------------------------------------------------------
    # 3 defects
    # ------------------------------------------------------------------
    def _build_defects_tab(self):
        frame = self.tabs['defects']
        left = ttk.Frame(frame)
        left.pack(side='left', fill='both', expand=True, padx=4, pady=4)
        columns = ('doped group', 'KROGER name', 'include', 'charges kept', 'D0 (cm2/s)', 'note')
        self.unit_tree = ttk.Treeview(left, columns=columns, show='headings', height=24, selectmode='browse')
        for column, width in zip(columns, (170, 140, 55, 110, 80, 160)):
            self.unit_tree.heading(column, text=column)
            self.unit_tree.column(column, width=width, stretch=True)
        self.unit_tree.pack(fill='both', expand=True)
        self.unit_tree.bind('<<TreeviewSelect>>', lambda _e: self._show_unit())
        ttk.Label(left, wraplength=560, justify='left', text=(
            'Each row is a doped defect group (its charge states and metastable configurations; a group doped made on '
            'two inequivalent sites is split by site).  Give two rows the same KROGER name to merge them into one '
            'defect: the lowest-energy configuration of each charge state is kept.')).pack(anchor='w', pady=4)
        self.unit_panel = ttk.Frame(frame)
        self.unit_panel.pack(side='left', fill='both', expand=True, padx=4, pady=4)

    def _fill_units(self, select=None):
        self.unit_tree.delete(*self.unit_tree.get_children())
        flags = {u for group in convert.same_species_units(self.extract) for u in group}
        for unit in convert.units_of(self.extract):
            item = self.recipe['groups'][unit]
            name = item['kroger_name']
            settings = self.recipe['defects'].get(name, {})
            note = 'same species elsewhere' if unit in flags else ''
            if name in self.recipe['complexes']:
                note = 'complex' + (': choose constituents' if not all(self.recipe['complexes'][name]['constituents'])
                                    else '')
            self.unit_tree.insert('', 'end', iid=unit, values=(
                unit, name, 'yes' if item['include'] else 'no', value_text(settings.get('charges', []), 'integer_vector'),
                value_text(settings.get('D0_cm2_s', ''), 'vector') if settings else '', note))
        if select and self.unit_tree.exists(select):
            self.unit_tree.selection_set(select)

    def selected_unit(self):
        selection = self.unit_tree.selection()
        return selection[0] if selection else None

    def _show_unit(self):
        unit = self.selected_unit()
        for child in self.unit_panel.winfo_children():
            child.destroy()
        if unit is None:
            return
        item = self.recipe['groups'][unit]
        panel = self.unit_panel
        ttk.Label(panel, text=f'doped group: {unit}', font=('TkDefaultFont', 10, 'bold')).grid(row=0, column=0,
                                                                                            columnspan=2, sticky='w')
        self.unit_fields = {
            'include': TypedField(panel, 1, 'Include:', 'bool', item['include'],
                                  help_text='Leave this group out of the KROGER database.'),
            'name': TypedField(panel, 3, 'KROGER name:', 'name', item['kroger_name'],
                               help_text='The name of the defect in KROGER, without its charge (KROGER adds ^{+1}, '
                                         '^{0}, ... to each charge state).  The same name as another row merges them.'),
        }
        name = item['kroger_name']
        settings = self.recipe['defects'].get(name)
        row = 5
        entries = convert.entries_of(self.extract, self.recipe, name) if item['include'] else \
            convert.units_of(self.extract)[unit]
        table = ttk.Treeview(panel, columns=('entry', 'q', 'Eform', 'g_spin', 'g_orient', 'mult'), show='headings',
                             height=min(8, max(3, len(entries))))
        for column, width, title in (('entry', 170, 'doped entry'), ('q', 40, 'q'), ('Eform', 90, 'Eform (eV)'),
                                     ('g_spin', 55, 'g_spin'), ('g_orient', 60, 'g_orient'), ('mult', 50, 'mult')):
            table.heading(column, text=title)
            table.column(column, width=width)
        for i in entries:
            entry = self.extract['entries'][i]
            try:
                E = f'{convert.formation_energy(self.extract, self.recipe, entry):.4f}'
            except ValueError:
                E = 'needs el_refs'
            table.insert('', 'end', values=(entry['doped_name'], entry['charge'], E, f"{entry['spin_degeneracy']:g}",
                                            f"{entry['orientational_degeneracy']:g}", f"{entry['multiplicity']:g}"))
        table.grid(row=row, column=0, columnspan=2, sticky='ew', pady=4)
        tooltip(table, 'Formation energy at EF = VBM and every chemical potential at its elemental reference.  When '
                       'two entries share a charge state, the lowest is kept.')
        row += 1
        self.defect_fields = {}
        if settings is not None:
            n = len(settings['charges'])
            self.defect_fields = {
                'charges': TypedField(panel, row, 'Charge states kept:', 'integer_vector', settings['charges'],
                                      help_text='Which charge states of the defect go into KROGER.'),
                'D0_cm2_s': TypedField(panel, row + 2, 'D0:', 'vector', settings['D0_cm2_s'], units='cm^2/s', count=n,
                                       example='one number for all charge states or one per kept charge state; 0 = '
                                               'immobile',
                                       help_text='Diffusion prefactor, D = D0 exp(-Em/kT).  doped computes no '
                                                 'migration; take it from NEB or experiment.'),
                'Em_eV': TypedField(panel, row + 4, 'Em:', 'vector', settings['Em_eV'], units='eV', count=n,
                                    example='one number for all charge states or one per kept charge state',
                                    help_text='Migration barrier.'),
                'mediator': TypedField(panel, row + 6, 'Diffusion mediator:', 'text', settings.get('mediator', ''),
                                       optional=True, example='a charge state or defect name, e.g. V_{Cd}^{-2}',
                                       help_text='Used only with conditions.mediated_diffusion_flag = On.'),
                'relax_parent': TypedField(panel, row + 8, 'Relaxed form of:', 'choice',
                                           settings.get('relax_parent', ''),
                                           choices=[''] + [d for d in convert.defect_names(self.recipe) if d != name],
                                           help_text='This defect is a relaxed configuration of the chosen one '
                                                     '(rxns_generate adds relaxation reactions).'),
                'note': TypedField(panel, row + 10, 'Note:', 'text', settings.get('note', ''), optional=True,
                                   example='where the diffusion values come from'),
            }
            row += 12
        ttk.Button(panel, text='Apply', command=self.apply_unit).grid(row=row, column=1, sticky='e', pady=6)
        panel.columnconfigure(1, weight=1)

    def apply_unit(self):
        """Stores the fields of the selected group and its defect in the recipe."""
        unit = self.selected_unit()
        if unit is None:
            return False
        fields = list(self.unit_fields.values()) + list(self.defect_fields.values())
        bad = [f for f in fields if not f.valid()]
        if bad:
            self.error(f'{bad[0].label_text} {bad[0].message.cget("text")}')
            return False
        old_name = self.recipe['groups'][unit]['kroger_name']
        if self.defect_fields and old_name in self.recipe['defects']:
            settings = self.recipe['defects'][old_name]
            for key in ('charges', 'D0_cm2_s', 'Em_eV'):
                value = self.defect_fields[key].get()
                settings[key] = [int(v) for v in value] if key == 'charges' else \
                    (float(value[0]) if np.size(value) == 1 else [float(v) for v in value])
            for key in ('mediator', 'relax_parent', 'note'):
                settings[key] = self.defect_fields[key].get() or ''
        if any(unit in group for group in convert.same_species_units(self.extract)):
            reviewed = self.recipe.setdefault('reviewed_same_species', [])
            if unit not in reviewed:
                reviewed.append(unit)
        self.recipe['groups'][unit]['include'] = self.unit_fields['include'].get()
        self.recipe = convert.rename_unit(self.extract, self.recipe, unit, self.unit_fields['name'].get())
        self.recipe = convert.sync_recipe(self.extract, self.recipe)
        self._fill_units(select=unit)
        self._fill_complexes()
        self._fill_needs()
        self._show_unit()
        return True

    # ------------------------------------------------------------------
    # 4 sites
    # ------------------------------------------------------------------
    def _fill_sites(self):
        frame = self.tabs['sites']
        for child in frame.winfo_children():
            child.destroy()
        ttk.Label(frame, wraplength=900, justify='left', text=(
            'Site types of the KROGER database (cs_num_each_site) and their densities (num_sites of the material).  '
            'Bulk sites are the symmetry classes of the bulk primitive cell.  Each interstitial site type needs a '
            'number of sites per primitive cell; it sets num_sites, and the configurational degeneracy of each '
            'interstitial absorbs doped\'s multiplicity, so the prefactors equal doped\'s whatever number you give.  '
            'It matters only where sites fill up (site blocking).')).grid(row=0, column=0, columnspan=2, sticky='w',
                                                                           padx=4, pady=6)
        row = 1
        for site in self.extract['host']['sites']:
            ttk.Label(frame, text=f"{site['name']}: Wyckoff {site['wyckoff']}, {site['multiplicity']} per primitive "
                                  f"cell, {site['density_cm3']:.4g} cm^-3").grid(row=row, column=0, columnspan=2,
                                                                                 sticky='w', padx=4)
            row += 1
        self.site_fields = {}
        for label, per_cell in self.recipe['interstitial_sites_per_cell'].items():
            field = TypedField(frame, row, f'{label}:', 'positive', per_cell, units='sites per primitive cell',
                               example='e.g. 1 (one such site per primitive cell)',
                               on_change=lambda key=label: self._site_changed(key))
            self.site_fields[label] = field
            row += 2

    def _site_changed(self, label):
        field = self.site_fields[label]
        if field.valid():
            self.recipe['interstitial_sites_per_cell'][label] = field.get()

    # ------------------------------------------------------------------
    # 5 complexes
    # ------------------------------------------------------------------
    def _build_complexes_tab(self):
        frame = self.tabs['complexes']
        top = ttk.Frame(frame)
        top.pack(fill='both', expand=True, padx=4, pady=4)
        left = ttk.Frame(top)
        left.pack(side='left', fill='y')
        ttk.Label(left, text='Complexes:').pack(anchor='w')
        self.complex_list = tk.Listbox(left, height=14, width=30, exportselection=False)
        self.complex_list.pack(fill='y')
        self.complex_list.bind('<<ListboxSelect>>', lambda _e: self._show_complex())
        ttk.Button(left, text='Remove added complex', command=self.remove_added_complex).pack(fill='x', pady=4)
        self.complex_panel = ttk.Frame(top)
        self.complex_panel.pack(side='left', fill='both', expand=True, padx=8)
        add = ttk.LabelFrame(frame, text='Add a complex doped did not compute (from its constituents and binding '
                                         'energies)')
        add.pack(fill='x', padx=4, pady=4)
        self.add_panel = add

    def complex_names(self):
        return list(self.recipe['complexes']) + [c['name'] for c in self.recipe['added_complexes']]

    def _base_database(self):
        """The database of the doped defects (no added complexes), for constituent energies; None if not buildable."""
        recipe = dict(self.recipe)
        recipe['added_complexes'] = []
        try:
            db, _material, _log = convert.build(self.extract, recipe)
        except ValueError:
            return None
        return db

    def _fill_complexes(self):
        self.complex_list.delete(0, 'end')
        for name in self.complex_names():
            self.complex_list.insert('end', name)
        for child in self.complex_panel.winfo_children():
            child.destroy()
        self._fill_add_panel()

    def selected_complex(self):
        selection = self.complex_list.curselection()
        names = self.complex_names()
        return names[selection[0]] if selection and selection[0] < len(names) else None

    def _show_complex(self, name=None):
        name = name or self.selected_complex()
        for child in self.complex_panel.winfo_children():
            child.destroy()
        if name is None:
            return
        panel = self.complex_panel
        added = next((c for c in self.recipe['added_complexes'] if c['name'] == name), None)
        db = self._base_database()
        if db is None:
            ttk.Label(panel, text='Give the reference energies first (tab 2).').grid(row=0, column=0)
            return
        if added is not None:
            work = dict(self.recipe)
            try:
                db, _m, _l = convert.build(self.extract, work)
            except ValueError as error:
                ttk.Label(panel, text=str(error), foreground='red3', wraplength=600).grid(row=0, column=0)
                return
        constituents = added['constituents'] if added else self.recipe['complexes'][name]['constituents']
        ttk.Label(panel, text=name, font=('TkDefaultFont', 10, 'bold')).grid(row=0, column=0, columnspan=3, sticky='w')
        candidates = convert.complex_candidates(db, name) if name in db.defect_names else []
        ttk.Label(panel, wraplength=640, justify='left', text=(
            'KROGER complexes have two constituents A and B: rxns_generate forms the complex by A + B -> AB and '
            'dissociates it by the back reaction, so the binding energy of each reaction is '
            'Eform(A^qA) + Eform(B^qB) - Eform(AB^q) with qA + qB = q.  Choose the pair against which the binding '
            'energy is defined; the suggested pairs are those whose atoms add up to the complex.')).grid(
            row=1, column=0, columnspan=3, sticky='w', pady=4)
        all_names = [d for d in db.defect_names if d != name]
        ttk.Label(panel, text='Suggested pairs:').grid(row=2, column=0, sticky='nw')
        pairs = tk.Listbox(panel, height=min(6, max(2, len(candidates))), width=40, exportselection=False)
        for pair in candidates:
            pairs.insert('end', f'{pair[0]} + {pair[1]}')
        if not candidates:
            pairs.insert('end', '(no pair of defects in the database adds up to this complex)')
        pairs.grid(row=2, column=1, sticky='w')
        box_a = ttk.Combobox(panel, values=all_names, state='readonly', width=26)
        box_b = ttk.Combobox(panel, values=all_names, state='readonly', width=26)
        box_a.set(constituents[0])
        box_b.set(constituents[1])
        ttk.Label(panel, text='Constituent A:').grid(row=3, column=0, sticky='w')
        box_a.grid(row=3, column=1, sticky='w')
        ttk.Label(panel, text='Constituent B:').grid(row=4, column=0, sticky='w')
        box_b.grid(row=4, column=1, sticky='w')
        message = ttk.Label(panel, text='', wraplength=640, justify='left')
        message.grid(row=5, column=0, columnspan=3, sticky='w')
        table = ttk.Treeview(panel, columns=('complex', 'A', 'B', 'Eb', 'lowest'), show='headings', height=8)
        for column, width, title in (('complex', 150, 'complex'), ('A', 150, 'A'), ('B', 150, 'B'),
                                     ('Eb', 110, 'binding energy (eV)'), ('lowest', 160, 'lowest-energy pair')):
            table.heading(column, text=title)
            table.column(column, width=width)
        table.grid(row=6, column=0, columnspan=3, sticky='ew', pady=4)
        self.complex_fields = {'A': box_a, 'B': box_b, 'table': table, 'message': message, 'name': name}

        def choose_pair(_event=None):
            selection = pairs.curselection()
            if selection and selection[0] < len(candidates):
                box_a.set(candidates[selection[0]][0])
                box_b.set(candidates[selection[0]][1])
                show_table()
        pairs.bind('<<ListboxSelect>>', choose_pair)
        box_a.bind('<<ComboboxSelected>>', lambda _e: show_table())
        box_b.bind('<<ComboboxSelected>>', lambda _e: show_table())

        def show_table():
            table.delete(*table.get_children())
            A, B = box_a.get(), box_b.get()
            if not A or not B:
                message.configure(text='Choose both constituents.', foreground='red3')
                return
            dm = np.asarray(db.cs_dm[db.cs_indices_lo[db.defect_names.index(A)]]) + \
                np.asarray(db.cs_dm[db.cs_indices_lo[db.defect_names.index(B)]])
            target = np.asarray(db.cs_dm[db.cs_indices_lo[db.defect_names.index(name)]])
            if not np.allclose(dm, target):
                message.configure(text=f'The atoms of {A} and {B} do not add up to those of {name}; choose another '
                                       'pair.', foreground='red3')
                return
            message.configure(text='Binding energies against this pair (positive: bound).', foreground='gray30')
            for row in convert.complex_binding_energies(db, name, A, B):
                table.insert('', 'end', values=(row['complex'], row['A'], row['B'], f"{row['binding_energy_eV']:.4f}",
                                                'yes' if row['lowest_pair'] else ''))
        show_table()
        if added is None:
            ttk.Button(panel, text='Use this pair', command=self.apply_complex).grid(row=7, column=2, sticky='e')

    def apply_complex(self):
        """Stores the chosen constituents of the shown complex."""
        fields = self.complex_fields
        if not fields:
            return False
        name, A, B = fields['name'], fields['A'].get(), fields['B'].get()
        db = self._base_database()
        if db is None or not A or not B:
            self.error('Choose both constituents (and give the reference energies first).')
            return False
        if [A, B] not in convert.complex_candidates(db, name) and [B, A] not in convert.complex_candidates(db, name):
            self.error(f'The atoms of {A} and {B} do not add up to those of {name}.')
            return False
        self.recipe['complexes'][name]['constituents'] = [A, B]
        self._fill_needs()
        self._fill_units()
        return True

    def _fill_add_panel(self):
        panel = self.add_panel
        for child in panel.winfo_children():
            child.destroy()
        names = convert.defect_names(self.recipe) + [c['name'] for c in self.recipe['added_complexes']]
        ttk.Label(panel, text='Constituent A:').grid(row=0, column=0, sticky='w', padx=3)
        self.add_A = ttk.Combobox(panel, values=names, state='readonly', width=26)
        self.add_A.grid(row=0, column=1, sticky='w', padx=3)
        ttk.Label(panel, text='Constituent B:').grid(row=0, column=2, sticky='w', padx=3)
        self.add_B = ttk.Combobox(panel, values=names, state='readonly', width=26)
        self.add_B.grid(row=0, column=3, sticky='w', padx=3)
        self.add_A.bind('<<ComboboxSelected>>', lambda _e: self._propose_complex_name())
        self.add_B.bind('<<ComboboxSelected>>', lambda _e: self._propose_complex_name())
        inner = ttk.Frame(panel)
        inner.grid(row=1, column=0, columnspan=4, sticky='ew')
        self.add_fields = {
            'name': TypedField(inner, 0, 'Complex name:', 'name', '', example='e.g. Cl_{Te}-V_{Cd}'),
            'charges': TypedField(inner, 2, 'Complex charge states:', 'integer_vector', None,
                                  example='e.g. [0 -1]'),
            'constituent_charges': TypedField(inner, 4, 'Constituent charges [qA qB]:', 'matrix', None,
                                              example='one row per complex charge state, qA + qB = q, e.g. '
                                                      '[1 -1; 1 -2]; "Fill lowest pairs" fills it'),
            'binding_energy_eV': TypedField(inner, 6, 'Binding energies:', 'vector', None, units='eV',
                                            example='one per charge state (or one for all), against those '
                                                    'constituent charge states; positive = bound'),
            'spin_degeneracy': TypedField(inner, 8, 'Spin degeneracy:', 'vector', 1, example='1 or one per charge state'),
            'orientations': TypedField(inner, 10, 'Orientations:', 'positive', 1,
                                       example='number of distinct orientations per site, e.g. 4 for a nearest-neighbour '
                                               'pair in zinc blende'),
            'D0_cm2_s': TypedField(inner, 12, 'D0:', 'vector', 0, units='cm^2/s', example='0 = immobile'),
            'Em_eV': TypedField(inner, 14, 'Em:', 'vector', 0, units='eV'),
            'note': TypedField(inner, 16, 'Note / source:', 'text', '', optional=True),
        }
        buttons = ttk.Frame(panel)
        buttons.grid(row=2, column=0, columnspan=4, sticky='e')
        ttk.Button(buttons, text='Fill lowest pairs', command=self.fill_lowest_pairs).pack(side='left', padx=3)
        ttk.Button(buttons, text='Add complex', command=self.add_complex).pack(side='left', padx=3)

    def _propose_complex_name(self):
        A, B = self.add_A.get(), self.add_B.get()
        if A and B and not self.add_fields['name'].text().strip():
            self.add_fields['name'].set(f'{A}-{B}')

    def fill_lowest_pairs(self):
        db = self._base_database()
        A, B = self.add_A.get(), self.add_B.get()
        if db is None or not A or not B or not self.add_fields['charges'].valid():
            self.error('Choose A and B and give the complex charge states first.')
            return
        charges = list(self.add_fields['charges'].get())
        pairs = convert.lowest_constituent_pairs(db, A, B, charges)
        if any(p is None for p in pairs):
            bad = [q for q, p in zip(charges, pairs) if p is None]
            self.error(f'No charge states of {A} and {B} add up to {bad}.')
            return
        self.add_fields['constituent_charges'].set(np.asarray(pairs, dtype=float))

    def add_complex(self):
        """Adds the complex of the form to the recipe (checked by building)."""
        A, B = self.add_A.get(), self.add_B.get()
        if not A or not B:
            self.error('Choose constituents A and B.')
            return False
        charges_field = self.add_fields['charges']
        if not charges_field.valid():
            self.error(f'Complex charge states: {charges_field.message.cget("text")}')
            return False
        n = len(charges_field.get())
        self.add_fields['constituent_charges'].count = n
        for key in ('binding_energy_eV', 'spin_degeneracy', 'D0_cm2_s', 'Em_eV'):
            self.add_fields[key].count = n
        bad = [f for f in self.add_fields.values() if not f.valid()]
        if bad:
            self.error(f'{bad[0].label_text} {bad[0].message.cget("text")}')
            return False
        get = {key: field.get() for key, field in self.add_fields.items()}
        if get['name'] in self.complex_names() or get['name'] in convert.defect_names(self.recipe):
            self.error(f"{get['name']} is already a defect of the database.")
            return False

        def plain(value):
            array = np.atleast_1d(np.asarray(value, dtype=float))
            return float(array[0]) if array.size == 1 else [float(v) for v in array]
        item = {'name': get['name'], 'constituents': [A, B], 'charges': [int(q) for q in get['charges']],
                'constituent_charges': [[int(a), int(b)] for a, b in np.atleast_2d(get['constituent_charges'])],
                'binding_energy_eV': plain(get['binding_energy_eV']), 'spin_degeneracy': plain(get['spin_degeneracy']),
                'orientations': float(get['orientations']), 'D0_cm2_s': plain(get['D0_cm2_s']),
                'Em_eV': plain(get['Em_eV']), 'note': get['note'] or ''}
        trial = dict(self.recipe)
        trial['added_complexes'] = self.recipe['added_complexes'] + [item]
        try:
            convert.build(self.extract, trial)
        except ValueError as error:
            self.error(str(error))
            return False
        self.recipe['added_complexes'].append(item)
        self._fill_complexes()
        self._fill_needs()
        return True

    def remove_added_complex(self):
        name = self.selected_complex()
        if name is None:
            return
        before = len(self.recipe['added_complexes'])
        self.recipe['added_complexes'] = [c for c in self.recipe['added_complexes'] if c['name'] != name]
        if len(self.recipe['added_complexes']) == before:
            self.info(f'{name} comes from doped: leave it out on the Defects tab instead.')
        self._fill_complexes()

    # ------------------------------------------------------------------
    # 6 material
    # ------------------------------------------------------------------
    def _fill_material(self):
        frame = self.tabs['material']
        for child in frame.winfo_children():
            child.destroy()
        canvas = tk.Canvas(frame, highlightthickness=0)
        scroll = ttk.Scrollbar(frame, orient='vertical', command=canvas.yview)
        inner = ttk.Frame(canvas)
        inner.bind('<Configure>', lambda _e: canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.create_window((0, 0), window=inner, anchor='nw')
        canvas.configure(yscrollcommand=scroll.set)
        canvas.pack(side='left', fill='both', expand=True)
        scroll.pack(side='right', fill='y')
        doped_values = convert.default_material_inputs(self.extract)
        self.material_fields = {}
        for k, (field, kind, units, count, help_text) in enumerate(MATERIAL_FIELDS):
            value = self.recipe['material'].get(field)
            given = doped_values.get(field)
            origin = 'from doped' if given is not None and field in ('EgRef', 'Eg0', 'NcRef', 'NvRef', 'eps_r',
                                                                      'lattice_constants_A', 'lattice_angles_deg') \
                else ''
            label = f'{field}{" (" + origin + ")" if origin else ""}:'
            if isinstance(value, list) and any(v is None for v in value):
                value = None
            self.material_fields[field] = TypedField(
                inner, 2 * k, label, kind, value, units=units, count=count, help_text=help_text,
                choices=('On', 'Off') if kind == 'choice' else (),
                on_change=lambda f=field: self._material_changed(f))

    def _material_changed(self, field):
        typed = self.material_fields[field]
        if typed.kind != 'choice' and not typed.text().strip():
            self.recipe['material'][field] = [None] * (typed.count or 1) if typed.count else None
        elif typed.valid():
            value = typed.get()
            if isinstance(value, np.ndarray):
                value = [float(v) for v in value]
            self.recipe['material'][field] = value
        self._fill_needs()

    # ------------------------------------------------------------------
    # 7 check and save
    # ------------------------------------------------------------------
    def _build_save_tab(self):
        frame = self.tabs['save']
        bar = ttk.Frame(frame)
        bar.pack(fill='x', padx=4, pady=4)
        ttk.Button(bar, text='Build and check', command=self.build).pack(side='left', padx=3)
        ttk.Label(bar, text='Folder:').pack(side='left', padx=(12, 2))
        self.folder = tk.StringVar(value=os.getcwd())
        ttk.Entry(bar, textvariable=self.folder, width=50).pack(side='left')
        ttk.Button(bar, text='...', width=3, command=self._choose_folder).pack(side='left', padx=2)
        ttk.Label(bar, text='Base name:').pack(side='left', padx=(12, 2))
        self.base_name = tk.StringVar(value='')
        tooltip(ttk.Entry(bar, textvariable=self.base_name, width=24),
                'Files: <base>_defects.json (and .mat), <material name>.json, <base>_doped_recipe.json, '
                '<base>_doped_extract.json (and <base>_neb_extract.json with NEB hops)').pack(side='left')
        ttk.Button(bar, text='Save files', command=self.save_dialog).pack(side='left', padx=8)
        self.save_mat = tk.BooleanVar(value=True)
        ttk.Checkbutton(bar, text='also .mat', variable=self.save_mat).pack(side='left')
        self.result_text = tk.Text(frame, height=30, wrap='word')
        self.result_text.pack(fill='both', expand=True, padx=4, pady=4)

    def _choose_folder(self):
        folder = self.ask_folder('Output folder')
        if folder:
            self.folder.set(folder)

    def build(self):
        """Builds the database and the material, compares with doped and shows the outcome."""
        if self.extract is None:
            self.error('Open a doped file first.')
            return False
        try:
            self.db, self.material, self.log = convert.build(self.extract, self.recipe)
        except ValueError as error:
            self.db = None
            self.error(str(error))
            return False
        self.check_rows = convert.check_against_doped(self.extract, self.recipe, self.db)
        lines = [f'{self.db.num_defects} defects, {self.db.num_cs} charge states, {len(self.db.element_names)} elements, '
                 f'site types {", ".join(self.db.site_names)}.', convert.check_summary(self.check_rows), '']
        lines += self.log
        lines += ['', 'charge state          Eform (eV)   g_elec  g_config   sites (cm^-3)   prefactor (cm^-3)  D0']
        for i in range(self.db.num_cs):
            lines.append(f'{self.db.cs_names[i]:22s} {self.db.cs_Eform[i]:9.4f} {self.db.cs_degen_factor_elec[i]:7g} '
                         f'{self.db.cs_degen_factor_config[i]:9.4g} {self.db.cs_site_prefactor[i]:15.4g} '
                         f'{self.db.cs_tot_prefactor[i]:17.4g}  {self.db.cs_Do[i]:g}')
        self.result_text.delete('1.0', 'end')
        self.result_text.insert('end', '\n'.join(lines))
        if not self.base_name.get():
            self.base_name.set(self.extract['host']['formula'])
        return True

    def save_dialog(self):
        self.save(self.folder.get(), self.base_name.get() or self.extract['host']['formula'], self.save_mat.get())

    def save(self, folder, base, mat=True):
        """Writes the defect database, material file, recipe and extract to folder; returns the paths."""
        if not self.build():
            return []
        os.makedirs(folder, exist_ok=True)
        paths = []
        description = f"from doped ({self.extract.get('source_file', '')}) with pykroger.doped_import"
        defects_path = os.path.join(folder, f'{base}_defects.json')
        save_defects(defects_path, self.db, description)
        paths.append(defects_path)
        if mat:
            mat_path = os.path.join(folder, f'{base}_defects.mat')
            save_defects(mat_path, self.db, description)
            paths.append(mat_path)
        if self.material is not None:
            from ..d3rp.material_files import save_material
            material_path = os.path.join(folder, f"{self.material['name']}.json")
            save_material(material_path, self.material, overwrite=True)
            paths.append(material_path)
        extract_path = os.path.join(folder, f'{base}_doped_extract.json')
        save_extract(extract_path, self.extract)
        paths.append(extract_path)
        self.recipe['extract_file'] = os.path.basename(extract_path)
        neb_path = self._write_neb_extract(os.path.join(folder, f'{base}_neb_extract.json'))
        if neb_path:
            paths.append(neb_path)
        recipe_path = os.path.join(folder, f'{base}_doped_recipe.json')
        convert.save_recipe(recipe_path, self.recipe)
        paths.append(recipe_path)
        missing = '' if self.material is not None else (
            '\n\nThe material file was not written: the Host material tab still needs '
            + ', '.join(convert.missing_material_inputs(self.recipe)) + '.')
        self.info('Saved:\n' + '\n'.join(paths) + missing)
        return paths

    def save_recipe_dialog(self):
        if self.recipe is None:
            return
        path = self.ask_save('Recipe', (('recipe JSON', '*.json'),))
        if path:
            self.save_recipe(path)

    def save_recipe(self, path):
        extract_path = os.path.splitext(path)[0] + '_extract.json'
        save_extract(extract_path, self.extract)
        self.recipe['extract_file'] = os.path.basename(extract_path)
        self._write_neb_extract(os.path.splitext(path)[0] + '_neb_extract.json')
        convert.save_recipe(path, self.recipe)
        return path


def main(path=None):
    """Opens the converter window and runs until it is closed."""
    root = tk_root()
    window = DopedWindow(path)
    window.top.protocol('WM_DELETE_WINDOW', root.destroy)
    root.mainloop()
    return window

