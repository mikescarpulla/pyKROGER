"""KROGER: import from a point-defect program (the converter window for programs other than doped).

    python -m pykroger.gui.defect_import [file] [--program KEY] [--formula F] [--structure FILE]

turns the output of pymatgen-analysis-defects (and atomate2), pydefect,
SC-Fermi / py-sc-fermi, Spinney, DefAP, PyDEF, PyCDT (legacy pymatgen) or
AiiDA-defects into a KROGER defect database and material file
(pykroger.defect_import; PROGRAMS says what each program's files give).  It
is the doped converter's window (pykroger.gui.doped_window, whose tabs,
typed fields, complexes and binding energies it uses unchanged) with what
other programs need besides:

  1 Start                what was read, what is still needed, and what the
                         program gives on migration and complexes
  2 Species and cell     which atoms each defect adds or removes and its host
                         site, where the program does not record them (read
                         from the names first); the cell volume and the sites
                         per cell, where the program gives no structure
  3 Energy reference     elemental reference energies (programs that give
                         total energies) or the chemical potentials the
                         energies were computed at (programs that fold them
                         in); nothing for programs that give energies against
                         the elemental references
  4 Defects ... 8 Check and save   as in the doped converter.

Every choice is kept in a recipe (format "KROGER defect import recipe 1"),
saved with the outputs with the extract, from which
``python -m pykroger.defect_import recipe.json`` rebuilds them.
"""

import os
import re
import tkinter as tk
from tkinter import ttk

from ..defect_import import PROGRAMS, READ_OPTIONS, common, guess_program, read_file
from ..doped_import import convert
from ..io import save_defects
from .doped_window import DopedWindow
from .typed_fields import TypedField
from .widgets import tk_root, tooltip

CHANGES_EXAMPLE = 'element:number pairs, atoms added > 0, removed < 0, e.g. Cl:1 Te:-1 (Cl on a Te site)'
OPTION_FIELDS = {
    'formula': ('text', 'Host formula:', 'e.g. CdTe or Li2TiO3 (the file does not name the host)'),
    'structure_file': ('text', 'Host structure file:', 'optional: a POSCAR (or a CIF, with pymatgen) of the cell the '
                                                       'site numbers refer to; empty to give the volume yourself'),
}


def parse_changes(text):
    """'Cl:1 Te:-1' (or 'Cl +1, Te -1') -> {'Cl': 1, 'Te': -1}; ValueError with the syntax when it cannot be read."""
    pairs = re.findall(r'([A-Z][a-z]?)\s*[:=]?\s*([+-]?\d+)', str(text))
    rest = re.sub(r'([A-Z][a-z]?)\s*[:=]?\s*([+-]?\d+)', '', str(text)).replace(',', '').strip()
    if not pairs or rest:
        raise ValueError(f'"{text}" is not a list of element changes: write {CHANGES_EXAMPLE}.')
    out = {}
    for element, number in pairs:
        if element not in common.ELEMENTS:
            raise ValueError(f'{element} is not an element symbol (write {CHANGES_EXAMPLE}).')
        out[element] = out.get(element, 0) + int(number)
    return {el: n for el, n in out.items() if n}


def changes_text(changes):
    return ' '.join(f'{el}:{n:+d}' for el, n in changes.items())


class DefectImportWindow(DopedWindow):
    """The converter from other point-defect programs to KROGER."""

    def __init__(self, path=None, master=None, program=None, options=None):
        self.raw = None
        self.program_key = program
        self.program_name = PROGRAMS[program]['title'] if program else 'the program'
        super().__init__(None, master)
        self.top.title('KROGER: import from a point-defect program')
        for child in self.status.master.winfo_children():
            if isinstance(child, ttk.Button) and child.cget('text') == 'Open doped file...':
                child.configure(text='Open program file...')
        self.status.configure(text='Open a file of pymatgen-analysis-defects, pydefect, SC-Fermi, py-sc-fermi, '
                                   'Spinney, DefAP, PyDEF, PyCDT or AiiDA-defects to start.')
        species = ttk.Frame(self.notebook)
        self.notebook.insert(1, species, text='Species and cell')
        self.tabs['species'] = species
        for k, tab in enumerate(self.notebook.tabs()):
            title = re.sub(r'^\d+ ', '', self.notebook.tab(tab, 'text'))
            title = 'Energy reference' if title == 'Reference energies' else title
            self.notebook.tab(tab, text=f'{k + 1} {title}')
        self.species_fields = {}
        self.cell_fields = {}
        self._relabel(self.top)
        if path:
            self.load(path, program, options)

    # ------------------------------------------------------------------
    # wording
    # ------------------------------------------------------------------
    def _relabel(self, widget):
        """Replaces the word doped in the labels of a widget tree (the doped window's own tabs)."""
        name = self.program_name
        for child in [widget] + list(widget.winfo_children()):
            try:
                text = child.cget('text')
            except tk.TclError:
                text = None
            if isinstance(text, str) and 'doped' in text:
                child.configure(text=text.replace('from doped', f'from {name}').replace('doped', name))
            if isinstance(child, ttk.Treeview):
                for column in child.cget('columns'):
                    heading = child.heading(column, 'text')
                    if 'doped' in heading:
                        child.heading(column, text=heading.replace('doped', 'program'))
            if child is not widget:
                self._relabel(child)

    # ------------------------------------------------------------------
    # loading
    # ------------------------------------------------------------------
    def open_doped(self):
        path = self.ask_open('Program file', (('defect program files', '*.json *.json.gz *.yaml *.dat *.input *.txt'),
                                              ('all files', '*')))
        if path:
            self.load(path)

    def ask_program(self, path):
        """(program key, read options) from a small dialog, or (None, None) when it is closed."""
        guess = guess_program(path)
        dialog = tk.Toplevel(self.top)
        dialog.title('Which program wrote this file?')
        ttk.Label(dialog, text=os.path.basename(path), font=('TkDefaultFont', 10, 'bold')).grid(
            row=0, column=0, columnspan=2, sticky='w', padx=6, pady=4)
        titles = [p['title'] for p in PROGRAMS.values()]
        keys = list(PROGRAMS)
        box = TypedField(dialog, 1, 'Program:', 'choice', PROGRAMS[guess]['title'] if guess else titles[0],
                         choices=titles, help_text='The program whose output this file is.')
        fields = {key: TypedField(dialog, 3 + 2 * k, label, kind, '', example=example, optional=key != 'formula')
                  for k, (key, (kind, label, example)) in enumerate(OPTION_FIELDS.items())}
        folder = TypedField(dialog, 7, 'PyDEF: whole folder:', 'bool', True,
                            help_text='PyDEF writes one export per defect study: read every export in this file\'s '
                                      'folder (needed for the constituents of complexes).')
        answer = {}

        def ok():
            key = keys[titles.index(box.get())]
            options = {}
            for option in READ_OPTIONS.get(key, ()):
                value = fields[option].get()
                if option == 'formula' and not common.formula_elements(value or ''):
                    fields[option].message.configure(text='Give the host formula, e.g. CdTe.', foreground='red3')
                    return
                if value:
                    options[option] = value
            if key == 'pydef':
                options['whole_folder'] = folder.get()
            answer.update(key=key, options=options)
            dialog.destroy()
        ttk.Button(dialog, text='Read', command=ok).grid(row=9, column=1, sticky='e', padx=6, pady=6)
        dialog.transient(self.top)
        dialog.grab_set()
        self.top.wait_window(dialog)
        return answer.get('key'), answer.get('options')

    def load(self, path, program=None, options=None):
        """Reads a program's file (or a saved extract, or a recipe) and fills every tab."""
        try:
            head = b''
            if not os.path.isdir(path):
                with open(path, 'rb') as handle:
                    head = handle.read(4096)
            if common.RECIPE_FORMAT.encode() in head:
                self.load_recipe(path)
                return
            if common.EXTRACT_FORMAT.encode() in head:
                raw = common.load_extract(path)
            else:
                if program is None:
                    program, options = self.ask_program(path)
                    if program is None:
                        return
                options = dict(options or {})
                if program == 'pydef' and options.pop('whole_folder', False) and not os.path.isdir(path):
                    path = os.path.dirname(os.path.abspath(path))
                self.status.configure(text=f'Reading {os.path.basename(path)} ...')
                self.update_idletasks()
                raw = read_file(program, path, **(options or {}))
        except Exception as error:  # reported in the window
            self.error(f'Could not read {path}: {error}')
            return
        self.extract_path = path
        self._set(raw, common.default_recipe(raw, path))
        if self.neb_extract is not None and self.extract is not None:
            self.match_neb_again()

    def load_recipe(self, path):
        try:
            recipe = common.load_recipe(path)
            folder = os.path.dirname(os.path.abspath(path))
            extract_file = recipe.get('extract_file', '')
            candidates = [extract_file, os.path.join(folder, os.path.basename(extract_file))]
            raw = None
            for candidate in candidates:
                if candidate and os.path.exists(candidate):
                    raw = common.load_extract(candidate)
                    self.extract_path = candidate
                    break
            if raw is None:
                raise ValueError(f'the extract {extract_file} named by the recipe was not found')
        except Exception as error:  # reported in the window
            self.error(f'Could not open the recipe {path}: {error}')
            return
        self.recipe = recipe
        self._neb_files_for_recipe(path)
        self._set(raw, recipe)

    def _set(self, raw, recipe):
        self.raw = raw
        self.recipe = recipe
        self.program_key = raw.get('reader', self.program_key)
        self.program_name = raw['source_program']
        self._update_effective(sync=True)
        self.refresh()

    def _update_effective(self, sync=False):
        """The effective extract of the raw one and the recipe (None while the cell is incomplete)."""
        try:
            if sync:
                common.sync_recipe(self.raw, self.recipe)
            self.extract = common.effective_extract(self.raw, self.recipe)
        except ValueError:
            self.extract = None
        self.recipe['el_refs'] = common.converter_el_refs(self.raw, self.recipe)

    def refresh(self):
        host = self.raw['host']
        self.status.configure(text=f"{host['formula']}: {len(self.raw['entries'])} entries from "
                                   f"{self.program_name} ({os.path.basename(self.raw.get('source_file', ''))})")
        self._fill_start()
        self._fill_species()
        self._fill_refs()
        if self.extract is None:
            for key in ('sites', 'material'):
                frame = self.tabs[key]
                for child in frame.winfo_children():
                    child.destroy()
                ttk.Label(frame, text='Give the cell volume and sites per cell on the Species and cell tab first.'
                          ).grid(row=0, column=0, padx=6, pady=6)
            self.unit_tree.delete(*self.unit_tree.get_children())
            self.complex_list.delete(0, 'end')
            self._fill_migration()
            return
        self._fill_units()
        self._fill_sites()
        self._fill_complexes()
        self._fill_material()
        self._fill_migration()
        self._relabel(self.top)

    # ------------------------------------------------------------------
    # 1 start
    # ------------------------------------------------------------------
    def _fill_start(self):
        x = self.raw
        host = x['host']
        program = PROGRAMS.get(self.program_key, {})
        mode = host['energy_reference']
        lines = [f"Program: {self.program_name} ({program.get('url', '')}); file {x.get('source_file', '')}",
                 f"Host: {host['formula']}" + (f" ({host['space_group']})" if host.get('space_group') else '') +
                 (f", cell {host['primitive_volume_A3']:.4g} A^3" if host.get('primitive_volume_A3') else
                  ', cell volume not in the file'),
                 f"Band gap {host.get('band_gap_eV')} eV; elements {', '.join(host['all_elements'])}",
                 {'elemental': 'Energies: formation energies at EF = VBM against the elemental references.',
                  'absolute': 'Energies: total energies, so the elemental reference energies are needed (Energy '
                              'reference tab).',
                  'file_chempots': 'Energies: formation energies at the chemical potentials of the file, so those '
                                   'chemical potentials are needed (Energy reference tab).'}[mode],
                 f"Sites: {'from the structure' if host['structure_known'] else 'made per element (no structure)'}",
                 f"Chemical potential conditions: {', '.join(host.get('chempot_limits') or {}) or 'none in the file'}",
                 f"{len(x['entries'])} entries in {len(common.raw_groups(x))} defect groups"]
        lines += list(x.get('notes', []))
        lines += ['', f"Does {self.program_name} compute migration paths or barriers?  "
                  f"{program.get('migration', '')}  Give D0 and Em for each mobile defect on the Defects tab, "
                  'or read Em from NEB results (atomate2, pymatgen, pymatgen-analysis-diffusion) on the Migration '
                  'tab; defects left at D0 = 0 are immobile.',
                  '', f"Does {self.program_name} say which defects make up a complex?  {program.get('complexes', '')}  "
                  'The binding energy of a complex is always given against the two constituents you choose on the '
                  'Complexes tab.']
        self.summary.configure(state='normal')
        self.summary.delete('1.0', 'end')
        self.summary.insert('end', '\n'.join(lines))
        self.summary.configure(state='disabled')
        self._fill_needs()

    def missing_items(self):
        """(tab, text) for every input still needed or worth a look."""
        if self.raw is None:
            return []
        items = []
        for text in common.missing_inputs(self.raw, self.recipe):
            tab = 'refs' if text.startswith(('reference energy', 'chemical potential')) else 'species'
            items.append((tab, text[0].upper() + text[1:]))
        if self.extract is not None:
            for tab, text in super().missing_items():
                if tab != 'refs':
                    items.append((tab, text.replace('doped', self.program_name)))
        return items

    # ------------------------------------------------------------------
    # 2 species and cell
    # ------------------------------------------------------------------
    def _fill_species(self):
        frame = self.tabs['species']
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
        host = self.raw['host']
        row = 0
        cell = ttk.LabelFrame(inner, text='Cell (the sites per cell and the volume set the site densities)')
        cell.grid(row=row, column=0, columnspan=4, sticky='ew', padx=4, pady=4)
        self.cell_fields = {}
        volume = common.cell_volume(self.raw, self.recipe)
        self.cell_fields['volume_A3'] = TypedField(
            cell, 0, 'Cell volume:', 'positive', volume, units='A^3',
            example='the volume of the cell the program counts sites in (one formula unit for DefAP)',
            help_text='From the file when it gives one; give it otherwise.')
        if not host['structure_known']:
            for k, element in enumerate(common.host_site_elements(self.raw, self.recipe)):
                self.cell_fields[element] = TypedField(
                    cell, 2 + 2 * k, f'{element} sites per cell:', 'positive',
                    common.sites_per_cell(self.raw, self.recipe, element), units='sites',
                    example=f'number of {element} lattice sites in that cell (proposed from the formula and the file)')
            ttk.Button(cell, text='Read cell from structure file...', command=self.cell_from_file).grid(
                row=99, column=1, sticky='e', pady=4)
        row += 1
        ttk.Label(inner, wraplength=900, justify='left', text=(
            'Each row is a defect group of the file.  Its type, the atoms it adds and removes and the host site it '
            f'sits on were read from what {self.program_name} records or, where it records nothing, from the name. '
            'Change any that are wrong, and give those marked "?".  Syntax of the element changes: '
            + CHANGES_EXAMPLE + '.')).grid(row=row, column=0, columnspan=4, sticky='w', padx=4, pady=6)
        row += 1
        for column, title in enumerate(('group (entries)', 'type', 'element changes', 'host site element')):
            ttk.Label(inner, text=title, font=('TkDefaultFont', 9, 'bold')).grid(row=row, column=column, sticky='w',
                                                                                padx=4)
        row += 1
        self.species_fields = {}
        groups = common.raw_groups(self.raw)
        for group, indices in groups.items():
            kind, changes, site = common.species_of_group(self.raw, self.recipe, group)
            mark = '' if kind != 'Unknown' and changes else '?  '
            ttk.Label(inner, text=f'{mark}{group} ({len(indices)})').grid(row=row, column=0, sticky='w', padx=4)
            kind_box = ttk.Combobox(inner, values=common.DEFECT_TYPES, state='readonly', width=13)
            kind_box.set(kind)
            kind_box.grid(row=row, column=1, sticky='w', padx=4)
            changes_field = TypedField(inner, row, '', 'text', changes_text(changes), example='e.g. Mg:1 Ga:-1',
                                       width=24, help_text=CHANGES_EXAMPLE)
            changes_field.label.destroy()
            changes_field.widget.grid_configure(column=2)
            changes_field.message.grid_configure(row=row + 1, column=2)
            site_box = ttk.Combobox(inner, values=[''] + list(host['all_elements']), width=6)
            site_box.set(site)
            site_box.grid(row=row, column=3, sticky='w', padx=4)
            tooltip(site_box, 'The host element whose site a vacancy or substitution sits on (empty for interstitials '
                              'and complexes).')
            self.species_fields[group] = {'defect_type': kind_box, 'element_changes': changes_field,
                                          'site_element': site_box}
            row += 2
        ttk.Button(inner, text='Apply', command=self.apply_species).grid(row=row, column=3, sticky='e', pady=8)

    def cell_from_file(self):
        path = self.ask_open('Structure file', (('POSCAR / CONTCAR', 'POSCAR* CONTCAR* *.vasp'), ('CIF', '*.cif'),
                                                ('all files', '*')))
        if not path:
            return
        try:
            volume, counts, lengths, angles = common.read_cell(path)
        except Exception as error:  # reported in the window
            self.error(f'Could not read {path}: {error}')
            return
        self.recipe['cell']['volume_A3'] = volume
        self.recipe['cell'].setdefault('sites_per_cell', {}).update(counts)
        self.recipe['material']['lattice_constants_A'] = lengths
        self.recipe['material']['lattice_angles_deg'] = angles
        self._update_effective(sync=True)
        self.refresh()

    def apply_species(self):
        """Stores the species and cell fields in the recipe and rebuilds the groups that depend on them."""
        for key, field in self.cell_fields.items():
            if field.text().strip() and not field.valid():
                self.error(f'{field.label_text} {field.message.cget("text")}')
                return False
        volume = self.cell_fields['volume_A3']
        if volume.text().strip() and volume.get() != self.raw['host'].get('primitive_volume_A3'):
            self.recipe['cell']['volume_A3'] = volume.get()
        for element, field in self.cell_fields.items():
            if element == 'volume_A3' or not field.text().strip():
                continue
            if field.get() != common.sites_per_cell(self.raw, {}, element):
                self.recipe['cell'].setdefault('sites_per_cell', {})[element] = field.get()
        species = {}
        for group, fields in self.species_fields.items():
            text = fields['element_changes'].text()
            try:
                changes = parse_changes(text) if text.strip() else {}
            except ValueError as error:
                fields['element_changes'].message.configure(text=str(error), foreground='red3')
                self.error(f'{group}: {error}')
                return False
            kind = fields['defect_type'].get()
            if kind == 'Unknown' and changes:
                kind = common.type_from_changes(changes)
            site = fields['site_element'].get().strip()
            if kind in ('Vacancy', 'Substitution') and changes and not site:
                site = [el for el, n in changes.items() if n < 0][0]
            if kind in ('Vacancy', 'Substitution', 'Interstitial') and changes and \
                    common.type_from_changes(changes) != kind:
                self.error(f'{group}: the element changes {changes_text(changes)} do not fit a {kind.lower()} '
                           f'(write {CHANGES_EXAMPLE}).')
                return False
            first = self.raw['entries'][common.raw_groups(self.raw)[group][0]]
            item = {'defect_type': kind, 'element_changes': changes, 'site_element': site}
            if item != {'defect_type': first['defect_type'], 'element_changes': first['element_changes'],
                        'site_element': first['site_element']}:
                species[group] = item
        self.recipe['species'] = species
        self._update_effective(sync=True)
        self.refresh()
        return True

    # ------------------------------------------------------------------
    # 3 energy reference
    # ------------------------------------------------------------------
    def _fill_refs(self):
        frame = self.tabs['refs']
        for child in frame.winfo_children():
            child.destroy()
        self.ref_fields = {}
        mode = self.raw['host']['energy_reference']
        elements = common.effective_elements(self.raw, self.recipe)
        hints = self.raw['host'].get('el_ref_hints') or {}
        if mode == 'elemental':
            limits = self.raw['host'].get('chempot_limits') or {}
            text = (f'{self.program_name} gives formation energies at EF = VBM with every element at its elemental '
                    'reference (mu = 0), which is what KROGER takes: nothing to give here.')
            if limits:
                text += '  Its chemical potential conditions (eV, against the references): ' + '; '.join(
                    f"{name}: " + ', '.join(f'{el} {v:.3g}' for el, v in mu.items()) for name, mu in limits.items())
            ttk.Label(frame, wraplength=900, justify='left', text=text).grid(row=0, column=0, sticky='w', padx=4,
                                                                             pady=6)
            return
        if mode == 'absolute':
            intro = (f'{self.program_name} gives total energies, so KROGER\'s formation energies (EF = VBM, every '
                     'element at its elemental reference) need the energy per atom of each element in its '
                     'reference phase, from the same DFT set-up as the defect calculations.')
            values = dict(self.raw['host'].get('el_refs') or {})
            values.update(self.recipe.get('reference_energies', {}))
            label, example = 'eV/atom', 'e.g. -4.4707 (DFT energy per atom of the elemental phase)'
        else:
            intro = (f'{self.program_name} gives formation energies with the chemical potentials of one growth '
                     'condition folded in.  Give those chemical potentials relative to the elemental references '
                     '(mu_i - E_ref,i, zero or below; e.g. -0.5 for Cd in Te-rich CdTe); KROGER then puts every '
                     'formation energy back at the references (E + sum of atoms added x mu, removed atoms counting '
                     'negative), and its own conditions set the chemical potentials again.')
            values = dict(self.recipe.get('file_chempots', {}))
            label, example = 'eV', 'e.g. -0.5 (0 = the element-rich limit)'
        ttk.Label(frame, wraplength=900, justify='left', text=intro).grid(row=0, column=0, columnspan=2, sticky='w',
                                                                          padx=4, pady=6)
        for k, element in enumerate(elements):
            hint = hints.get(element)
            extra = f"; in the file: {hint['value']:.6g} ({hint['text']})" if hint else ''
            self.ref_fields[element] = TypedField(frame, 1 + 2 * k, f'{element}:', 'number', values.get(element),
                                                  units=label, example='needed; ' + example + extra, optional=True,
                                                  on_change=lambda e=element: self._ref_changed(e))

    def _ref_changed(self, element):
        field = self.ref_fields[element]
        key = 'reference_energies' if self.raw['host']['energy_reference'] == 'absolute' else 'file_chempots'
        store = self.recipe.setdefault(key, {})
        if field.text().strip() and field.valid():
            store[element] = field.get()
        else:
            store.pop(element, None)
        self.recipe['el_refs'] = common.converter_el_refs(self.raw, self.recipe)
        self._fill_needs()

    # ------------------------------------------------------------------
    # doped tabs: names stay the user's
    # ------------------------------------------------------------------
    def apply_unit(self):
        unit = self.selected_unit()
        old = self.recipe['groups'][unit]['kroger_name'] if unit else None
        if not super().apply_unit():
            return False
        if unit and self.recipe['groups'][unit]['kroger_name'] != old:
            self.recipe['groups'][unit]['user_named'] = True
        return True

    def _show_unit(self):
        super()._show_unit()
        self._relabel(self.unit_panel)

    def _show_complex(self, name=None):
        super()._show_complex(name)
        self._relabel(self.complex_panel)

    def remove_added_complex(self):
        name = self.selected_complex()
        if name is not None and all(c['name'] != name for c in self.recipe['added_complexes']):
            self.info(f'{name} comes from {self.program_name}: leave it out on the Defects tab instead.')
            return
        super().remove_added_complex()

    # ------------------------------------------------------------------
    # check and save
    # ------------------------------------------------------------------
    def build(self):
        """Builds the database and the material, compares with the program and shows the outcome."""
        if self.raw is None:
            self.error('Open a program file first.')
            return False
        try:
            self.db, self.material, self.log = common.build(self.raw, self.recipe)
        except ValueError as error:
            self.db = None
            self.error(str(error))
            return False
        self.check_rows = common.check_against_program(self.raw, self.recipe, self.db)
        db = self.db
        lines = [f'{db.num_defects} defects, {db.num_cs} charge states, {len(db.element_names)} elements, site types '
                 f'{", ".join(db.site_names)}.', common.check_summary(self.check_rows, self.program_name), '']
        lines += self.log
        lines += ['', 'charge state          Eform (eV)   g_elec  g_config   sites (cm^-3)   prefactor (cm^-3)  D0']
        for i in range(db.num_cs):
            lines.append(f'{db.cs_names[i]:22s} {db.cs_Eform[i]:9.4f} {db.cs_degen_factor_elec[i]:7g} '
                         f'{db.cs_degen_factor_config[i]:9.4g} {db.cs_site_prefactor[i]:15.4g} '
                         f'{db.cs_tot_prefactor[i]:17.4g}  {db.cs_Do[i]:g}')
        self.result_text.delete('1.0', 'end')
        self.result_text.insert('end', '\n'.join(lines))
        if not self.base_name.get():
            self.base_name.set(self.raw['host']['formula'])
        return True

    def _recipe_to_save(self):
        recipe = dict(self.recipe)
        recipe.pop('el_refs', None)        # made from the energy reference inputs, not an input
        return recipe

    def save(self, folder, base, mat=True):
        """Writes the defect database, material file, recipe and extract to folder; returns the paths."""
        if not self.build():
            return []
        os.makedirs(folder, exist_ok=True)
        key = self.program_key or 'program'
        description = f"from {self.program_name} ({self.raw.get('source_file', '')}) with pykroger.defect_import"
        paths = []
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
        extract_path = os.path.join(folder, f'{base}_{key}_extract.json')
        common.save_extract(extract_path, self.raw)
        paths.append(extract_path)
        self.recipe['extract_file'] = os.path.basename(extract_path)
        neb_path = self._write_neb_extract(os.path.join(folder, f'{base}_neb_extract.json'))
        if neb_path:
            paths.append(neb_path)
        recipe_path = os.path.join(folder, f'{base}_{key}_recipe.json')
        common.save_recipe(recipe_path, self._recipe_to_save())
        paths.append(recipe_path)
        missing = '' if self.material is not None else (
            '\n\nThe material file was not written: the Host material tab still needs '
            + ', '.join(convert.missing_material_inputs(self.recipe)) + '.')
        self.info('Saved:\n' + '\n'.join(paths) + missing)
        return paths

    def save_recipe(self, path):
        extract_path = os.path.splitext(path)[0] + '_extract.json'
        common.save_extract(extract_path, self.raw)
        self.recipe['extract_file'] = os.path.basename(extract_path)
        self._write_neb_extract(os.path.splitext(path)[0] + '_neb_extract.json')
        common.save_recipe(path, self._recipe_to_save())
        return path


def main(path=None, program=None, options=None):
    """Opens the converter window and runs until it is closed."""
    root = tk_root()
    window = DefectImportWindow(path, program=program, options=options)
    window.top.protocol('WM_DELETE_WINDOW', root.destroy)
    root.mainloop()
    return window
