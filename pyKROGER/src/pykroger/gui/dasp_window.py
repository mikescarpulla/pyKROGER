"""KROGER: import from DASP (the converter window).

    python -m pykroger.gui.dasp [DASP run folder, DefectParams.txt or recipe]     (or pykroger-dasp)

turns the output of DASP (Defect and Dopant ab-initio Simulation Package,
Shiyou Chen's group) into a KROGER defect database and a KROGER material
file.  DASP writes plain text, so nothing beyond pyKROGER is needed.

It is the doped converter window (pykroger.gui.doped_window) with DASP's
own reading in front: the same tabs, typed fields with MATLAB syntax
examples, complex matching with binding energies against the constituents
you choose, and the same KROGER files.  What differs is two tabs of its own,
2 Defect names and 3 Chemical potentials:

  * DASP stores no composition for a defect, so each name is read (V_Cd1:
    vacancy on Cd1; Cl_Te1: Cl on Te1; Te_i-3: Te interstitial 3; a complex
    as parts joined by + & - _), and a name that cannot be read, or reads two
    ways, is listed for you to settle (element changes as a KROGER dm vector);
  * DASP gives each formation energy at its two chemical potential points p1
    and p2; KROGER wants it at mu = 0, so the window takes p1 and p2 from the
    TSC output (the pair that explains every p1 -> p2 change, dasp.in's
    ddc_path first) or from values you type, and shows how well each defect
    fits.

All choices are kept in a recipe (format "KROGER DASP recipe 1"), saved
with the outputs, from which ``python -m pykroger.dasp_import recipe.json``
rebuilds them.
"""

import os
from tkinter import ttk

import numpy as np

from ..dasp_import import convert as dasp
from ..dasp_import.read import read_any, save_dasp_read
from ..doped_import import convert as shared
from ..io import save_defects
from .doped_window import DopedWindow
from .typed_fields import TypedField
from .widgets import tk_root, tooltip

QUESTIONS_TEXT = (
    "Does DASP compute migration paths or barriers?  No.  DASP's modules are TSC (stability and chemical "
    'potentials), DEC (formation energies and transition levels), DDC (defect and carrier densities, Fermi level)'
    ' and CDC (photoluminescence, carrier capture); none computes migration, NEB paths or diffusion, and neither '
    'its manual nor its paper mentions them.  Give D0 and Em for each mobile defect on the Defects tab, or read Em '
    'from NEB results (atomate2, pymatgen, pymatgen-analysis-diffusion) on the Migration tab; defects you leave at '
    'D0 = 0 are immobile.\n\n'
    'Does DASP say which defects make up a complex?  No.  DASP generates vacancies, antisites, interstitials and '
    "one dopant's substitutions and interstitials; a complex is a calculation you set up and name yourself, and "
    'DASP stores no composition for any defect.  So the composition of every defect, and the parts of a complex, '
    'are read from the names, and anything that cannot be read is asked for on the Defect names tab.  When a '
    'complex name reads as two parts that are both in the database they are proposed as its constituents; '
    'otherwise the window lists the pairs whose atoms add up to it and you choose on the Complexes tab.  The '
    'binding energy of a complex is always given against the two constituents you choose.')


class DaspWindow(DopedWindow):
    """The DASP to KROGER converter."""

    def __init__(self, path=None, master=None):
        self.read = None
        self.name_fields = {}
        self.mu_fields = {}
        super().__init__(None, master)
        self.top.title('KROGER: import from DASP')
        bar = self.status.master
        for child in bar.winfo_children():
            if isinstance(child, ttk.Button) and child.cget('text').startswith('Open doped'):
                child.configure(text='Open DASP run...', command=self.open_dasp)
                tooltip(child, 'A DASP run folder (holding dasp.in, ddc/, tsc/), its ddc/DefectParams.txt, or a saved '
                               'read (JSON).')
        button = ttk.Button(bar, text='Open DefectParams.txt...', command=self.open_params)
        button.pack(side='left', padx=2, before=self.status)
        self.status.configure(text='Open a DASP run folder to start.')
        names_frame = ttk.Frame(self.notebook)
        self.notebook.insert(self.tabs['refs'], names_frame, text='2 Defect names')
        self.tabs['names'] = names_frame
        titles = {'refs': '3 Chemical potentials', 'defects': '4 Defects', 'migration': '5 Migration (NEB)',
                  'sites': '6 Sites', 'complexes': '7 Complexes', 'material': '8 Host material',
                  'save': '9 Check and save'}
        for key, title in titles.items():
            self.notebook.tab(self.tabs[key], text=title)
        self.unit_tree.heading('doped group', text='DASP defect')
        self.add_panel.configure(text='Add a complex DASP did not compute (from its constituents and binding energies)')
        if path:
            self.load(path)

    # ------------------------------------------------------------------
    # loading
    # ------------------------------------------------------------------
    def open_dasp(self):
        folder = self.ask_folder('DASP run folder (holding dasp.in, ddc/, tsc/)')
        if folder:
            self.load(folder)

    def open_params(self):
        patterns = (('DefectParams', '*.txt'), ('saved read', '*.json'), ('all files', '*'))
        path = self.ask_open('DASP DefectParams.txt or saved read', patterns)
        if path:
            self.load(path)

    def load(self, path):
        """Reads a DASP run folder, DefectParams.txt, saved read or recipe and fills every tab."""
        try:
            if os.path.isfile(path):
                with open(path, 'rb') as handle:
                    head = handle.read(4096)
                if dasp.RECIPE_FORMAT.encode() in head:
                    self.load_recipe(path)
                    return
            self.status.configure(text=f'Reading {os.path.basename(path)} ...')
            self.update_idletasks()
            read = read_any(path)
            recipe = dasp.default_recipe(read, path)
            extract, recipe = dasp.update(read, recipe)
        except Exception as error:  # reported in the window
            self.error(f'Could not read {path}: {error}')
            self.status.configure(text='Open a DASP run folder to start.')
            return
        self.read, self.recipe, self.extract = read, recipe, extract
        self.extract_path = path
        self.refresh()
        if self.neb_extract is not None:
            self.match_neb_again()

    def load_recipe(self, path):
        try:
            recipe = dasp.load_recipe(path)
            folder = os.path.dirname(os.path.abspath(path))
            read_file = recipe.get('read_file', '')
            read = None
            for candidate in (read_file, os.path.join(folder, os.path.basename(read_file))):
                if candidate and os.path.exists(candidate):
                    read = read_any(candidate)
                    self.extract_path = candidate
                    break
            if read is None:
                raise ValueError(f'the DASP read {read_file} named by the recipe was not found')
            extract, recipe = dasp.update(read, recipe)
        except Exception as error:  # reported in the window
            self.error(f'Could not open the recipe {path}: {error}')
            return
        self.read, self.recipe, self.extract = read, recipe, extract
        self._neb_files_for_recipe(path)
        self.refresh()

    def refresh(self):
        super().refresh()
        params = self.read['defect_params']
        self.status.configure(text=f"{self.extract['host']['formula']}: {len(params['defects'])} DASP defects, "
                                   f"{len(self.extract['entries'])} charge states from {self.read['source_folder']}")

    def _reread(self):
        """New extract after a change of names or chemical potentials; tabs refilled."""
        self.extract, self.recipe = dasp.update(self.read, self.recipe)
        self._fill_units()
        self._fill_sites()
        self._fill_complexes()
        self._fill_start()

    # ------------------------------------------------------------------
    # 1 start
    # ------------------------------------------------------------------
    def _fill_start(self):
        read = self.read
        host = self.extract['host']
        params = read['defect_params']
        dasp_in = read.get('dasp_in') or {}
        poscar = read.get('poscar') or {}
        lines = [f"Host: {host['formula']}, " + (f"POSCAR cell {poscar['volume_A3']:.4g} A^3" if poscar else
                                                 'no POSCAR (cell volume not known)'),
                 f"Band gap {params['band_gap_eV']} eV (DefectParams.txt); growth / working temperature "
                 f"{params['growth_T_K']:g} / {params['working_T_K']:g} K; masses me = {params['electron_mass']}, "
                 f"mh = {params['hole_mass']} m0",
                 f"Elements: {', '.join(host['all_elements'])}",
                 f"Static dielectric constant: {dasp_in.get('epsilon', 'not given (no dasp.in)')}; correction "
                 f"{dasp_in.get('correction') or 'not stated'}",
                 'Host sites (from the DASP names, Nsites as density): ' +
                 ', '.join(f"{s['name']} {s['density_cm3']:.4g} cm^-3" for s in host['sites'] if s['density_cm3']),
                 'Chemical potential points from TSC: ' +
                 (', '.join(f"{p['label']} ({len(p['points'])} points: {' '.join(p['elements'])})"
                            for p in read['point_sets']) or 'none'),
                 f"{len(params['defects'])} DASP defects with {len(self.extract['entries'])} charge states"]
        lines += [f'Note: {n}' for n in read.get('notes', [])]
        lines += ['', QUESTIONS_TEXT]
        self.summary.configure(state='normal')
        self.summary.delete('1.0', 'end')
        self.summary.insert('end', '\n'.join(lines))
        self.summary.configure(state='disabled')
        self._fill_needs()

    def missing_items(self):
        if self.extract is None or self.read is None:
            return []
        items = []
        for element in self.extract['host']['missing_chemical_potentials']:
            items.append(('refs', f'Chemical potential of {element} at p1 and p2 (eV, relative to its elemental '
                                  'phase)'))
        reviewed = self.recipe.setdefault('reviewed_names', [])
        for name, item in self.recipe['dasp_defects'].items():
            if item['status'] == 'unread' and not item['element_changes']:
                items.append(('names', f'Element changes of {name} (DASP stores none and the name cannot be read)'))
            elif item['status'] == 'ambiguous' and name not in reviewed:
                items.append(('names', f'How to read the name {name} ({len(item["alternatives"])} readings)'))
        bad = [n for n, r in dasp.consistency(self.read, self.recipe) if r is not None and abs(r) > 0.01]
        if bad:
            items.append(('names', 'The p1 -> p2 change does not fit ' + ', '.join(bad) +
                          ': check their composition (Defect names) or the points (Chemical potentials)'))
        for entry in super().missing_items():
            tab, text = entry
            if tab == 'refs':
                continue
            if text.startswith('Diffusion:'):
                text = 'Diffusion: every defect is immobile (DASP has no migration barriers; give D0 and Em of the ' \
                       'mobile ones)'
            items.append((tab, text))
        done = self.recipe.setdefault('reviewed_complexes', [])
        for name, item in self.recipe['complexes'].items():
            if item.get('proposed_from_name') and name not in done:
                items.append(('complexes', f'Check the constituents {" + ".join(item["constituents"])} proposed for '
                                           f'{name} from its DASP name'))
        return items

    # ------------------------------------------------------------------
    # 2 defect names, 3 chemical potentials
    # ------------------------------------------------------------------
    def _fill_refs(self):
        frame = self.tabs['refs']
        for child in frame.winfo_children():
            child.destroy()
        self.mu_panel = ttk.Frame(frame)
        self.mu_panel.pack(fill='both', expand=True, padx=4, pady=4)
        self._fill_mu_panel()
        frame = self.tabs['names']
        for child in frame.winfo_children():
            child.destroy()
        ttk.Label(frame, wraplength=1050, justify='left', text=(
            'DASP stores no composition for its defects, so each one is read from its name: V_Cd1 a vacancy on the '
            'Cd1 site, Cl_Te1 Cl on Te1, Te_i-3 Te interstitial 3, and a complex as parts joined by + & - or _.  '
            'Select a row to change how it is read; a name that cannot be read, or reads two ways, needs you.  The '
            'fit column checks each composition against DASP\'s two formation energies.')).pack(
            anchor='w', padx=4, pady=4)
        bottom = ttk.Frame(frame)
        bottom.pack(fill='both', expand=True, padx=4, pady=4)
        left = ttk.Frame(bottom)
        left.pack(side='left', fill='both', expand=True)
        columns = ('DASP name', 'reading', 'element changes', 'p1->p2 fit (eV)', 'status')
        self.name_tree = ttk.Treeview(left, columns=columns, show='headings', height=24, selectmode='browse')
        for column, width in zip(columns, (130, 200, 140, 95, 70)):
            self.name_tree.heading(column, text=column)
            self.name_tree.column(column, width=width, stretch=True)
        self.name_tree.pack(fill='both', expand=True)
        self.name_tree.bind('<<TreeviewSelect>>', lambda _e: self._show_name())
        tooltip(self.name_tree, 'p1->p2 fit: Eform(p2) - Eform(p1) + dm . (mu(p2) - mu(p1)) of the neutral defect; '
                                'zero when its composition and the two points are right.')
        self.name_panel = ttk.Frame(bottom)
        self.name_panel.pack(side='left', fill='both', expand=True, padx=6)
        self._fill_names()

    def _fill_mu_panel(self):
        panel = self.mu_panel
        for child in panel.winfo_children():
            child.destroy()
        choice = self.recipe['chemical_potentials']
        elements = self.extract['host']['all_elements']
        labels = [p['label'] for p in self.read['point_sets']]
        fits = dasp.fit_point_pairs(self.read, self.recipe['dasp_defects'])
        ddc_path = ((self.read.get('dasp_in') or {}).get('ddc_path') or [1, 2])[:2]
        text = (f"DASP gives each neutral formation energy at p1 and p2, the points ddc_path = {ddc_path[0]} "
                f"{ddc_path[1]} of its DDC run.  ")
        if fits:
            best = fits[0]
            text += (f"Best fit: points {best['p1_point']} and {best['p2_point']} of {best['point_set']} (largest "
                     f"residual {best['residual_eV']:.2g} eV over {best['used']} defects).")
        else:
            text += 'No TSC points were found: type the chemical potentials of p1 and p2.'
        ttk.Label(panel, text=text, wraplength=1000, justify='left').grid(row=0, column=0, columnspan=4, sticky='w')
        self.mu_fields = {
            'point_set': TypedField(panel, 1, 'TSC point set:', 'choice', choice['point_set'], choices=[''] + labels,
                                    help_text='The TSC file whose numbered points DDC ran between ('' to type every '
                                              'value).', on_change=self._mu_changed),
            'p1_point': TypedField(panel, 3, 'p1 is point number:', 'integer', choice['p1_point'],
                                   example='e.g. 1 (the first row of the file)', on_change=self._mu_changed),
            'p2_point': TypedField(panel, 5, 'p2 is point number:', 'integer', choice['p2_point'],
                                   example='e.g. 2', on_change=self._mu_changed),
        }
        mu1, mu2, _missing = dasp.chemical_potentials(self.read, self.recipe, elements)
        typed = {'p1': choice.get('typed_p1_eV') or {}, 'p2': choice.get('typed_p2_eV') or {}}
        point = {key: dasp.point_values(self.read, choice['point_set'], choice[f'{key}_point'])
                 if choice['point_set'] else {} for key in ('p1', 'p2')}
        columns = ttk.Frame(panel)
        columns.grid(row=7, column=0, columnspan=4, sticky='w')
        for k, key in enumerate(('p1', 'p2')):
            box = ttk.LabelFrame(columns, text=f'Typed values at {key} (replace the TSC point for that element)')
            box.grid(row=0, column=k, sticky='nw', padx=4)
            for r, element in enumerate(elements):
                tsc = point[key].get(element)
                source = f'TSC {tsc:.4g}' if tsc is not None else 'not in the TSC point'
                self.mu_fields[f'{key}_{element}'] = TypedField(
                    box, 2 * r, f'mu_{element} at {key} ({source}):', 'number', typed[key].get(element), units='eV',
                    optional=True, width=12, example='e.g. -1.25; empty: the TSC value',
                    on_change=self._mu_changed)
        used = 'used: mu(p1) = ' + ', '.join(f'{e} {mu1[e]:.4g}' for e in elements if e in mu1) + \
               ';   mu(p2) = ' + ', '.join(f'{e} {mu2[e]:.4g}' for e in elements if e in mu2)
        self.mu_used = ttk.Label(panel, text=used, foreground='gray25')
        self.mu_used.grid(row=11, column=0, columnspan=4, sticky='w', pady=4)

    def _mu_changed(self):
        fields = self.mu_fields
        if not all(f.valid() for f in fields.values()):
            return
        elements = self.extract['host']['all_elements']
        typed = {key: {e: fields[f'{key}_{e}'].get() for e in elements
                       if f'{key}_{e}' in fields and fields[f'{key}_{e}'].get() is not None} for key in ('p1', 'p2')}
        choice = self.recipe['chemical_potentials']
        points_moved = (fields['point_set'].get(), fields['p1_point'].get(), fields['p2_point'].get()) != \
            (choice['point_set'], choice['p1_point'], choice['p2_point'])
        choice.update(point_set=fields['point_set'].get(), p1_point=fields['p1_point'].get(),
                      p2_point=fields['p2_point'].get(), typed_p1_eV=typed['p1'], typed_p2_eV=typed['p2'])
        self._reread()
        if points_moved:
            self._fill_mu_panel()
            self._fill_names()
            return
        mu1, mu2, _missing = dasp.chemical_potentials(self.read, self.recipe, elements)
        self.mu_used.configure(text='used: mu(p1) = ' + ', '.join(f'{e} {mu1[e]:.4g}' for e in elements if e in mu1) +
                               ';   mu(p2) = ' + ', '.join(f'{e} {mu2[e]:.4g}' for e in elements if e in mu2))
        self._fill_names()

    def _fill_names(self, select=None):
        self.name_tree.delete(*self.name_tree.get_children())
        fits = dict(dasp.consistency(self.read, self.recipe))
        for name, item in self.recipe['dasp_defects'].items():
            reading = item.get('description') or item['kind']
            changes = ', '.join(f'{e} {n:+d}' for e, n in item['element_changes'].items()) or '?'
            fit = fits.get(name)
            self.name_tree.insert('', 'end', iid=name, values=(
                name, reading, changes, '' if fit is None else f'{fit:.3g}', item['status']))
        if select and self.name_tree.exists(select):
            self.name_tree.selection_set(select)

    def selected_name(self):
        selection = self.name_tree.selection()
        return selection[0] if selection else None

    def _show_name(self):
        name = self.selected_name()
        panel = self.name_panel
        for child in panel.winfo_children():
            child.destroy()
        if name is None:
            return
        item = self.recipe['dasp_defects'][name]
        elements = self.extract['host']['all_elements']
        title = ttk.Label(panel, text=f'DASP defect: {name}', font=('TkDefaultFont', 10, 'bold'))
        title.grid(row=0, column=0, columnspan=2, sticky='w')
        row = 1
        if item.get('note'):
            ttk.Label(panel, text=item['note'], wraplength=420, foreground='red3' if item['status'] != 'read'
                      else 'gray25').grid(row=row, column=0, columnspan=2, sticky='w')
            row += 1
        self.name_fields = {}
        if item.get('alternatives'):
            options = [f"{k + 1}: {a['description']}" for k, a in enumerate(item['alternatives'])]
            current = next((o for k, o in enumerate(options) if item['alternatives'][k]['element_changes'] ==
                            item['element_changes'] and item['alternatives'][k]['kind'] == item['kind']), options[0])
            self.name_fields['reading'] = TypedField(panel, row, 'Reading:', 'choice', current, choices=options,
                                                     help_text='Which way the name is meant.')
            row += 2
        self.name_fields['kind'] = TypedField(panel, row, 'Kind:', 'choice', item['kind'], choices=dasp.KINDS,
                                              help_text='Vacancy, substitution (antisite or dopant), interstitial, '
                                                        'or a complex of several.')
        self.name_fields['site'] = TypedField(panel, row + 2, 'Site:', 'text', item['site'], optional=True,
                                              example='host site of a vacancy or substitution as DASP numbers it, '
                                                      'e.g. Te1; label of an interstitial, e.g. 3; empty for a complex')
        self.name_fields['dm'] = TypedField(
            panel, row + 4, f"Element changes [{' '.join(elements)}]:", 'integer_vector',
            [item['element_changes'].get(e, 0) for e in elements], count=len(elements),
            example=f"the KROGER dm vector, atoms added > 0, removed < 0, one per element, e.g. "
                    f"[{' '.join(['-1'] + ['0'] * (len(elements) - 1))}] for a vacancy of {elements[0]}",
            help_text='DASP stores no composition; this is cs_dm of the defect in KROGER.')
        ttk.Button(panel, text='Apply', command=self.apply_name).grid(row=row + 6, column=1, sticky='e', pady=6)
        panel.columnconfigure(1, weight=1)

    def apply_name(self):
        """Stores how the selected DASP name is read, and rebuilds the defects from it."""
        name = self.selected_name()
        if name is None:
            return False
        fields = self.name_fields
        bad = [f for f in fields.values() if not f.valid()]
        if bad:
            self.error(f'{bad[0].label_text} {bad[0].message.cget("text")}')
            return False
        elements = self.extract['host']['all_elements']
        item = self.recipe['dasp_defects'][name]
        try:
            if 'reading' in fields:
                index = int(fields['reading'].get().split(':', 1)[0]) - 1
                chosen = item['alternatives'][index]
                if chosen['kind'] != item['kind'] or chosen['element_changes'] != item['element_changes']:
                    dasp.set_interpretation(self.read, self.recipe, name, reading=index)
                    self._fill_names(select=name)
                    self._reread()
                    self._show_name()
                    return True
            dm = fields['dm'].get()
            dasp.set_interpretation(self.read, self.recipe, name, kind=fields['kind'].get(),
                                    site=fields['site'].get() or '',
                                    element_changes={e: int(n) for e, n in zip(elements, np.atleast_1d(dm))})
        except ValueError as error:
            self.error(str(error))
            return False
        self._reread()
        self._fill_names(select=name)
        return True

    # ------------------------------------------------------------------
    # 3 defects (doped window, DASP labels)
    # ------------------------------------------------------------------
    def _show_unit(self):
        super()._show_unit()
        unit = self.selected_unit()
        for child in self.unit_panel.winfo_children():
            if isinstance(child, ttk.Label) and str(child.cget('text')).startswith('doped group:'):
                child.configure(text=f'DASP defect: {unit}')
            if isinstance(child, ttk.Treeview) and 'entry' in child['columns']:
                child.heading('entry', text='DASP charge state')
                child.heading('g_spin', text='g_q')
                child.heading('mult', text='Nsites V')

    # ------------------------------------------------------------------
    # 4 sites (densities in cm^-3)
    # ------------------------------------------------------------------
    def _fill_sites(self):
        frame = self.tabs['sites']
        for child in frame.winfo_children():
            child.destroy()
        ttk.Label(frame, wraplength=900, justify='left', text=(
            'Site types of the KROGER database (cs_num_each_site) and their densities (num_sites of the material).  '
            'Host sites are the ones DASP numbers in its names (Cd1, Te1, N1, N2), with DASP\'s Nsites as density; '
            'each interstitial label is a site type of its own, also with DASP\'s Nsites.  Changing a density changes '
            'num_sites only: the configurational degeneracy absorbs it, so every prefactor stays DASP\'s Nsites x '
            'g_q.  It matters only where sites fill up (site blocking).')).grid(
            row=0, column=0, columnspan=2, sticky='w', padx=4, pady=6)
        row = 1
        for site in self.extract['host']['sites']:
            density = site['density_cm3']
            text = f"{site['name']}: {density:.4g} cm^-3 (DASP Nsites)" if density else \
                f"{site['name']}: no density (only complexes use it)"
            ttk.Label(frame, text=text).grid(row=row, column=0, columnspan=2, sticky='w', padx=4)
            row += 1
        volume_cm3 = self.extract['host']['primitive_volume_A3'] * 1e-24
        self.site_fields = {}
        for label, per_cell in self.recipe['interstitial_sites_per_cell'].items():
            field = TypedField(frame, row, f'{label}:', 'positive', per_cell / volume_cm3, units='cm^-3',
                               example='e.g. 1.4e22 (DASP\'s Nsites of this interstitial)',
                               on_change=lambda key=label: self._site_changed(key))
            self.site_fields[label] = field
            row += 2

    def _site_changed(self, label):
        field = self.site_fields[label]
        if field.valid():
            volume_cm3 = self.extract['host']['primitive_volume_A3'] * 1e-24
            self.recipe['interstitial_sites_per_cell'][label] = field.get() * volume_cm3

    # ------------------------------------------------------------------
    # 5 complexes
    # ------------------------------------------------------------------
    def apply_complex(self):
        name = (self.complex_fields or {}).get('name')
        if not super().apply_complex():
            return False
        done = self.recipe.setdefault('reviewed_complexes', [])
        if name and name not in done:
            done.append(name)
        self._fill_needs()
        return True

    # ------------------------------------------------------------------
    # 6 material (labels)
    # ------------------------------------------------------------------
    def _fill_material(self):
        super()._fill_material()
        for field in self.material_fields.values():
            text = field.label.cget('text')
            if 'from doped' in text:
                field.label.configure(text=text.replace('from doped', 'from DASP'))

    # ------------------------------------------------------------------
    # 7 check and save
    # ------------------------------------------------------------------
    def build(self):
        """Builds the database and the material, checks them against DASP's numbers and shows the outcome."""
        if self.read is None:
            self.error('Open a DASP run first.')
            return False
        try:
            self.db, self.material, self.log, self.extract = dasp.build(self.read, self.recipe)
        except ValueError as error:
            self.db = None
            self.error(str(error))
            return False
        self.check_rows = dasp.check_against_dasp(self.extract, self.recipe, self.db)
        lines = [f'{self.db.num_defects} defects, {self.db.num_cs} charge states, '
                 f'{len(self.db.element_names)} elements, site types {", ".join(self.db.site_names)}.',
                 dasp.check_summary(self.check_rows), '']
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

    def save(self, folder, base, mat=True):
        """Writes the defect database, material file, recipe and DASP read to folder; returns the paths."""
        if not self.build():
            return []
        os.makedirs(folder, exist_ok=True)
        paths = []
        description = f"from DASP ({self.read['source_folder']}) with pykroger.dasp_import"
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
        read_path = os.path.join(folder, f'{base}_dasp_read.json')
        save_dasp_read(read_path, self.read)
        paths.append(read_path)
        self.recipe['read_file'] = os.path.basename(read_path)
        neb_path = self._write_neb_extract(os.path.join(folder, f'{base}_neb_extract.json'))
        if neb_path:
            paths.append(neb_path)
        recipe_path = os.path.join(folder, f'{base}_dasp_recipe.json')
        dasp.save_recipe(recipe_path, self.recipe)
        paths.append(recipe_path)
        missing = '' if self.material is not None else (
            '\n\nThe material file was not written: the Host material tab still needs '
            + ', '.join(shared.missing_material_inputs(self.recipe)) + '.')
        self.info('Saved:\n' + '\n'.join(paths) + missing)
        return paths

    def save_recipe(self, path):
        read_path = os.path.splitext(path)[0] + '_read.json'
        save_dasp_read(read_path, self.read)
        self.recipe['read_file'] = os.path.basename(read_path)
        self._write_neb_extract(os.path.splitext(path)[0] + '_neb_extract.json')
        dasp.save_recipe(path, self.recipe)
        return path


def main(path=None):
    """Opens the converter window and runs until it is closed."""
    root = tk_root()
    window = DaspWindow(path)
    window.top.protocol('WM_DELETE_WINDOW', root.destroy)
    root.mainloop()
    return window
