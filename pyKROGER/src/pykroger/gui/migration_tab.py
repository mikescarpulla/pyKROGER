"""The Migration (NEB) tab of the converter windows (doped, DASP, other point-defect programs).

None of the defect programs the converters read computes migration, so Em
and D0 were typed on the Defects tab.  This tab reads NEB results instead
(pykroger.neb_import: atomate2 / emmet NebResult, NebTaskDoc and
NebPathwayResult, pymatgen NEBAnalysis or a VASP NEB folder,
pymatgen-analysis-diffusion MigrationGraph), lists their hops with the
moving atom, the element changes worked out from the supercell, the charge
and the barriers, and fills Em of the defect each hop belongs to:

  * a hop that matches one defect (same element changes) with a known charge
    state (a nonzero structure charge that is one of the defect's kept
    charge states) is assigned when the file is opened;
  * every other hop is listed as needing you: pick the defect (or several,
    e.g. both interstitial sites a hop joins), the charge states its barrier
    is for, and the direction (max: transition state minus the lower
    endpoint; forward; reverse).

Em of a charge state with several hops is the highest of their barriers.
D0 is not in an NEB result and stays on the Defects tab.  The choices are
kept in the recipe (recipe['migration']) and the hops in an NEB extract
saved beside it (<base>_neb_extract.json).
"""

import os
import tkinter as tk
from tkinter import ttk

import numpy as np

from ..doped_import import convert
from ..neb_import import match, read
from .typed_fields import TypedField, value_text
from .widgets import tooltip

HOP_COLUMNS = ('hop', 'moving', 'moved (A)', 'element changes', 'charge', 'forward (eV)', 'reverse (eV)', 'used for',
               'needs')


def _number_text(value, form='{:.3f}'):
    return '' if value is None else form.format(value)


def _changes_text(changes):
    if not changes:
        return ''
    return ' '.join(f'{e}{v:+d}' for e, v in sorted(changes.items()))


class MigrationTabMixin:
    """Methods of the Migration (NEB) tab; mixed into DopedWindow (self.recipe, self.extract, self.tabs)."""

    neb_extract = None

    # ------------------------------------------------------------------
    # building
    # ------------------------------------------------------------------
    def _build_migration_tab(self):
        frame = self.tabs['migration']
        bar = ttk.Frame(frame)
        bar.pack(fill='x', padx=4, pady=4)
        tooltip(ttk.Button(bar, text='Open NEB file...', command=self.open_neb),
                'atomate2 / emmet JSON (NebResult, NebTaskDoc, NebPathwayResult, a jobflow job document or a '
                'JSONStore list), pymatgen NEBAnalysis JSON, pymatgen-analysis-diffusion MigrationGraph JSON or '
                'summary; .json or .json.gz.').pack(side='left', padx=2)
        tooltip(ttk.Button(bar, text='Open VASP NEB folder...', command=self.open_neb_folder),
                'A VASP NEB folder with 00, 01, ... and their OUTCARs (read with pymatgen NEBAnalysis.from_dir; '
                'needs pymatgen).').pack(side='left', padx=2)
        ttk.Label(bar, text='Barrier from:').pack(side='left', padx=(14, 2))
        self.barrier_source = tk.StringVar(value='tool')
        box = ttk.Combobox(bar, textvariable=self.barrier_source, values=list(read.BARRIER_SOURCES), state='readonly',
                           width=14)
        box.pack(side='left')
        box.bind('<<ComboboxSelected>>', lambda _e: self.set_barrier_source(self.barrier_source.get()))
        tooltip(box, 'tool: the barrier the tool recorded (emmet: a cubic spline through the image energies, clamped '
                     'flat at the endpoints), else the highest image; highest_image: highest image energy minus the '
                     'endpoint, else what the tool recorded.')
        tooltip(ttk.Button(bar, text='Match again', command=self.match_neb_again),
                'Assigns again every unassigned hop that matches one defect and one kept charge state.'
                ).pack(side='left', padx=8)
        self.neb_status = ttk.Label(bar, text='No NEB file opened: Em is typed on the Defects tab.')
        self.neb_status.pack(side='left', padx=8)
        body = ttk.Frame(frame)
        body.pack(fill='both', expand=True)
        left = ttk.Frame(body)
        left.pack(side='left', fill='both', expand=True, padx=4, pady=4)
        self.hop_tree = ttk.Treeview(left, columns=HOP_COLUMNS, show='headings', height=20, selectmode='browse')
        for column, width in zip(HOP_COLUMNS, (230, 55, 65, 95, 50, 75, 75, 150, 170)):
            self.hop_tree.heading(column, text=column)
            self.hop_tree.column(column, width=width, stretch=True)
        self.hop_tree.pack(fill='both', expand=True)
        self.hop_tree.bind('<<TreeviewSelect>>', lambda _e: self._show_hop())
        ttk.Label(left, wraplength=640, justify='left', text=(
            'Each row is one NEB hop.  The NEB files do not say which defect or charge state a hop is for: the '
            'element changes are the supercell composition minus whole host formula units, and the charge is '
            'the structures\' charge when it is not zero.  A hop is assigned by itself only when one defect has '
            'those element changes and the charge is one it keeps; pick the rest on the right.  Em of a charge '
            'state with several hops is the highest of their barriers; D0 stays on the Defects tab.')
                  ).pack(anchor='w', pady=4)
        self.hop_panel = ttk.Frame(body)
        self.hop_panel.pack(side='left', fill='both', expand=True, padx=4, pady=4)
        self.hop_fields = {}

    # ------------------------------------------------------------------
    # files
    # ------------------------------------------------------------------
    def open_neb(self):
        path = self.ask_open('NEB file', (('NEB JSON', '*.json *.json.gz'), ('all files', '*')))
        if path:
            self.load_neb(path)

    def open_neb_folder(self):
        folder = self.ask_folder('VASP NEB folder (with 00, 01, ...)')
        if folder:
            self.load_neb(folder)

    def load_neb(self, path):
        """Reads an NEB file or folder, adds its hops, assigns the unambiguous ones and fills Em; returns the log."""
        if self.recipe is None or self.extract is None:
            self.error('Open the defect file first (the hops are matched to its defects).')
            return []
        try:
            new = read.read_neb(path)
        except Exception as error:  # reported in the window
            self.error(f'Could not read {path}: {error}')
            return []
        self.neb_extract = new if self.neb_extract is None else read.merge_neb_extracts([self.neb_extract, new])
        match.migration_of(self.recipe)
        log = match.propose_assignments(self.extract, self.recipe, self.neb_extract)
        log += match.apply_migration(self.recipe, self.neb_extract)
        self._after_migration_change()
        return log

    def match_neb_again(self):
        if self.neb_extract is None or self.recipe is None:
            return []
        log = match.propose_assignments(self.extract, self.recipe, self.neb_extract)
        log += match.apply_migration(self.recipe, self.neb_extract)
        self._after_migration_change()
        return log

    def set_barrier_source(self, source):
        if self.recipe is None:
            return
        match.set_barrier_source(self.recipe, source)
        if self.neb_extract is not None:
            match.apply_migration(self.recipe, self.neb_extract)
        self._after_migration_change()

    def _neb_files_for_recipe(self, recipe_path):
        """Reads the NEB extract a loaded recipe names (from the recipe's folder); None when it names none."""
        name = (self.recipe or {}).get('migration', {}).get('neb_extract_file', '')
        self.neb_extract = None
        if not name:
            return
        folder = os.path.dirname(os.path.abspath(recipe_path))
        for candidate in (name, os.path.join(folder, os.path.basename(name))):
            if candidate and os.path.exists(candidate):
                self.neb_extract = read.load_neb_extract(candidate)
                return
        self.error(f'The NEB extract {name} named by the recipe was not found; Em stays as saved in the recipe.')

    def _write_neb_extract(self, path):
        """Saves the NEB extract to path and names it in the recipe; returns path, or None without NEB hops."""
        if self.neb_extract is None or self.recipe is None:
            return None
        read.save_neb_extract(path, self.neb_extract)
        match.migration_of(self.recipe)['neb_extract_file'] = os.path.basename(path)
        return path

    # ------------------------------------------------------------------
    # filling
    # ------------------------------------------------------------------
    def _after_migration_change(self):
        selected = self.selected_hop()
        self._fill_migration(select=selected)
        self._fill_units(select=self.selected_unit())
        if self.selected_unit():
            self._show_unit()
        self._fill_needs()

    def _fill_migration(self, select=None):
        self.hop_tree.delete(*self.hop_tree.get_children())
        if self.recipe is not None:
            self.barrier_source.set(match.migration_of(self.recipe)['barrier_source'])
        if self.neb_extract is None or self.extract is None:
            self.neb_status.configure(text='No NEB file opened: Em is typed on the Defects tab.')
            self._show_hop()
            return
        section = match.migration_of(self.recipe)
        waiting = 0
        for k, hop in enumerate(self.neb_extract['hops']):
            options = match.element_change_options(hop, self.extract['host']['formula'])
            forward, reverse = read.hop_barriers(hop, section['barrier_source'])
            used = [f"{a['defect']} {value_text(a['charges'], 'integer_vector')}" for a in section['assignments']
                    if a['hop_id'] == hop['hop_id']]
            needs = match.hop_status(self.extract, self.recipe, self.neb_extract, hop)
            waiting += bool(needs)
            charge = '' if hop['structure_charge'] is None else f"{hop['structure_charge']:+d}"
            self.hop_tree.insert('', 'end', iid=str(k), values=(
                hop['hop_id'], hop['moving_element'], _number_text(hop['moving_distance_A']),
                ' or '.join(_changes_text(c) for c, _o in options),
                charge, _number_text(forward, '{:.4f}'), _number_text(reverse, '{:.4f}'), '; '.join(used), needs))
        edited = match.hand_edited(self.recipe, self.neb_extract)
        text = f"{len(self.neb_extract['hops'])} hops, {waiting} still need you"
        if edited:
            text += '; Em typed on the Defects tab differs from the NEB value for ' + ', '.join(
                f'{d}{convert.charge_suffix(q)}' for d, q in edited)
        self.neb_status.configure(text=text)
        if select is not None and self.hop_tree.exists(select):
            self.hop_tree.selection_set(select)
        self._show_hop()

    def selected_hop(self):
        selection = self.hop_tree.selection() if hasattr(self, 'hop_tree') else ()
        return selection[0] if selection else None

    def _show_hop(self):
        for child in self.hop_panel.winfo_children():
            child.destroy()
        self.hop_fields = {}
        key = self.selected_hop()
        if key is None or self.neb_extract is None:
            return
        hop = self.neb_extract['hops'][int(key)]
        panel = self.hop_panel
        section = match.migration_of(self.recipe)
        ttk.Label(panel, text=hop['hop_id'], font=('TkDefaultFont', 10, 'bold'), wraplength=420).grid(
            row=0, column=0, columnspan=2, sticky='w')
        changes, origin = match.hop_element_changes(hop, self.extract['host']['formula'])
        forward, reverse = read.hop_barriers(hop, section['barrier_source'])
        lines = [f"{hop['document_class']} ({hop['tool']})"]
        for title, value in (('identifier', hop['identifier']), ('tags', ', '.join(hop['tags'])),
                             ('folder', hop['directory']), ('state', hop['state']), ('method', hop['neb_method'])):
            if value:
                lines.append(f'{title}: {value}')
        lines.append(f"moving atom {hop['moving_element'] or '?'}, moved {_number_text(hop['moving_distance_A'])} A"
                     + (f", hop distance {_number_text(hop['hop_distance_A'])} A" if hop['hop_distance_A'] else ''))
        lines.append(f'element changes {_changes_text(changes) or "?"} ({origin})')
        lines.append('charge: ' + ('not recorded (choose below)' if hop['structure_charge'] is None else
                                   f"{hop['structure_charge']:+d} (structure charge)")
                     + (f", NELECT {hop['nelect']:g}" if hop['nelect'] else ''))
        lines.append(f"barrier forward {_number_text(forward, '{:.4f}')} eV, reverse "
                     f"{_number_text(reverse, '{:.4f}')} eV ({hop['barrier_origin'] or 'highest image'})")
        if hop['energies_eV']:
            lines.append('image energies (eV): ' + ' '.join(f'{e:.4f}' for e in hop['energies_eV']))
        lines += [f'note: {n}' for n in hop['notes']]
        ttk.Label(panel, text='\n'.join(lines), wraplength=440, justify='left').grid(row=1, column=0, columnspan=2,
                                                                                    sticky='w', pady=4)
        names = convert.defect_names(self.recipe)
        matching = match.candidates(self.extract, self.recipe, hop)
        ordered = matching + [n for n in names if n not in matching]
        ttk.Label(panel, text='Defects this hop is for (same element changes first):').grid(row=2, column=0,
                                                                                         columnspan=2, sticky='w')
        listbox = tk.Listbox(panel, selectmode='multiple', height=min(10, max(4, len(ordered))), exportselection=False)
        mine = [a for a in section['assignments'] if a['hop_id'] == hop['hop_id']]
        for k, name in enumerate(ordered):
            listbox.insert('end', name + ('   (same element changes)' if name in matching else ''))
            if any(a['defect'] == name for a in mine):
                listbox.selection_set(k)
        listbox.grid(row=3, column=0, columnspan=2, sticky='ew', pady=2)
        charges = mine[0]['charges'] if mine else ([hop['structure_charge']] if hop['structure_charge'] is not None
                                                   else None)
        self.hop_fields = {
            'listbox': listbox, 'names': ordered,
            'charges': TypedField(panel, 4, 'Charge states:', 'integer_vector', charges,
                                  example='e.g. [0 -1 -2]; kept charge states of every chosen defect',
                                  help_text='The charge states whose Em is this hop\'s barrier.'),
            'direction': TypedField(panel, 6, 'Barrier:', 'choice', mine[0]['direction'] if mine else 'max',
                                    choices=list(read.DIRECTIONS),
                                    help_text='max: transition state minus the lower endpoint (motion back and '
                                              'forth along the hop); forward: minus the first image; reverse: '
                                              'minus the last image.'),
        }
        buttons = ttk.Frame(panel)
        buttons.grid(row=8, column=0, columnspan=2, sticky='e', pady=6)
        ttk.Button(buttons, text='Clear', command=lambda: self.assign_hop(hop['hop_id'], [], [], 'max')).pack(
            side='left', padx=3)
        ttk.Button(buttons, text='Apply', command=self.apply_hop).pack(side='left', padx=3)
        panel.columnconfigure(1, weight=1)

    def apply_hop(self):
        key = self.selected_hop()
        if key is None:
            return False
        fields = self.hop_fields
        chosen = [fields['names'][k] for k in fields['listbox'].curselection()]
        if not fields['charges'].valid():
            self.error(f"Charge states: {fields['charges'].message.cget('text')}")
            return False
        value = fields['charges'].get()
        charges = [] if value is None else [int(q) for q in np.atleast_1d(value)]
        return self.assign_hop(self.neb_extract['hops'][int(key)]['hop_id'], chosen, charges,
                               fields['direction'].get() or 'max')

    def assign_hop(self, hop_id, defects, charges, direction='max'):
        """Assigns one hop to defects (the same charge states for each) and fills Em; [] defects clears it."""
        for name in defects:
            kept = match.kept_charges(self.recipe, name)
            missing = [q for q in charges if q not in kept]
            if missing or not charges:
                self.error(f'{name} keeps the charge states {value_text(kept, "integer_vector")}: give charge '
                           'states it keeps.')
                return False
        match.set_assignments(self.recipe, hop_id, [(name, charges, direction) for name in defects])
        match.apply_migration(self.recipe, self.neb_extract)
        self._after_migration_change()
        return True

    def migration_missing_items(self):
        """(tab, text) for the hops that still need a choice and Em typed over an NEB value."""
        if self.neb_extract is None or self.extract is None or self.recipe is None:
            return []
        items = []
        for hop in self.neb_extract['hops']:
            needs = match.hop_status(self.extract, self.recipe, self.neb_extract, hop)
            if needs:
                items.append(('migration', f"NEB hop {hop['hop_id']}: {needs}"))
        for name, q in match.hand_edited(self.recipe, self.neb_extract):
            items.append(('migration', f'Em of {name}{convert.charge_suffix(q)} was typed over its NEB value'))
        return items
