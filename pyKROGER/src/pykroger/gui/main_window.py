"""Main window of KROGER (MATLAB: core/KROGER_gui.m).

Here the problem is defined: the material, its defect database, the
temperatures and the defects to include.  From here the calculation windows
are opened, each of which runs its calculation and then shows and saves the
results:
  KROGER.EQ: 0D full or partial equilibrium (constraints)   EquilibriumWindow
  KROGER.FQ: equilibrium + full quench                      EquilibriumWindow
  Variable sweep                                            SweepWindow -> LoopViewer
  KROGER.SQ: continuous cooling                             KineticsWindow('SQ')
  KROGER.DK: defect kinetics                                KineticsWindow('DK')
  KROGER.D3RP1D: profiles vs depth                          D3RPWindow
  Open results                                              any saved results file
Materials are listed in pykroger.gui.materials.  "From workspace" uses the
conditions and defects in pykroger.gui.workspace (any material).  The defects
that are not selected are fixed at zero concentration in the 0D
calculations and left out of the kinetic ones (conditions.kinetic_defect_list);
a problem whose conditions fix defects at zero shows them unselected.
"Open problem..." restores the material, database, temperatures and selected
defects of a problem saved with "Save problem...".  The G thermochemistry
functions (not distributed with pyKROGER) are found as described in
pykroger.thermo; when "Load the problem" misses one, the window asks for its
folder and remembers it (~/.pykroger/gui_settings.json).
"""

import os
import re
import tkinter as tk
from tkinter import ttk

import numpy as np

from .. import thermo
from ..io import load_json, save_json
from ..loops import defect_groups_from_patterns, load_grouping, set_fixed_defect_concentration
from ..struct import Struct
from .data import database_files, zero_fixed_defects
from .materials import kroger_materials, material_by_name
from .values import gui_values, values_text
from .widgets import (MultiList, Window, chosen_index, combobox, label, load_preferences, save_preference, set_choices,
                      set_text, tooltip, workspace)

CALCULATIONS = [
    ('KROGER.EQ: 0D full or partial equilibrium (constraints) problems',
     'Equilibrium at each temperature: full, or partial with fixed element totals, fixed defect concentrations or a '
     'material setting (e.g. pO2).'),
    ('KROGER.FQ: equilibrium + full quench',
     'Equilibrium at each temperature, then defect totals frozen and chargestates/carriers re-equilibrated at the quench T.'),
    ('Variable sweep (KROGER.EQ, KROGER.FQ)',
     'Loops over one to three input variables (pO2, dopant totals, stoichiometry, ...), with the viewer for curves and '
     'surfaces.'),
    ('KROGER.SQ: continuous cooling',
     'Sequential quenching: cooling from equilibrium through T(t) with reactions, sinks and precipitates (densities, size '
     'distributions).'),
    ('KROGER.DK: defect kinetics',
     'Time evolution with generation sources (radiation damage, implantation, e-h pairs) and illumination (dbt optics), '
     'from any initial state.'),
    ('KROGER.D3RP1D: profiles vs depth',
     '1D anneal of a wafer: defects, carriers, potential and precipitates as functions of depth and time.'),
    ('Open results...', 'Opens a results file saved by any of these windows.'),
]


def add_saved_G_folder():
    """The G-function folder chosen earlier (~/.pykroger/gui_settings.json) is searched too."""
    folder = load_preferences().get('G_functions_folder')
    if folder and os.path.isdir(folder) and folder not in thermo.G_thermo_folders():
        thermo.set_G_thermo_folder(folder)


def temperatures(text):
    T_list = gui_values(text, 'Temperatures (K)')
    if np.any(T_list <= 0):
        raise ValueError(f'Temperatures (K): "{text}" gives temperatures at or below 0 K.')
    return T_list


class MainWindow(Window):
    """The KROGER main window."""

    def __init__(self, master=None):
        super().__init__('KROGER', '1150x720', master)
        add_saved_G_folder()
        self.materials = kroger_materials()
        self.material_names = [m.name for m in self.materials] + ['Problem from the workspace']
        self.conditions = None
        self.defects = None
        self.grouping = None
        self.grouping_file = ''
        self.database_list = []
        self.children = []
        top = self.top
        left = ttk.Frame(top, padding=6)
        left.grid(row=0, column=0, sticky='nsew')
        right = ttk.Frame(top, padding=6)
        right.grid(row=0, column=1, sticky='nsew')
        top.columnconfigure(0, weight=1)
        top.columnconfigure(1, weight=1)
        top.rowconfigure(0, weight=1)

        # left: the problem
        label(left, 'Material', 0)
        self.material_menu = combobox(left, self.material_names, 0, 1, width=34, command=self.on_material)
        label(left, 'Defect database', 1)
        database_frame = ttk.Frame(left)
        database_frame.grid(row=1, column=1, sticky='ew')
        self.database_menu = ttk.Combobox(database_frame, values=[], state='readonly', width=34)
        self.database_menu.grid(row=0, column=0, sticky='ew')
        ttk.Button(database_frame, text='Browse...', command=self.on_browse_database).grid(row=0, column=1, padx=3)
        tooltip(ttk.Button(database_frame, text='From doped...', command=self.on_from_doped),
                'Convert doped output (defect formation energies, host) into a KROGER defect database and material '
                'file (pykroger.gui.doped_window)').grid(row=0, column=2, padx=3)
        database_frame.columnconfigure(0, weight=1)
        label(left, 'Temperatures (K)', 2)
        self.temperature_edit = ttk.Entry(left)
        self.temperature_edit.grid(row=2, column=1, sticky='ew', padx=3, pady=2)
        tooltip(self.temperature_edit, 'A number, a vector or an expression such as 2100:-100:500')
        numbers = ttk.Frame(left)
        numbers.grid(row=3, column=0, columnspan=2, sticky='ew')
        label(numbers, 'Quench T (K)', 0, 0)
        self.quench_edit = ttk.Entry(numbers, width=8)
        self.quench_edit.insert(0, '300')
        self.quench_edit.grid(row=0, column=1, padx=3)
        label(numbers, 'Nd, Na', 0, 2, 'Donor and acceptor densities (cm^-3)')
        self.donor_edit = tooltip(ttk.Entry(numbers, width=10), 'Nd: donor density (cm^-3)')
        self.donor_edit.insert(0, '0')
        self.donor_edit.grid(row=0, column=3, padx=3)
        self.acceptor_edit = tooltip(ttk.Entry(numbers, width=10), 'Na: acceptor density (cm^-3)')
        self.acceptor_edit.insert(0, '0')
        self.acceptor_edit.grid(row=0, column=4, padx=3)
        ttk.Button(left, text='Load the problem', command=self.on_load_problem).grid(row=4, column=0, columnspan=2,
                                                                                    sticky='ew', pady=4)
        self.elements_text = ttk.Label(left, text='Elements:', anchor='w')
        self.elements_text.grid(row=5, column=0, columnspan=2, sticky='ew')
        ttk.Label(left, text='Defects to include (selected = included)').grid(row=6, column=0, columnspan=2, sticky='w')
        self.defect_list = MultiList(left, height=14, command=self.update_status_selection)
        self.defect_list.grid(row=7, column=0, columnspan=2, sticky='nsew')
        left.rowconfigure(7, weight=1)
        left.columnconfigure(1, weight=1)
        selection = ttk.Frame(left)
        selection.grid(row=8, column=0, columnspan=2, sticky='ew', pady=2)
        ttk.Button(selection, text='All', width=5, command=self.on_select_all).grid(row=0, column=0)
        ttk.Button(selection, text='None', width=5, command=self.on_select_none).grid(row=0, column=1)
        self.pattern_edit = tooltip(ttk.Entry(selection, width=14), 'regular expression on the defect names, e.g. ^Sn or Si|H|Fe')
        self.pattern_edit.insert(0, 'V_')
        self.pattern_edit.grid(row=0, column=2, padx=3)
        ttk.Button(selection, text='Add matching', command=self.on_add_matching).grid(row=0, column=3)
        ttk.Button(selection, text='Remove matching', command=self.on_remove_matching).grid(row=0, column=4)
        label(left, 'Defect groups', 9)
        self.grouping_menu = combobox(left, ['material default groups', 'no groups', 'from a grouping file...'], 9, 1,
                                      command=self.on_grouping)
        self.grouping_text = ttk.Label(left, text='', anchor='w', wraplength=520)
        self.grouping_text.grid(row=10, column=0, columnspan=2, sticky='ew')
        problem_buttons = ttk.Frame(left)
        problem_buttons.grid(row=11, column=0, columnspan=2, sticky='ew', pady=4)
        for column, (text, command, help_text) in enumerate([
                ('To workspace', self.on_to_workspace, 'Put the problem in pykroger.gui.workspace: conditions, defects, settings'),
                ('From workspace', self.on_from_workspace, 'Use conditions and defects of pykroger.gui.workspace as the problem'),
                ('Save problem...', self.on_save_problem, 'Save the problem (conditions, defects, material, database, '
                 'selected defects) as a .json file'),
                ('Open problem...', self.on_load_saved_problem, 'Open a problem saved with Save problem')]):
            tooltip(ttk.Button(problem_buttons, text=text, command=command), help_text).grid(row=0, column=column, padx=2)
        self.status_text = ttk.Label(left, text='Choose a material and press "Load the problem".', anchor='w', wraplength=540)
        self.status_text.grid(row=12, column=0, columnspan=2, sticky='ew')

        # right: the calculations
        ttk.Label(right, text='Calculations', font=('TkDefaultFont', 11, 'bold')).grid(row=0, column=0, sticky='w')
        style = ttk.Style(top)
        style.configure('Bold.TButton', font=('TkDefaultFont', 10, 'bold'))
        self.calculation_buttons = []
        for index, (name, help_text) in enumerate(CALCULATIONS):
            button = ttk.Button(right, text=name, style='Bold.TButton', command=lambda i=index: self.on_calculation(i))
            button.grid(row=1 + 2 * index, column=0, sticky='ew', pady=(8, 0))
            self.calculation_buttons.append(button)
            ttk.Label(right, text=help_text, wraplength=480, anchor='w').grid(row=2 + 2 * index, column=0, sticky='ew')
        right.columnconfigure(0, weight=1)
        self.on_material()

    # the problem ---------------------------------------------------------
    def material_index(self):
        return chosen_index(self.material_menu)

    def is_workspace(self):
        return self.material_index() >= len(self.materials)

    def on_material(self):
        if self.is_workspace():
            set_choices(self.database_menu, ['(from the workspace)'])
            self.status_text.configure(text='Put conditions and defects in pykroger.gui.workspace and press "Load the problem".')
            return
        material = self.materials[self.material_index()]
        self.database_list = database_files(material.data_folder)
        if material.default_database not in self.database_list:
            self.database_list.insert(0, material.default_database)
        set_choices(self.database_menu, self.database_list, self.database_list.index(material.default_database))
        set_text(self.temperature_edit, material.default_T)
        self.status_text.configure(text=f'{material.name}: press "Load the problem".')

    def on_from_doped(self):
        """Opens the doped to KROGER converter window."""
        from .doped_window import DopedWindow
        return DopedWindow(master=self.top)

    def on_browse_database(self):
        path = self.ask_open('KROGER defect database')
        if not path:
            return
        self.database_list.append(path)
        set_choices(self.database_menu, self.database_list, len(self.database_list) - 1)

    def excluded_names(self):
        names = self.defect_list.items
        selected = set(self.defect_list.selected())
        return [name for k, name in enumerate(names) if k not in selected]

    def on_load_problem(self):
        previous_excluded = self.excluded_names()
        try:
            if self.is_workspace():
                if 'conditions' not in workspace or 'defects' not in workspace:
                    raise ValueError('pykroger.gui.workspace has no conditions and defects.')
                new_conditions = workspace['conditions'].copy()
                new_defects = workspace['defects'].copy()
            else:
                material = self.materials[self.material_index()]
                T_list = temperatures(self.temperature_edit.get())
                database_file = self.database_menu.get()
                self.status_text.configure(text=f'Setting up {material.name} with {database_file} ...')
                self.update_idletasks()
                new_conditions, new_defects = material.equilibrium_setup(T_list, database_file)
        except FileNotFoundError as error:
            # a missing thermochemistry G function: ask for its folder, then retry
            missing = re.search(r'G function for (\S+) not found', str(error))
            if missing and self.choose_G_functions_folder(missing.group(1)):
                self.on_load_problem()
                return
            self.status_text.configure(text=f'Could not load the problem: {error}')
            return
        except Exception as error:  # shown in the window
            self.status_text.configure(text=f'Could not load the problem: {error}')
            return
        self.conditions = new_conditions
        self.defects = new_defects
        if self.is_workspace():
            set_text(self.temperature_edit, values_text(self.conditions.T_equilibrium))
        self.show_problem(previous_excluded)
        self.status_text.configure(text=f'Loaded: {self.defects.num_defects} defects ({self.defects.num_cs} chargestates), '
                                        f'{self.defects.num_elements} elements, '
                                        f'{np.size(self.conditions.T_equilibrium)} temperatures.')

    def choose_G_functions_folder(self, species):
        folder = self.ask_folder(f'Folder with the thermochemistry G functions (G_{species}.py is missing)')
        if not folder:
            return False
        if not (os.path.exists(os.path.join(folder, f'G_{species}.py')) or os.path.exists(os.path.join(folder, f'G0_{species}.py'))):
            self.error(f'G_{species}.py is not in {folder}.')
            return False
        thermo.set_G_thermo_folder(folder)
        save_preference('G_functions_folder', folder)
        return True

    def show_problem(self, excluded_names):
        """The loaded problem in the window: quench T, Nd, Na, the defect list (the
        defects in excluded_names and those fixed at zero not selected), elements, groups."""
        if 'T_fullquench' in self.conditions:
            set_text(self.quench_edit, f'{float(np.ravel(self.conditions.T_fullquench)[0]):g}')
        if 'Nd' in self.conditions:
            set_text(self.donor_edit, f'{float(np.ravel(self.conditions.Nd)[0]):g}')
        if 'Na' in self.conditions:
            set_text(self.acceptor_edit, f'{float(np.ravel(self.conditions.Na)[0]):g}')
        names = list(self.defects.defect_names)
        excluded = set(excluded_names) | set(zero_fixed_defects(self.conditions, self.defects))
        self.defect_list.set_items(names, [k for k, name in enumerate(names) if name not in excluded])
        self.elements_text.configure(text='Elements: ' + ', '.join(self.defects.element_names))
        self.update_grouping()

    def update_status_selection(self):
        self.status_text.configure(text=f'{len(self.defect_list.selected())} of {len(self.defect_list.items)} defects included.')

    def on_select_all(self):
        self.defect_list.select(range(len(self.defect_list.items)))
        self.update_status_selection()

    def on_select_none(self):
        self.defect_list.select([])
        self.update_status_selection()

    def matching(self):
        try:
            pattern = re.compile(self.pattern_edit.get())
        except re.error as error:
            self.error(f'Not a regular expression: {error}')
            return None
        return {k for k, name in enumerate(self.defect_list.items) if pattern.search(name)}

    def on_add_matching(self):
        found = self.matching()
        if found is not None:
            self.defect_list.select(sorted(set(self.defect_list.selected()) | found))
            self.update_status_selection()

    def on_remove_matching(self):
        found = self.matching()
        if found is not None:
            self.defect_list.select(sorted(set(self.defect_list.selected()) - found))
            self.update_status_selection()

    def on_grouping(self):
        if chosen_index(self.grouping_menu) == 2:
            path = self.ask_open('KROGER grouping file (group_together_columns, group_names)')
            if path:
                self.grouping_file = path
            else:
                self.grouping_menu.set('no groups')
        self.update_grouping()

    def update_grouping(self):
        self.grouping = None
        if self.defects is None:
            return
        choice = chosen_index(self.grouping_menu)
        if choice == 0 and not self.is_workspace() and self.materials[self.material_index()].group_names:
            material = self.materials[self.material_index()]
            self.grouping = defect_groups_from_patterns(self.defects, material.group_names, material.group_patterns)
        elif choice == 2 and self.grouping_file:
            grouping = load_grouping(self.grouping_file)
            if np.max(np.asarray(grouping.group_together_columns)) >= self.defects.num_defects:
                self.error('This grouping file refers to defects that are not in the database.')
                self.grouping_menu.set('no groups')
            else:
                self.grouping = grouping
        if self.grouping is None:
            self.grouping_text.configure(text='No defect groups.')
        else:
            self.grouping_text.configure(text='Groups: ' + ', '.join(self.grouping.group_names))

    # the problem as it is run ----------------------------------------------
    def current_problem(self):
        """(conditions, settings): the loaded problem with the settings of this window."""
        conditions = self.conditions.copy()
        conditions.T_fullquench = gui_values(self.quench_edit.get(), 'Quench T (K)', 'one')[0]
        conditions.kBT_fullquench = conditions.kB * conditions.T_fullquench
        conditions.Nd = gui_values(self.donor_edit.get(), 'Nd (cm^-3)', 'one')[0]
        conditions.Na = gui_values(self.acceptor_edit.get(), 'Na (cm^-3)', 'one')[0]
        # the selection decides which defects are left out: selected defects
        # fixed at zero by the problem are released, the others fixed at zero
        excluded = self.excluded_names()
        released = [name for name in zero_fixed_defects(self.conditions, self.defects) if name not in excluded]
        if released:
            conditions = set_fixed_defect_concentration(conditions, self.defects, released, np.nan)
        if excluded:
            conditions = set_fixed_defect_concentration(conditions, self.defects, excluded, 0)
        return conditions, self.settings(excluded)

    def settings(self, excluded=None):
        material = None if self.is_workspace() else self.materials[self.material_index()]
        return Struct(material=material, database_file='' if material is None else self.database_menu.get(),
                      excluded_defect_names=list(self.excluded_names() if excluded is None else excluded),
                      grouping=self.grouping)

    def on_calculation(self, index):
        from .d3rp_window import D3RPWindow
        from .equilibrium_window import EquilibriumWindow, SweepWindow
        from .kinetics_window import KineticsWindow
        from .open_results import open_results
        if index == len(CALCULATIONS) - 1:
            path = self.ask_open('KROGER results')
            if path:
                self.children.append(open_results(path, self))
            return
        needs_problem = index <= 2
        if needs_problem and self.defects is None:
            self.error('Load a problem first.')
            return
        try:
            if needs_problem:
                conditions, settings = self.current_problem()
            else:
                settings = self.kinetic_settings()
        except Exception as error:  # shown in a dialog
            self.error(str(error))
            return
        if index == 0:
            window = EquilibriumWindow(conditions, self.defects, settings, 'equilibrium')
        elif index == 1:
            window = EquilibriumWindow(conditions, self.defects, settings, 'fullquench')
        elif index == 2:
            window = SweepWindow(conditions, self.defects, settings)
        elif index == 3:
            window = KineticsWindow(settings, 'SQ')
        elif index == 4:
            window = KineticsWindow(settings, 'DK')
        else:
            window = D3RPWindow(settings)
        self.children.append(window)
        return window

    def kinetic_settings(self):
        if self.is_workspace() or self.materials[self.material_index()].kinetic_setup is None:
            raise ValueError('The kinetic calculations need a material with a kinetic setup (pykroger.gui.materials).')
        return self.settings()

    # the problem to and from the workspace and files ---------------------------
    def on_to_workspace(self):
        if self.defects is None:
            self.error('Load a problem first.')
            return
        conditions, settings = self.current_problem()
        workspace['conditions'] = conditions
        workspace['defects'] = self.defects
        workspace['settings'] = settings
        self.status_text.configure(text='The problem is in pykroger.gui.workspace as conditions, defects and settings '
                                        '(edit them and use "From workspace").')

    def on_from_workspace(self):
        self.material_menu.set(self.material_names[-1])
        self.on_material()
        self.on_load_problem()

    def on_save_problem(self, path=None):
        if self.defects is None:
            self.error('Load a problem first.')
            return
        path = path or self.ask_save('Save the KROGER problem')
        if not path:
            return
        conditions, settings = self.current_problem()
        saved_settings = Struct(material_name=settings.material.name if settings.material is not None else '',
                                database_file=settings.database_file, excluded_defect_names=settings.excluded_defect_names)
        save_json(path, Struct(conditions_saved=conditions, defects=self.defects, settings=saved_settings),
                  'pyKROGER problem saved by the KROGER window')
        self.status_text.configure(text=f'Saved {path}')

    def on_load_saved_problem(self, path=None):
        path = path or self.ask_open('KROGER problem saved by this window')
        if not path:
            return
        loaded = load_json(path)
        if 'conditions_saved' not in loaded or 'defects' not in loaded:
            self.error('This file is not a problem saved by the KROGER window.')
            return
        saved = loaded.get('settings', Struct())
        # the material of the saved problem, when it is one of the materials
        material = material_by_name(saved.get('material_name', '')) if saved.get('material_name') else None
        self.material_menu.set(material.name if material is not None else self.material_names[-1])
        self.on_material()
        database_file = saved.get('database_file', '')
        if material is not None and database_file:
            if database_file not in self.database_list:
                self.database_list.append(database_file)
            set_choices(self.database_menu, self.database_list, self.database_list.index(database_file))
        self.conditions = loaded.conditions_saved
        self.defects = loaded.defects
        set_text(self.temperature_edit, values_text(self.conditions.T_equilibrium))
        self.show_problem(saved.get('excluded_defect_names', []))
        self.status_text.configure(text=f'Loaded the saved problem {os.path.basename(path)}: '
                                        f'{len(self.defect_list.selected())} of {self.defects.num_defects} defects included, '
                                        f'{np.size(self.conditions.T_equilibrium)} temperatures. ("Load the problem" sets '
                                        'the material up afresh.)')


def main():
    """Opens the KROGER main window and runs the application until its windows are closed."""
    root = tk.Tk()
    root.withdraw()
    MainWindow(root)
    root.mainloop()
