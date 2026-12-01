"""Windows of the 0D KROGER calculations (MATLAB: core/KROGER_gui_equilibrium.m,
core/KROGER_gui_sweep.m).

EquilibriumWindow: KROGER.EQ at every temperature (full or partial
equilibrium with fixed element totals, fixed defect concentrations and/or a
material setting), optionally followed by KROGER.FQ to the quench
temperature.  The calculation is a loops.loop_calculation without loop
variables, so the results are saved in the same format as a sweep and are
shown in the LoopViewer.

SweepWindow: loop_calculation over one to three variables (outermost first):
material variables (pO2, [Te]/([Te]+[Cd]), ...), the total of one element,
the concentration of one defect (all chargestates), Nd, Na.  The panel
settings apply to every point; a loop variable overrides them.
"""

import functools
import tkinter as tk
from tkinter import ttk

import numpy as np

from ..loops import (elements_in_defects, loop_calculation, results_file, set_fixed_defect_concentration,
                     set_fixed_element_total)
from ..struct import Struct
from .loop_viewer import LoopViewer
from .settings_panel import SettingsPanel
from .values import gui_values, values_text
from .widgets import Window, chosen_index, combobox, set_choices, set_text

MODES = ['equilibrium', 'fullquench']
MODE_NAMES = ['KROGER.EQ: full or partial equilibrium', 'KROGER.EQ + KROGER.FQ: equilibrium, then full quench']


def _material_name(settings):
    return settings.material.name if settings.get('material') is not None else 'problem from the workspace'


class _ResultsFileRow:
    def __init__(self, window, parent, row, default_name):
        ttk.Label(parent, text='Results file').grid(row=row, column=0, sticky='w', padx=3)
        self.edit = ttk.Entry(parent)
        self.edit.insert(0, results_file('default', default_name))
        self.edit.grid(row=row, column=1, sticky='ew', padx=3, pady=2)
        ttk.Button(parent, text='Browse...', command=self.on_browse).grid(row=row, column=2, padx=3)
        self.window = window

    def on_browse(self):
        path = self.window.ask_save('Results file', (('pyKROGER JSON', '*.json'), ('MATLAB', '*.mat')))
        if path:
            set_text(self.edit, path)

    def get(self):
        return self.edit.get().strip()


class EquilibriumWindow(Window):
    """KROGER.EQ (and KROGER.FQ) vs temperature."""

    def __init__(self, conditions, defects, settings, mode='equilibrium', master=None):
        super().__init__('KROGER: ' + MODE_NAMES[MODES.index(mode)], '820x720', master)
        self.conditions = conditions
        self.defects = defects
        self.settings = settings
        self.viewer = None
        frame = ttk.Frame(self.top, padding=6)
        frame.grid(row=0, column=0, sticky='nsew')
        self.top.columnconfigure(0, weight=1)
        self.top.rowconfigure(0, weight=1)
        T = np.atleast_1d(conditions.T_equilibrium)
        info = (f'{_material_name(settings)}, {settings.get("database_file", "")}: {T.size} temperatures ({T.max():g} to '
                f'{T.min():g} K), {defects.num_defects - len(settings.excluded_defect_names)} of {defects.num_defects} '
                f'defects included, quench to {float(np.ravel(conditions.T_fullquench)[0]):g} K')
        ttk.Label(frame, text=info, wraplength=780).grid(row=0, column=0, columnspan=3, sticky='w')
        ttk.Label(frame, text='Calculation').grid(row=1, column=0, sticky='w', padx=3)
        self.mode_menu = combobox(frame, MODE_NAMES, 1, 1, width=50, value=MODE_NAMES[MODES.index(mode)])
        self.panel = SettingsPanel(frame, conditions, defects, settings)
        self.panel.grid(row=2, column=0, columnspan=3, sticky='nsew', pady=4)
        self.file_row = _ResultsFileRow(self, frame, 3, 'KROGER_results.json')
        self.run_button = ttk.Button(frame, text='Run and show the results', style='Bold.TButton', command=self.on_run)
        self.run_button.grid(row=4, column=0, columnspan=3, sticky='ew', pady=4)
        self.status_text = ttk.Label(frame, text='', wraplength=780)
        self.status_text.grid(row=5, column=0, columnspan=3, sticky='w')
        frame.columnconfigure(1, weight=1)
        frame.rowconfigure(2, weight=1)

    def on_run(self):
        try:
            run_conditions, description = self.panel.apply(self.conditions, self.defects)
            save_file = self.file_row.get()
            results_file('check', save_file)
        except Exception as error:  # shown in a dialog
            self.error(str(error))
            return
        options = Struct(fullquench_flag='On' if chosen_index(self.mode_menu) >= 1 else 'Off',
                         grouping=self.settings.get('grouping'), save_file=save_file, quiet_flag='On')
        description = description or 'full equilibrium, no constraints'
        self.status_text.configure(text='Running...')

        def done(results):
            if not np.all(results.ok):
                self.status_text.configure(text='The calculation failed: ' + str(results.messages[0]))
                return
            self.status_text.configure(text=f'Done ({description}). Saved to {save_file}')
            self.viewer = LoopViewer(save_file)

        self.run_in_background(lambda: loop_calculation(run_conditions, self.defects, [], options), done,
                               lambda message, _details: self.status_text.configure(text='The calculation failed: ' + message),
                               [self.run_button])


class SweepWindow(Window):
    """A KROGER variable sweep (loops.loop_calculation) over one to three variables."""

    num_rows = 3

    def __init__(self, conditions, defects, settings, master=None):
        super().__init__('KROGER: variable sweep', '860x780', master)
        self.conditions = conditions
        self.defects = defects
        self.settings = settings
        self.viewer = None
        material = settings.get('material')
        self.variables = list(material.variables) if material is not None else []
        self.kinds = ['(not used)'] + [v.name for v in self.variables] + ['element total', 'defect concentration',
                                                                         'donor density Nd', 'acceptor density Na']
        self.kind_codes = ['none'] + [f'material {k}' for k in range(len(self.variables))] + ['element', 'defect', 'Nd', 'Na']
        excluded = list(settings.excluded_defect_names)
        present = elements_in_defects(defects, excluded)
        self.element_names = [name for k, name in enumerate(defects.element_names) if present[k]]
        self.defect_names = [name for name in defects.defect_names if name not in excluded]
        frame = ttk.Frame(self.top, padding=6)
        frame.grid(row=0, column=0, sticky='nsew')
        self.top.columnconfigure(0, weight=1)
        self.top.rowconfigure(0, weight=1)
        T = np.atleast_1d(conditions.T_equilibrium)
        info = (f'{_material_name(settings)}: temperatures {values_text(T)} K (set in the main window), '
                f'{len(self.defect_names)} of {defects.num_defects} defects included')
        ttk.Label(frame, text=info, wraplength=820).grid(row=0, column=0, columnspan=3, sticky='w')
        ttk.Label(frame, text='Loop variables (first = outermost)', font=('TkDefaultFont', 10, 'bold')).grid(
            row=1, column=0, columnspan=3, sticky='w')
        self.rows = []
        for row in range(self.num_rows):
            kind = combobox(frame, self.kinds, 2 + row, 0, width=24, command=functools.partial(self.on_kind, row))
            target = ttk.Combobox(frame, values=['-'], state='disabled', width=26)
            target.set('-')
            target.grid(row=2 + row, column=1, sticky='ew', padx=3, pady=2)
            values = ttk.Entry(frame, width=30)
            values.grid(row=2 + row, column=2, sticky='ew', padx=3, pady=2)
            self.rows.append(Struct(kind=kind, target=target, values=values))
        quench = float(np.ravel(conditions.T_fullquench)[0])
        self.fullquench_var = tk.IntVar(master=self.top, value=1)
        ttk.Checkbutton(frame, text=f'also the full quench to {quench:g} K', variable=self.fullquench_var).grid(
            row=5, column=0, columnspan=3, sticky='w')
        self.panel = SettingsPanel(frame, conditions, defects, settings)
        self.panel.grid(row=6, column=0, columnspan=3, sticky='nsew', pady=4)
        self.file_row = _ResultsFileRow(self, frame, 7, 'KROGER_sweep_results.json')
        buttons = ttk.Frame(frame)
        buttons.grid(row=8, column=0, columnspan=3, sticky='ew', pady=4)
        self.run_button = ttk.Button(buttons, text='Run the sweep and analyze it', style='Bold.TButton', command=self.on_run)
        self.run_button.grid(row=0, column=0, sticky='ew')
        ttk.Button(buttons, text='Analyze saved results...', command=self.on_analyze).grid(row=0, column=1, sticky='ew', padx=4)
        buttons.columnconfigure(0, weight=2)
        buttons.columnconfigure(1, weight=1)
        self.status_text = ttk.Label(frame, text='', wraplength=820)
        self.status_text.grid(row=9, column=0, columnspan=3, sticky='w')
        frame.columnconfigure(2, weight=1)
        frame.rowconfigure(6, weight=1)
        if self.variables:
            self.rows[0].kind.set(self.kinds[1])
            self.on_kind(0)

    def on_kind(self, row):
        controls = self.rows[row]
        code = self.kind_codes[chosen_index(controls.kind)]
        controls.target.configure(state='disabled', values=['-'])
        controls.target.set('-')
        if code == 'element':
            controls.target.configure(state='readonly')
            set_choices(controls.target, self.element_names)
            set_text(controls.values, '[1e16 1e17 1e18]')
        elif code == 'defect':
            controls.target.configure(state='readonly')
            set_choices(controls.target, self.defect_names)
            set_text(controls.values, '[1e15 1e16 1e17]')
        elif code in ('Nd', 'Na'):
            set_text(controls.values, 'logspace(15, 18, 4)')
        elif code.startswith('material'):
            set_text(controls.values, self.variables[int(code.split()[1])].default_values)
        else:
            set_text(controls.values, '')

    def loop_variables(self):
        loop_variables = []
        for row, controls in enumerate(self.rows):
            code = self.kind_codes[chosen_index(controls.kind)]
            if code == 'none':
                continue
            values = gui_values(controls.values.get(), f'Loop variable {row + 1} ({controls.kind.get()})')
            target = controls.target.get()
            if code == 'element':
                apply = functools.partial(_set_element_total, target)
                entry = dict(name=f'{target} total', units='cm^-3', values=values, apply=apply)
            elif code == 'defect':
                apply = functools.partial(_set_defect_concentration, target)
                entry = dict(name=target, units='cm^-3', values=values, apply=apply)
            elif code in ('Nd', 'Na'):
                entry = dict(name=code, units='cm^-3', values=values, field=code)
            else:
                variable = self.variables[int(code.split()[1])]
                entry = dict(name=variable.name, units=variable.units, values=values, apply=variable.apply)
            loop_variables.append(entry)
        if not loop_variables:
            raise ValueError('Choose at least one loop variable.')
        return loop_variables

    def on_run(self):
        try:
            loop_variables = self.loop_variables()
            run_conditions, description = self.panel.apply(self.conditions, self.defects)
            save_file = self.file_row.get()
            results_file('check', save_file)
        except Exception as error:  # shown in a dialog
            self.error(str(error))
            return
        options = Struct(fullquench_flag='On' if self.fullquench_var.get() else 'Off', grouping=self.settings.get('grouping'),
                         save_file=save_file, quiet_flag='Off')
        num_points = int(np.prod([np.size(v['values']) for v in loop_variables]))
        self.status_text.configure(text=f'Running {num_points} points x {np.size(run_conditions.T_equilibrium)} temperatures '
                                        '(progress in the terminal)...')
        description = description or 'no extra settings'

        def done(results):
            self.status_text.configure(text=f'Done: {int(np.sum(results.ok))} of {np.size(results.ok)} points solved '
                                            f'({description}). Saved to {save_file}')
            self.viewer = LoopViewer(save_file)

        self.run_in_background(lambda: loop_calculation(run_conditions, self.defects, loop_variables, options), done,
                               lambda message, _details: self.status_text.configure(text='The sweep failed: ' + message),
                               [self.run_button])

    def on_analyze(self):
        self.viewer = LoopViewer()


def _set_element_total(element, conditions, defects, value):
    """Loop variable: the total of one element (the name shows in the saved results)."""
    return set_fixed_element_total(conditions, defects, element, value)


def _set_defect_concentration(defect, conditions, defects, value):
    """Loop variable: the concentration of one defect (the name shows in the saved results)."""
    return set_fixed_defect_concentration(conditions, defects, defect, value)
