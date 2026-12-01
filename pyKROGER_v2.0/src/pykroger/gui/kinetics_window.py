"""Window for the 0D kinetic calculations KROGER.SQ and KROGER.DK and their
analysis (MATLAB: core/KROGER_gui_DK.m).

  KineticsWindow(settings, 'SQ')             KROGER.SQ: continuous cooling from
                                             equilibrium (sequential quenching)
  KineticsWindow(settings, 'DK')             KROGER.DK: defect kinetics with
                                             generation sources and illumination
  KineticsWindow(None, mode, results_file)   analyze a saved run
The problem (defect and reaction databases, precipitate definitions) is the
kinetic set-up of the material.  Left: the temperature history T(t), the
ambient, the elements that cannot leave, the sinks (slab thickness, other
sinks), precipitates with optional seeds and the defects to simulate.  DK
adds (middle): the initial state ('equilibrium' at T(1), or 'fullquench':
equilibrium at T init, frozen and re-equilibrated at T(1)), the generation
sources (name, species separated by ' + ', coefficients, rate, on and off
times) and the light (dbt params function, band-to-band generation, trap
photoionization transitions, on and off times).  Right: the results vs
temperature or time - defect families, chargestates, Fermi level, element
totals (optionally with the equilibrium with the ambient at each T), the
precipitate number density, mean radius and atoms held, the precipitate
size distribution at any output time, and the generation rates and light
intensity.  Every plotted data set can be saved (loops.loop_export).
"""

import tkinter as tk
from tkinter import ttk

import numpy as np

from ..io import load_json, save_json
from ..kinetics import DK, SQ, ambient_mu_table, kinetic_defects_left_out
from ..loops import loop_export, results_file
from ..struct import Struct
from .data import (KINETIC_QUANTITIES as QUANTITIES, curves, generation_sources, histogram,
                   kinetic_quantity_items as quantity_items, optical_transitions, precips_list, seed_cells, size_grid)
from .materials import kinetic_problem
from .plot_extracted import plot_extracted
from .values import gui_values, values_text
from .widgets import (EditableTable, MultiList, PlotPanel, Window, chosen_index, combobox, entry_row, set_text, tooltip,
                      workspace)

HISTOGRAM_X = ['vs radius (nm)', 'vs size (units)']
HISTOGRAM_Y = ['number per size cell (cm^-3)', 'number per unit size (cm^-3)', 'number per nm of radius (cm^-3 nm^-1)']


class KineticsWindow(Window):
    """KROGER.SQ or KROGER.DK: set up, run and analyze."""

    def __init__(self, settings=None, mode='SQ', results_file_name='', master=None):
        self.is_DK = mode == 'DK'
        self.window_name = 'KROGER.DK: defect kinetics' if self.is_DK else 'KROGER.SQ: continuous cooling'
        super().__init__(self.window_name, '1500x880', master)
        self.mode = mode
        self.settings = settings
        self.sol = None
        self.extracted = None
        self.kinetic_conditions = None
        self.kinetic_defects = None
        self.rxns = None
        self.precips = None
        top = self.top

        # left: the calculation
        left = ttk.LabelFrame(top, text=self.window_name, padding=4)
        left.grid(row=0, column=0, sticky='nsew')
        self.problem_text = ttk.Label(left, text='No kinetic problem loaded (analysis only).', wraplength=320)
        self.problem_text.grid(row=0, column=0, columnspan=2, sticky='w')
        self.time_edit = entry_row(left, 1, 'times (s)', '[0 873]')
        self.temperature_edit = entry_row(left, 2, 'temperatures (K)', '[1173 300]')
        ramp_help = 'T start and T end (K) and the cooling rate (K/s); Fill writes the times and temperatures above'
        ramp = ttk.Frame(left)
        ramp.grid(row=3, column=0, columnspan=2, sticky='ew')
        tooltip(ttk.Label(ramp, text='ramp'), ramp_help).grid(row=0, column=0, padx=3)
        self.start_edit = tooltip(ttk.Entry(ramp, width=7), 'T start (K)')
        self.end_edit = tooltip(ttk.Entry(ramp, width=7), 'T end (K)')
        self.rate_edit = tooltip(ttk.Entry(ramp, width=6), 'cooling rate (K/s)')
        for column, (field, value) in enumerate(((self.start_edit, '1173'), (self.end_edit, '300'), (self.rate_edit, '1'))):
            field.insert(0, value)
            field.grid(row=0, column=1 + column, padx=2)
        tooltip(ttk.Button(ramp, text='Fill', width=5, command=self.on_fill), ramp_help).grid(row=0, column=4, padx=2)
        self.output_edit = entry_row(left, 4, 'output points', '101')
        self.ambient_label = ttk.Label(left, text='ambient')
        self.ambient_label.grid(row=5, column=0, sticky='w', padx=3)
        self.ambient_edit = ttk.Entry(left)
        self.ambient_edit.grid(row=5, column=1, sticky='ew', padx=3)
        self.closed_names_edit = entry_row(left, 6, 'closed elements', '',
                                           'Elements that cannot leave the crystal (their totals stay fixed), separated by spaces')
        self.closed_totals_edit = entry_row(left, 7, 'their totals (cm^-3)', '', 'One total for each closed element')
        self.slab_edit = entry_row(left, 8, 'slab thickness (cm)', '0.1', 'Both faces are sinks; Inf = no surfaces')
        self.k2_edit = entry_row(left, 9, 'other sinks k2 (cm^-2)', '0', 'Sink strength of dislocations and other sinks (cm^-2)')
        self.precips_var = tk.IntVar(master=top, value=0)
        self.precips_box = ttk.Checkbutton(left, text='precipitates', variable=self.precips_var, state='disabled')
        self.precips_box.grid(row=10, column=0, sticky='w')
        self.seed_density_edit = entry_row(left, 11, 'seeds (cm^-3)', '0', 'Seed precipitates present at the start (cm^-3)')
        self.seed_size_edit = entry_row(left, 12, 'seed size (units)', '1000')
        self.grid_edit = entry_row(left, 13, 'size grid', '', 'Precipitate size grid: explicit sizes, max size, bin ratio')
        ttk.Label(left, text='Defects to simulate (selected)').grid(row=14, column=0, columnspan=2, sticky='w')
        self.defect_list = MultiList(left, height=8, width=36)
        self.defect_list.grid(row=15, column=0, columnspan=2, sticky='nsew')
        self.file_edit = entry_row(left, 16, 'results file', results_file('default', f'KROGER_{mode}_results.json'))
        self.run_button = ttk.Button(left, text='Run ' + self.window_name, style='Bold.TButton', command=self.on_run)
        self.run_button.grid(row=17, column=0, columnspan=2, sticky='ew', pady=3)
        self.status_text = ttk.Label(left, text='', wraplength=320)
        self.status_text.grid(row=18, column=0, columnspan=2, sticky='w')
        left.columnconfigure(1, weight=1)
        left.rowconfigure(15, weight=1)

        # middle (DK): initial state, generation sources and light
        column = 1
        if self.is_DK:
            middle = ttk.LabelFrame(top, text='Initial state, generation and light', padding=4)
            middle.grid(row=0, column=1, sticky='nsew')
            column = 2
            ttk.Label(middle, text='initial state').grid(row=0, column=0, sticky='w', padx=3)
            self.init_menu = combobox(middle, ['equilibrium', 'fullquench'], 0, 1, width=14)
            self.init_T_edit = entry_row(middle, 1, 'T init (K)', '1173', 'Equilibrium temperature of the fullquench initial state (K)')
            ttk.Label(middle, text='output times').grid(row=2, column=0, sticky='w', padx=3)
            self.spacing_menu = combobox(middle, ['log-spaced', 'linear'], 2, 1, width=14)
            tooltip(ttk.Label(middle, text='Generation sources'), "One source per row: a name, its species separated by "
                    "' + ' (with spaces), their coefficients, the rate (cm^-3 s^-1) and the on and off times (s)").grid(
                row=3, column=0, columnspan=2, sticky='w')
            self.source_table = EditableTable(middle, ['name', 'species', 'coefficients', 'rate', 'on (s)', 'off (s)'],
                                              ['text', 'text', 'text', 'number', 'number', 'number'], [True] * 6,
                                              [['', '', '', 0.0, 0.0, 0.0] for _ in range(4)], height=5,
                                              widths=[60, 110, 70, 60, 45, 45])
            self.source_table.grid(row=4, column=0, columnspan=2, sticky='nsew')
            ttk.Label(middle, text='Light (dbt optics package)', font=('TkDefaultFont', 10, 'bold')).grid(
                row=5, column=0, columnspan=2, sticky='w', pady=(8, 0))
            self.dbt_edit = entry_row(middle, 6, 'dbt params function', '')
            self.band_to_band_var = tk.IntVar(master=top, value=0)
            ttk.Checkbutton(middle, text='band-to-band generation', variable=self.band_to_band_var).grid(
                row=7, column=0, columnspan=2, sticky='w')
            self.light_time_edit = entry_row(middle, 8, 'light on, off (s)', '')
            tooltip(ttk.Label(middle, text='Trap photoionization'), 'One transition per row: the occupied chargestate (with '
                    'the extra electron) and the empty one').grid(row=9, column=0, columnspan=2, sticky='w')
            self.transition_table = EditableTable(middle, ['occupied', 'empty'], ['text', 'text'], [True, True],
                                                  [['', ''] for _ in range(4)], height=5)
            self.transition_table.grid(row=10, column=0, columnspan=2, sticky='nsew')
            ttk.Label(middle, text='Species names: see "Chargestates and carriers" after a run (e^{-}, h^{+}, V_{Cd}^{-2}, ...).',
                      wraplength=300).grid(row=11, column=0, columnspan=2, sticky='w')
            middle.columnconfigure(1, weight=1)

        # right: the analysis
        analysis = ttk.Frame(top, padding=4)
        analysis.grid(row=0, column=column, sticky='nsew')
        ttk.Button(analysis, text='Load results...', command=self.on_load).grid(row=0, column=0, sticky='w')
        self.results_text = ttk.Label(analysis, text='no results', wraplength=260)
        self.results_text.grid(row=1, column=0, columnspan=2, sticky='w')
        ttk.Label(analysis, text='Quantity').grid(row=2, column=0, sticky='w')
        self.quantity_menu = combobox(analysis, QUANTITIES, 2, 1, width=26, command=self.on_quantity)
        ttk.Label(analysis, text='Items (one curve each)').grid(row=3, column=0, columnspan=2, sticky='w')
        self.item_list = MultiList(analysis, height=16, width=34)
        self.item_list.grid(row=4, column=0, columnspan=2, sticky='nsew')
        ttk.Label(analysis, text='x axis').grid(row=5, column=0, sticky='w')
        self.x_menu = combobox(analysis, ['temperature (K)', 'time (s)'], 5, 1, width=16)
        self.equilibrium_var = tk.IntVar(master=top, value=0)
        tooltip(ttk.Checkbutton(analysis, text='with the ambient equilibrium at each T', variable=self.equilibrium_var),
                'Equilibrium with the ambient (closed elements at their totals), which a thick slab with immobile or trapped '
                'defects cannot reach').grid(row=6, column=0, columnspan=2, sticky='w')
        ttk.Label(analysis, text='Size distribution at').grid(row=7, column=0, columnspan=2, sticky='w')
        self.time_menu = combobox(analysis, ['-'], 8, 0, width=30)
        self.time_menu.grid(columnspan=2)
        self.histogram_x_menu = combobox(analysis, HISTOGRAM_X, 9, 0, width=30)
        self.histogram_x_menu.grid(columnspan=2)
        self.histogram_y_menu = combobox(analysis, HISTOGRAM_Y, 10, 0, width=30)
        self.histogram_y_menu.grid(columnspan=2)
        self.log_x_var = tk.IntVar(master=top, value=0)
        self.log_y_var = tk.IntVar(master=top, value=1)
        scales = ttk.Frame(analysis)
        scales.grid(row=11, column=0, columnspan=2, sticky='w')
        ttk.Checkbutton(scales, text='log x', variable=self.log_x_var).grid(row=0, column=0)
        ttk.Checkbutton(scales, text='log y', variable=self.log_y_var).grid(row=0, column=1)
        ttk.Button(analysis, text='Plot', style='Bold.TButton', command=self.on_plot).grid(row=12, column=0, columnspan=2,
                                                                                           sticky='ew', pady=3)
        saving = ttk.Frame(analysis)
        saving.grid(row=13, column=0, columnspan=2, sticky='ew')
        ttk.Button(saving, text='Save data...', command=self.on_save).grid(row=0, column=0, padx=1)
        ttk.Button(saving, text='Save text...', command=lambda: self.on_save('.txt')).grid(row=0, column=1, padx=1)
        ttk.Button(saving, text='To workspace', command=self.on_to_workspace).grid(row=0, column=2, padx=1)
        analysis.rowconfigure(4, weight=1)
        self.plot = PlotPanel(top)
        self.plot.grid(row=0, column=column + 1, sticky='nsew')
        top.columnconfigure(column + 1, weight=1)
        top.rowconfigure(0, weight=1)
        if self.is_DK:
            self.x_menu.set('time (s)')
            self.log_x_var.set(1)
        if settings is not None:
            self.load_kinetic_problem()
        if results_file_name:
            self.load_results(results_file_name)

    # the calculation ------------------------------------------------------
    def load_kinetic_problem(self):
        material = self.settings.material
        self.problem_text.configure(text=f'Setting up the kinetic problem of {material.name}...')
        self.update_idletasks()
        try:
            self.kinetic_conditions, self.kinetic_defects, self.rxns, self.precips = kinetic_problem(material)
        except Exception as error:  # shown in the window
            self.problem_text.configure(text=f'Could not set up the kinetic problem: {error}')
            return
        names = list(self.kinetic_defects.defect_names)
        left_out = kinetic_defects_left_out(self.kinetic_defects, self.settings.excluded_defect_names)
        self.defect_list.set_items(names, np.flatnonzero(~left_out))
        num_types = len(precips_list(self.precips))
        self.problem_text.configure(text=f'{material.name}: {len(names)} defects ({int(np.sum(left_out))} left out in the main '
                                         f'window), {int(self.rxns.num_rxns)} reactions, {num_types} precipitate types')
        self.ambient_label.configure(text=material.ambient_description)
        set_text(self.ambient_edit, material.default_ambient)
        closed_names = list(material.closed_element_names)
        closed_totals = list(material.closed_element_totals)
        if 'fixed_element_names' in self.kinetic_conditions:
            closed_names = list(self.kinetic_conditions.fixed_element_names)
            closed_totals = list(np.ravel(self.kinetic_conditions.fixed_element_concs))
        set_text(self.closed_names_edit, ' '.join(closed_names))
        set_text(self.closed_totals_edit, ' '.join(f'{v:g}' for v in closed_totals))
        if 'T_anneal' in self.kinetic_conditions:
            set_text(self.start_edit, f'{float(self.kinetic_conditions.T_anneal):g}')
            self.on_fill()
        if num_types:
            first = precips_list(self.precips)[0]
            self.precips_box.configure(state='normal')
            self.precips_var.set(1)
            set_text(self.grid_edit, f'{first.N_explicit:g} {first.N_max:g} {first.bin_ratio:g}')
        if self.is_DK:
            dbt = material.get('dbt_params')
            set_text(self.dbt_edit, getattr(dbt, '__name__', '') if dbt is not None else '')
            # an isothermal hour at the start temperature
            start = gui_values(self.start_edit.get(), 'T start (K)', 'one')[0]
            set_text(self.time_edit, '[0 3600]')
            set_text(self.temperature_edit, values_text([start, start]))

    def on_fill(self):
        """Times and temperatures of a ramp from T start to T end at the rate."""
        try:
            T_start = gui_values(self.start_edit.get(), 'T start (K)', 'one')[0]
            T_end = gui_values(self.end_edit.get(), 'T end (K)', 'one')[0]
            rate = gui_values(self.rate_edit.get(), 'Rate (K/s)', 'one')[0]
            if rate <= 0:
                raise ValueError('Rate (K/s): give a rate above zero.')
        except ValueError as error:
            self.error(str(error))
            return
        set_text(self.time_edit, values_text([0, abs(T_start - T_end) / rate]))
        set_text(self.temperature_edit, values_text([T_start, T_end]))

    def run_conditions(self):
        conditions = self.kinetic_conditions.copy()
        material = self.settings.material
        if material.ambient_mu_function:
            conditions.ambient_mu_function = material.ambient_mu_function
        times = gui_values(self.time_edit.get(), 'Times (s)')
        temperatures = gui_values(self.temperature_edit.get(), 'Temperatures (K)')
        if times.size != temperatures.size or times.size < 2:
            raise ValueError('Give the same number (at least 2) of times and temperatures.')
        num_outputs = int(round(gui_values(self.output_edit.get(), 'Output points', 'one')[0]))
        output_times = np.linspace(times[0], times[-1], num_outputs)
        if self.is_DK and chosen_index(self.spacing_menu) == 0:
            duration = times[-1] - times[0]
            output_times = times[0] + np.concatenate([[0], np.logspace(np.log10(duration) - 9, np.log10(duration), num_outputs - 1)])
        names_text = self.closed_names_edit.get().strip()
        conditions.fixed_element_names = names_text.split() if names_text else []
        totals = gui_values(self.closed_totals_edit.get(), 'Totals of the elements that cannot leave (cm^-3)', 'optional')
        conditions.fixed_element_concs = list(totals) if names_text else []
        if len(conditions.fixed_element_names) != len(conditions.fixed_element_concs):
            raise ValueError('Give one total for each element that cannot leave.')
        selected = self.defect_list.selected_items()
        conditions.kinetic_defect_list = selected if len(selected) < len(self.defect_list.items) else []
        ambient = gui_values(self.ambient_edit.get(), 'Ambient', 'optional')
        ambient = float(ambient[0]) if ambient.size == 1 else ambient
        if not self.is_DK:
            conditions.SQ_time = times
            conditions.SQ_T = temperatures
            conditions.SQ_t_out = output_times
            conditions.SQ_ambient = ambient
            conditions.SQ_slab_thickness = gui_values(self.slab_edit.get(), 'Slab thickness (cm)', 'one')[0]
            conditions.SQ_k2_extra = gui_values(self.k2_edit.get(), 'Other sink strength k2 (cm^-2)', 'one')[0]
            conditions.DK_verbose = 0
            return conditions
        conditions.DK_time = times
        conditions.DK_T = temperatures
        conditions.DK_t_out = output_times
        conditions.DK_init = self.init_menu.get()
        conditions.DK_init_T = gui_values(self.init_T_edit.get(), 'T init for fullquench (K)', 'one')[0]
        T_range = np.concatenate([temperatures, [conditions.DK_init_T]])
        conditions.DK_mu_T = np.linspace(T_range.min(), T_range.max(), 46)
        conditions.DK_mu = ambient_mu_table(conditions.DK_mu_T, ambient, conditions, self.kinetic_defects)
        conditions.DK_slab_thickness = gui_values(self.slab_edit.get(), 'Slab thickness (cm)', 'one')[0]
        conditions.DK_k2_extra = gui_values(self.k2_edit.get(), 'Other sink strength k2 (cm^-2)', 'one')[0]
        conditions.DK_verbose = 0
        conditions.DK_generation = generation_sources(self.source_table.get_data())
        conditions.DK_optical_transitions = optical_transitions(self.transition_table.get_data())
        conditions.DK_band_to_band = 'On' if self.band_to_band_var.get() else 'Off'
        light_times = gui_values(self.light_time_edit.get(), 'Light on, off (s)', 'optional')
        if light_times.size == 2:
            conditions.DK_light_time = light_times
            conditions.DK_light_intensity = np.array([1.0, 1.0])
        elif light_times.size:
            raise ValueError('Give the light on and off times as two numbers (or leave it empty: always on).')
        return conditions

    def dbt_params(self, conditions):
        """The dbt params of the light, when the run has light."""
        has_light = self.is_DK and (len(conditions.DK_optical_transitions) > 0 or conditions.DK_band_to_band == 'On')
        if not has_light:
            return None
        name = self.dbt_edit.get().strip()
        if not name:
            raise ValueError('The light needs a dbt params function (e.g. dbt_params of pykroger.materials.cdte).')
        material = self.settings.material
        function = material.get('dbt_params')
        if function is None or getattr(function, '__name__', '') != name:
            from ..functions import resolve
            function = resolve(name)
        return function()

    def on_run(self):
        if self.kinetic_defects is None:
            self.error('No kinetic problem: open this window from the KROGER main window with a material.')
            return
        try:
            conditions = self.run_conditions()
            dbt = self.dbt_params(conditions)
            run_precips = None
            if self.precips_var.get() and self.precips is not None:
                run_precips = size_grid(self.precips, gui_values(self.grid_edit.get(), 'Size grid'))
                seed_density = gui_values(self.seed_density_edit.get(), 'Seed precipitates (cm^-3)', 'one')[0]
                if seed_density > 0:
                    T_first = float(np.ravel(conditions.DK_T if self.is_DK else conditions.SQ_T)[0])
                    seeds = seed_cells(self.kinetic_defects, conditions, self.rxns, run_precips, T_first, seed_density,
                                       gui_values(self.seed_size_edit.get(), 'Seed size (units)', 'one')[0])
                    conditions['DK_init_precips' if self.is_DK else 'SQ_init_precips'] = seeds
            file_name = self.file_edit.get().strip()
            results_file('check', file_name)
        except Exception as error:  # shown in a dialog
            self.error(str(error))
            return
        self.status_text.configure(text='Running (this can take minutes)...')
        defects, rxns = self.kinetic_defects, self.rxns

        def work():
            if self.is_DK:
                return DK(conditions, defects, rxns, run_precips, dbt)
            return SQ(conditions, defects, rxns, run_precips)

        def done(sol):
            saved = Struct(sol=sol, conditions=conditions, defects=defects, rxns=rxns, precips=run_precips, dbt_params=dbt)
            try:
                save_json(file_name, saved, f'pyKROGER {self.mode} results')
            except Exception as error:  # the run is kept in the window
                self.show_results(sol, 'this run (not saved)')
                self.status_text.configure(text=f'Done: {sol.nsteps} steps, but not saved: {error}')
                return
            self.status_text.configure(text=f'Done: {sol.nsteps} steps. Saved to {file_name}')
            self.load_results(file_name)

        self.run_in_background(work, done, lambda message, _details: self.status_text.configure(text='The run failed: ' + message),
                               [self.run_button])

    # the analysis -------------------------------------------------------------
    def on_load(self):
        path = self.ask_open('KROGER.SQ / KROGER.DK results')
        if path:
            self.load_results(path)

    def load_results(self, file_name):
        loaded = load_json(file_name)
        if 'sol' not in loaded or 'Cfam' not in loaded.sol:
            self.error('This file has no KROGER.DK or KROGER.SQ result (sol).')
            return
        if self.kinetic_defects is None and 'conditions' in loaded:
            self.show_run_inputs(loaded)
        self.show_results(loaded.sol, file_name)

    def show_run_inputs(self, loaded):
        """The inputs of a loaded run, for reference."""
        conditions = loaded.conditions
        prefix = 'DK_' if self.is_DK else 'SQ_'

        def show(field, name):
            if name in conditions:
                value = np.atleast_1d(np.asarray(conditions[name], dtype=float))
                set_text(field, values_text(value) if value.size > 1 else f'{value[0]:.6g}')

        show(self.time_edit, prefix + 'time')
        show(self.temperature_edit, prefix + 'T')
        if np.size(conditions.get(prefix + 'time', [])) == 2:
            times = np.ravel(conditions[prefix + 'time'])
            temperatures = np.ravel(conditions[prefix + 'T'])
            set_text(self.start_edit, f'{temperatures[0]:.6g}')
            set_text(self.end_edit, f'{temperatures[-1]:.6g}')
            set_text(self.rate_edit, f'{abs(temperatures[-1] - temperatures[0]) / (times[-1] - times[0]):.4g}')
        if prefix + 't_out' in conditions:
            set_text(self.output_edit, str(np.size(conditions[prefix + 't_out'])))
        show(self.ambient_edit, 'SQ_ambient')
        show(self.slab_edit, prefix + 'slab_thickness')
        show(self.k2_edit, prefix + 'k2_extra')
        if 'fixed_element_names' in conditions:
            set_text(self.closed_names_edit, ' '.join(conditions.fixed_element_names))
            set_text(self.closed_totals_edit, ' '.join(f'{v:g}' for v in np.ravel(conditions.fixed_element_concs)))
        if self.is_DK:
            show(self.init_T_edit, 'DK_init_T')
            if conditions.get('DK_init') in ('equilibrium', 'fullquench'):
                self.init_menu.set(conditions.DK_init)
        if 'defects' in loaded:
            names = list(loaded.defects.defect_names)
            chosen = list(conditions.get('kinetic_defect_list', []))
            self.defect_list.set_items(names, [k for k, n in enumerate(names) if not chosen or n in chosen])
        self.problem_text.configure(text='Inputs of the loaded run (to run, open this window from the KROGER main window).')

    def show_results(self, sol, source):
        """The new results, plotted at once with the same quantity and items."""
        previous = set(self.item_list.selected_items())
        self.sol = sol
        T = np.ravel(sol.T)
        t = np.ravel(sol.t)
        self.results_text.configure(text=f'{source}: {T[0]:g} to {T[-1]:g} K in {t[-1] - t[0]:g} s, {t.size} outputs')
        labels = [f'{k + 1}: t = {t[k]:.4g} s, T = {T[k]:.1f} K' for k in range(t.size)]
        self.time_menu.configure(values=labels)
        self.time_menu.set(labels[-1])
        self.on_quantity()
        kept = [k for k, name in enumerate(self.item_list.items) if name in previous]
        if kept:
            self.item_list.select(kept)
        self.on_plot(quiet=True)

    def on_quantity(self):
        if self.sol is None:
            return
        quantity = chosen_index(self.quantity_menu)
        items = quantity_items(self.sol, quantity)
        self.item_list.set_items(items, [0] if items else [])
        if quantity == 0:
            biggest = np.max(np.asarray(self.sol.Cfam), axis=1)
            self.item_list.select(np.flatnonzero(biggest >= 1e-3 * biggest.max()))

    def on_plot(self, quiet=False):
        if self.sol is None:
            if not quiet:
                self.error('Run or load a calculation first.')
            return
        quantity = chosen_index(self.quantity_menu)
        selected = self.item_list.selected()
        if not selected:
            self.clear_plot(quiet, 'Choose at least one item.')
            return
        try:
            if quantity == 7:
                if 'precips_size_grid' not in self.sol:
                    raise ValueError('This run has no precipitate size distribution (no precipitates).')
                output = max(chosen_index(self.time_menu), 0)
                self.extracted = histogram(self.sol.precips_size_grid, np.asarray(self.sol.z)[:, output], selected[0],
                                           chosen_index(self.histogram_x_menu), chosen_index(self.histogram_y_menu),
                                           ['t', 'T'], [np.ravel(self.sol.t)[output], np.ravel(self.sol.T)[output]])
            else:
                self.extracted = curves(self.sol, quantity, selected, chosen_index(self.x_menu), bool(self.equilibrium_var.get()))
        except Exception as error:  # shown in a dialog (or the plot is cleared)
            self.clear_plot(quiet, str(error))
            return
        scales = dict(log_x=bool(self.log_x_var.get()), log_y=False, log_data=bool(self.log_y_var.get()) and quantity != 2,
                      reverse_x=quantity < 7 and chosen_index(self.x_menu) == 0)
        plot_extracted(self.plot.figure, self.extracted, scales)
        self.plot.draw()

    def clear_plot(self, quiet, message):
        if quiet:
            self.plot.clear()
            self.extracted = None
        else:
            self.error(message)

    def on_save(self, extension='.json', path=None):
        if self.extracted is None:
            self.error('Plot a data set first.')
            return
        if path is None:
            patterns = (('text', '*.txt'), ('CSV', '*.csv')) if extension == '.txt' else (('pyKROGER JSON', '*.json'),
                                                                                         ('MATLAB', '*.mat'))
            path = self.ask_save('Save the plotted data', patterns, extension)
        if path:
            loop_export(self.extracted, path)

    def on_to_workspace(self):
        if self.extracted is None:
            self.error('Plot a data set first.')
            return
        workspace['extracted'] = self.extracted
        workspace['DK_sol'] = self.sol
        print(f'{self.window_name}: the plotted data are in pykroger.gui.workspace["extracted"], the full result in '
              '["DK_sol"]')
