"""Window for KROGER.D3RP1D anneals (1D drift-diffusion-reaction-Poisson) and
their analysis (MATLAB: D3RP/KROGER_gui_D3RP.m).

  D3RPWindow(settings)             set up and run
  D3RPWindow(None, results_file)   analyze a saved run
The problem (defect and reaction databases, precipitate definitions) is the
kinetic set-up of the material; the anneal, initial state, ambients,
geometry and surfaces are set here (the fields the set-up already holds are
the defaults).  Right: profiles vs depth at any output time (defect
families, chargestates, bands and Fermi levels, element chemical potentials,
precipitate number density, mean radius and atoms held), the precipitate
size distribution at a chosen depth and time, and depth-integrated totals
and precipitate densities vs time.  Every plotted data set can be saved.
"""

import tkinter as tk
from tkinter import ttk

import numpy as np

from ..d3rp.common import set_solver_defaults
from ..d3rp.run import D3RP1D
from ..io import load_json, save_json
from ..kinetics import crystal_direction_vector, kinetic_defects_left_out
from ..loops import loop_export, results_file
from ..struct import Struct
from .data import D3RP_QUANTITIES as QUANTITIES
from .data import d3rp_quantity_items as quantity_items
from .data import precips_list, profiles, seed_cells, size_distribution, size_grid, time_series
from .materials import kinetic_problem
from .plot_extracted import plot_extracted
from .values import gui_values, times_text, values_text
from .widgets import MultiList, PlotPanel, Window, chosen_index, combobox, entry_row, set_text, tooltip, workspace

HISTOGRAM_X = ['size distribution vs radius (nm)', 'size distribution vs size (units)']
HISTOGRAM_Y = ['number per size cell (cm^-3)', 'number per unit size (cm^-3)', 'number per nm of radius (cm^-3 nm^-1)']


def _text(conditions, field, default):
    if field not in conditions:
        return default
    value = conditions[field]
    if isinstance(value, str):
        return value
    value = np.atleast_1d(np.asarray(value, dtype=float)).ravel()
    return f'{value[0]:.6g}' if value.size == 1 else values_text(value)


class D3RPWindow(Window):
    """KROGER.D3RP1D: set up, run and analyze an anneal."""

    def __init__(self, settings=None, results_file_name='', master=None):
        super().__init__('KROGER.D3RP1D: profiles vs depth', '1500x900', master)
        self.settings = settings
        self.result = None
        self.element_names = []
        self.extracted = None
        self.kinetic_conditions = None
        self.kinetic_defects = None
        self.rxns = None
        self.precips = None
        top = self.top

        # left: the calculation
        left = ttk.LabelFrame(top, text='KROGER.D3RP1D: anneal', padding=4)
        left.grid(row=0, column=0, sticky='nsew')
        self.problem_text = ttk.Label(left, text='No kinetic problem loaded (analysis only).', wraplength=420)
        self.problem_text.grid(row=0, column=0, columnspan=2, sticky='w')
        self.anneal_edit = entry_row(left, 1, 'anneal temperature (K)', '900')
        self.times_edit = entry_row(left, 2, 'output times (s)', 'logspace(-6, 3, 19)')
        ttk.Label(left, text='initial state').grid(row=3, column=0, sticky='w', padx=3)
        self.init_menu = combobox(left, ['fullquench', 'equilibrium'], 3, 1)
        self.init_T_edit = entry_row(left, 4, 'T initial equilibrium (K)', '1173', 'Temperature of the initial (growth) equilibrium (K)')
        self.ambient_label = ttk.Label(left, text='ambient')
        self.ambient_label.grid(row=5, column=0, columnspan=2, sticky='w', padx=3)
        self.ambient_init_edit = entry_row(left, 6, '  initial (growth)', '', 'Ambient of the initial (growth) equilibrium')
        self.ambient_left_edit = entry_row(left, 7, '  front face', '', 'Ambient at the front face during the anneal')
        self.ambient_right_edit = entry_row(left, 8, '  back face', '', 'Ambient at the back face during the anneal')
        self.closed_names_edit = entry_row(left, 9, 'closed elements', '',
                                           'Elements that cannot leave the wafer (their totals stay fixed), separated by spaces')
        self.closed_totals_edit = entry_row(left, 10, 'their totals (cm^-3)', '', 'One total for each closed element')
        direction_help = ('Thickness (um), and the crystallographic direction of the depth (the diffusion direction): (hkl) = '
                          'normal to a wafer cut on (hkl), e.g. (001) or (-201); [uvw] = lattice direction, e.g. [010]. Used '
                          'when the setup has diffusion_anisotropy_flag = On; empty = none')
        tooltip(ttk.Label(left, text='thickness (um), direction'), direction_help).grid(row=11, column=0, sticky='w', padx=3)
        geometry = ttk.Frame(left)
        geometry.grid(row=11, column=1, sticky='ew')
        self.thickness_edit = tooltip(ttk.Entry(geometry, width=10), 'thickness (um)')
        self.thickness_edit.insert(0, '200')
        self.thickness_edit.grid(row=0, column=0, padx=2)
        self.direction_edit = tooltip(ttk.Entry(geometry, width=10), direction_help)
        self.direction_edit.grid(row=0, column=1, padx=2)
        mesh_help = 'Mesh: first cell at the surface h0 (nm), growth ratio between cells, largest cell hmax (um)'
        tooltip(ttk.Label(left, text='mesh h0, ratio, hmax'), mesh_help).grid(row=12, column=0, sticky='w', padx=3)
        mesh = ttk.Frame(left)
        mesh.grid(row=12, column=1, sticky='ew')
        self.h0_edit = tooltip(ttk.Entry(mesh, width=6), 'h0 (nm)')
        self.ratio_edit = tooltip(ttk.Entry(mesh, width=6), 'growth ratio')
        self.hmax_edit = tooltip(ttk.Entry(mesh, width=6), 'hmax (um)')
        for column, (field, value) in enumerate(((self.h0_edit, '1'), (self.ratio_edit, '1.15'), (self.hmax_edit, '5'))):
            field.insert(0, value)
            field.grid(row=0, column=column, padx=2)
        ttk.Label(left, text='mirror symmetry').grid(row=13, column=0, sticky='w', padx=3)
        self.symmetry_menu = combobox(left, ['Auto', 'On', 'Off'], 13, 1)
        tooltip(ttk.Label(left, text='surface exchange, v (cm/s)'), 'Surface exchange: Dirichlet (surface at equilibrium with '
                'the ambient) or Robin with the surface velocity v (cm/s)').grid(row=14, column=0, sticky='w', padx=3)
        exchange = ttk.Frame(left)
        exchange.grid(row=14, column=1, sticky='ew')
        self.exchange_menu = combobox(exchange, ['Dirichlet', 'Robin'], 0, 0, width=10)
        self.velocity_edit = ttk.Entry(exchange, width=8)
        self.velocity_edit.insert(0, '1')
        self.velocity_edit.grid(row=0, column=1, padx=2)
        tooltip(ttk.Label(left, text='surface EF (eV)'), 'Surface Fermi level: reference (bulk, Ec or Ev), then the front and '
                'back values relative to it (eV)').grid(row=15, column=0, sticky='w', padx=3)
        surface_EF = ttk.Frame(left)
        surface_EF.grid(row=15, column=1, sticky='ew')
        self.EFs_menu = combobox(surface_EF, ['bulk', 'Ec', 'Ev'], 0, 0, width=6)
        self.EFs_left_edit = ttk.Entry(surface_EF, width=7)
        self.EFs_right_edit = ttk.Entry(surface_EF, width=7)
        for column, field in enumerate((self.EFs_left_edit, self.EFs_right_edit)):
            field.insert(0, '0')
            field.grid(row=0, column=1 + column, padx=2)
        tooltip(ttk.Label(left, text='surface growth'), 'Surface growth Off/On, the growing element and its sites (0-based '
                'indices into num_sites)').grid(row=16, column=0, sticky='w', padx=3)
        growth = ttk.Frame(left)
        growth.grid(row=16, column=1, sticky='ew')
        self.growth_menu = combobox(growth, ['Off', 'On'], 0, 0, width=5)
        self.growth_element_edit = ttk.Entry(growth, width=7)
        self.growth_element_edit.grid(row=0, column=1, padx=2)
        self.growth_sites_edit = ttk.Entry(growth, width=9)
        self.growth_sites_edit.grid(row=0, column=2, padx=2)
        self.precips_var = tk.IntVar(master=top, value=0)
        self.precips_box = ttk.Checkbutton(left, text='precipitates', variable=self.precips_var, state='disabled')
        self.precips_box.grid(row=17, column=0, sticky='w')
        self.seed_density_edit = entry_row(left, 18, 'seeds (cm^-3)', '0', 'Seed precipitates present at the start (cm^-3)')
        self.seed_size_edit = entry_row(left, 19, 'seed size (units)', '1000')
        self.grid_edit = entry_row(left, 20, 'size grid', '', 'Precipitate size grid: explicit sizes, max size, bin ratio')
        ttk.Label(left, text='Defects to simulate (selected)').grid(row=21, column=0, columnspan=2, sticky='w')
        self.defect_list = MultiList(left, height=6, width=40)
        self.defect_list.grid(row=22, column=0, columnspan=2, sticky='nsew')
        self.file_edit = entry_row(left, 23, 'results file', results_file('default', 'KROGER_D3RP1D_results.json'))
        self.run_button = ttk.Button(left, text='Run KROGER.D3RP1D: anneal', style='Bold.TButton', command=self.on_run)
        self.run_button.grid(row=24, column=0, columnspan=2, sticky='ew', pady=3)
        self.status_text = ttk.Label(left, text='', wraplength=420)
        self.status_text.grid(row=25, column=0, columnspan=2, sticky='w')
        left.columnconfigure(1, weight=1)
        left.rowconfigure(22, weight=1)

        # right: the analysis
        analysis = ttk.Frame(top, padding=4)
        analysis.grid(row=0, column=1, sticky='nsew')
        ttk.Button(analysis, text='Load results...', command=self.on_load).grid(row=0, column=0, sticky='w')
        self.results_text = ttk.Label(analysis, text='no results', wraplength=280)
        self.results_text.grid(row=1, column=0, columnspan=2, sticky='w')
        ttk.Label(analysis, text='Quantity').grid(row=2, column=0, sticky='w')
        self.quantity_menu = combobox(analysis, QUANTITIES, 2, 1, width=34, command=self.on_quantity)
        ttk.Label(analysis, text='Items (one curve each)').grid(row=3, column=0, columnspan=2, sticky='w')
        self.item_list = MultiList(analysis, height=16, width=40)
        self.item_list.grid(row=4, column=0, columnspan=2, sticky='nsew')
        ttk.Label(analysis, text='Output time').grid(row=5, column=0, columnspan=2, sticky='w')
        self.time_menu = combobox(analysis, ['-'], 6, 0, width=36)
        self.time_menu.grid(columnspan=2)
        ttk.Label(analysis, text='Depth (um)').grid(row=7, column=0, sticky='w')
        self.depth_edit = ttk.Entry(analysis, width=10)
        self.depth_edit.insert(0, '10')
        self.depth_edit.grid(row=7, column=1, sticky='w')
        self.histogram_x_menu = combobox(analysis, HISTOGRAM_X, 8, 0, width=36)
        self.histogram_x_menu.grid(columnspan=2)
        self.histogram_y_menu = combobox(analysis, HISTOGRAM_Y, 9, 0, width=36)
        self.histogram_y_menu.grid(columnspan=2)
        self.log_x_var = tk.IntVar(master=top, value=1)
        self.log_y_var = tk.IntVar(master=top, value=1)
        scales = ttk.Frame(analysis)
        scales.grid(row=10, column=0, columnspan=2, sticky='w')
        ttk.Checkbutton(scales, text='log x', variable=self.log_x_var).grid(row=0, column=0)
        ttk.Checkbutton(scales, text='log y', variable=self.log_y_var).grid(row=0, column=1)
        ttk.Button(analysis, text='Plot', style='Bold.TButton', command=self.on_plot).grid(row=11, column=0, columnspan=2,
                                                                                           sticky='ew', pady=3)
        saving = ttk.Frame(analysis)
        saving.grid(row=12, column=0, columnspan=2, sticky='ew')
        ttk.Button(saving, text='Save data...', command=self.on_save).grid(row=0, column=0, padx=1)
        ttk.Button(saving, text='Save text...', command=lambda: self.on_save('.txt')).grid(row=0, column=1, padx=1)
        ttk.Button(saving, text='To workspace', command=self.on_to_workspace).grid(row=0, column=2, padx=1)
        analysis.rowconfigure(4, weight=1)
        self.plot = PlotPanel(top)
        self.plot.grid(row=0, column=2, sticky='nsew')
        top.columnconfigure(2, weight=1)
        top.rowconfigure(0, weight=1)
        if settings is not None:
            self.load_kinetic_problem()
        if results_file_name:
            self.load_results(results_file_name)

    # the calculation ---------------------------------------------------------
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
                                         f'window), {num_types} precipitate types')
        self.ambient_label.configure(text='ambient: ' + material.ambient_description)
        set_text(self.closed_names_edit, ' '.join(material.closed_element_names))
        set_text(self.closed_totals_edit, ' '.join(f'{v:g}' for v in material.closed_element_totals))
        self.show_inputs(self.kinetic_conditions, material.default_ambient)
        if num_types:
            first = precips_list(self.precips)[0]
            self.precips_box.configure(state='normal')
            self.precips_var.set(1)
            set_text(self.grid_edit, f'{first.N_explicit:g} {first.N_max:g} {first.bin_ratio:g}')

    def show_inputs(self, conditions, default_ambient):
        """The fields of a set-up or of a loaded run in the input boxes."""
        set_text(self.ambient_init_edit, _text(conditions, 'ambient_init', default_ambient))
        set_text(self.ambient_left_edit, _text(conditions, 'ambient_left', default_ambient))
        set_text(self.ambient_right_edit, _text(conditions, 'ambient_right', default_ambient))
        if 'fixed_element_names' in conditions:
            set_text(self.closed_names_edit, ' '.join(conditions.fixed_element_names))
            set_text(self.closed_totals_edit, ' '.join(f'{v:g}' for v in np.ravel(conditions.fixed_element_concs)))
        for field, name, default in ((self.anneal_edit, 'T_anneal', '900'), (self.init_T_edit, 'T_init', '1173'),
                                     (self.thickness_edit, 'thickness_um', '200'), (self.direction_edit, 'depth_direction', ''),
                                     (self.h0_edit, 'mesh_h0_nm', '1'), (self.ratio_edit, 'mesh_ratio', '1.15'),
                                     (self.hmax_edit, 'mesh_hmax_um', '5'), (self.velocity_edit, 'surface_velocity_cm_s', '1'),
                                     (self.EFs_left_edit, 'EFs_left_eV', '0'), (self.EFs_right_edit, 'EFs_right_eV', '0'),
                                     (self.growth_element_edit, 'growth_element', ''),
                                     (self.growth_sites_edit, 'growth_element_sites', '')):
            set_text(field, _text(conditions, name, default))
        for menu, name in ((self.init_menu, 'init_mode'), (self.symmetry_menu, 'symmetry_flag'),
                           (self.exchange_menu, 'surface_exchange_flag'), (self.EFs_menu, 'EFs_ref'),
                           (self.growth_menu, 'surface_growth_flag')):
            if conditions.get(name) in list(menu.cget('values')):
                menu.set(conditions[name])
        if 't_out' in conditions:
            set_text(self.times_edit, times_text(conditions.t_out))

    def anneal_conditions(self):
        conditions = self.kinetic_conditions.copy()
        material = self.settings.material
        if material.ambient_mu_function:
            conditions.ambient_mu_function = material.ambient_mu_function
        if 'solver' not in conditions:
            set_solver_defaults(conditions)

        def number(field, label):
            return float(gui_values(field.get(), label, 'one')[0])

        def ambient(field, label):
            values = gui_values(field.get(), label, 'optional')
            return float(values[0]) if values.size == 1 else values

        conditions.T_anneal = number(self.anneal_edit, 'Anneal temperature (K)')
        conditions.t_out = gui_values(self.times_edit.get(), 'Output times (s)')
        conditions.init_mode = self.init_menu.get()
        conditions.T_init = number(self.init_T_edit, 'T of the initial equilibrium (K)')
        conditions.ambient_init = ambient(self.ambient_init_edit, 'Initial (growth) ambient')
        conditions.ambient_left = ambient(self.ambient_left_edit, 'Ambient at the front face')
        conditions.ambient_right = ambient(self.ambient_right_edit, 'Ambient at the back face')
        names_text = self.closed_names_edit.get().strip()
        conditions.fixed_element_names = names_text.split() if names_text else []
        conditions.fixed_element_concs = list(gui_values(self.closed_totals_edit.get(), 'Totals of the elements that cannot '
                                                         'leave (cm^-3)', 'optional')) if names_text else []
        if len(conditions.fixed_element_names) != len(conditions.fixed_element_concs):
            raise ValueError('Give one total for each element that cannot leave.')
        conditions.thickness_um = number(self.thickness_edit, 'Thickness (um)')
        conditions.depth_direction = self.direction_edit.get().strip()
        if conditions.depth_direction and 'lattice_constants_A' in conditions and 'lattice_angles_deg' in conditions:
            try:
                crystal_direction_vector(conditions.depth_direction, conditions.lattice_constants_A, conditions.lattice_angles_deg)
            except Exception as error:
                raise ValueError(f'Direction: {error}') from None
        conditions.mesh_h0_nm = number(self.h0_edit, 'Mesh h0 (nm)')
        conditions.mesh_ratio = number(self.ratio_edit, 'Mesh ratio')
        conditions.mesh_hmax_um = number(self.hmax_edit, 'Mesh hmax (um)')
        conditions.symmetry_flag = self.symmetry_menu.get()
        conditions.surface_exchange_flag = self.exchange_menu.get()
        conditions.surface_velocity_cm_s = number(self.velocity_edit, 'Surface velocity (cm/s)')
        conditions.EFs_ref = self.EFs_menu.get()
        conditions.EFs_left_eV = number(self.EFs_left_edit, 'Surface EF at the front face (eV)')
        conditions.EFs_right_eV = number(self.EFs_right_edit, 'Surface EF at the back face (eV)')
        conditions.surface_growth_flag = self.growth_menu.get()
        if conditions.surface_growth_flag == 'On':
            conditions.growth_element = self.growth_element_edit.get().strip()
            conditions.growth_element_sites = [int(v) for v in gui_values(self.growth_sites_edit.get(), 'Sites of the growth element')]
        selected = self.defect_list.selected_items()
        conditions.kinetic_defect_list = selected if len(selected) < len(self.defect_list.items) else []
        run_precips = None
        if self.precips_var.get() and self.precips is not None:
            run_precips = size_grid(self.precips, gui_values(self.grid_edit.get(), 'Size grid'))
            conditions.precips_init_cells = []
            seed_density = number(self.seed_density_edit, 'Seed precipitates (cm^-3)')
            if seed_density > 0:
                conditions.precips_init_cells = seed_cells(self.kinetic_defects, conditions, self.rxns, run_precips,
                                                           conditions.T_anneal, seed_density,
                                                           number(self.seed_size_edit, 'Seed size (units)'))
        return conditions, run_precips

    def on_run(self):
        if self.kinetic_defects is None:
            self.error('No kinetic problem: open this window from the KROGER main window with a material.')
            return
        try:
            conditions, run_precips = self.anneal_conditions()
            file_name = self.file_edit.get().strip()
            results_file('check', file_name)
        except Exception as error:  # shown in a dialog
            self.error(str(error))
            return
        self.status_text.configure(text='Running (progress in the terminal; this can take minutes)...')
        defects, rxns = self.kinetic_defects, self.rxns

        def done(result):
            saved = Struct(D3RP_sol=result, conditions=conditions, defects=defects, rxns=rxns, precips=run_precips)
            try:
                save_json(file_name, saved, 'pyKROGER KROGER.D3RP1D results')
            except Exception as error:  # the run is kept in the window
                self.show_results(result, list(defects.element_names), 'this run (not saved)')
                self.status_text.configure(text=f'Done: {result.nsteps} steps, but not saved: {error}')
                return
            self.status_text.configure(text=f'Done: {result.nsteps} steps. Saved to {file_name}')
            self.load_results(file_name)

        self.run_in_background(lambda: D3RP1D(conditions, defects, rxns, run_precips), done,
                               lambda message, _details: self.status_text.configure(text='The anneal failed: ' + message),
                               [self.run_button])

    # the analysis ----------------------------------------------------------------
    def on_load(self):
        path = self.ask_open('KROGER.D3RP1D results')
        if path:
            self.load_results(path)

    def load_results(self, file_name):
        loaded = load_json(file_name)
        if 'D3RP_sol' not in loaded or 'prof' not in loaded.D3RP_sol:
            self.error('This file has no KROGER.D3RP1D result (D3RP_sol).')
            return
        element_names = list(loaded.defects.element_names) if 'defects' in loaded else []
        if self.kinetic_defects is None and 'conditions' in loaded:
            self.show_inputs(loaded.conditions, '')
            if 'defects' in loaded:
                names = list(loaded.defects.defect_names)
                chosen = list(loaded.conditions.get('kinetic_defect_list', []))
                self.defect_list.set_items(names, [k for k, n in enumerate(names) if not chosen or n in chosen])
            self.problem_text.configure(text='Inputs of the loaded run (to run, open this window from the KROGER main window).')
        self.show_results(loaded.D3RP_sol, element_names, file_name)

    def show_results(self, result, element_names, source):
        previous = set(self.item_list.selected_items())
        self.result = result
        self.element_names = element_names
        t = np.ravel(result.t)
        self.results_text.configure(text=f'{source}: {t.size} output times up to {t[-1]:g} s')
        labels = [f'{k + 1}: t = {t[k]:.4g} s' for k in range(t.size)]
        self.time_menu.configure(values=labels)
        self.time_menu.set(labels[-1])
        self.on_quantity()
        kept = [k for k, name in enumerate(self.item_list.items) if name in previous]
        if kept:
            self.item_list.select(kept)
        self.on_plot(quiet=True)

    def on_quantity(self):
        if self.result is None:
            return
        quantity = chosen_index(self.quantity_menu)
        items = quantity_items(self.result, self.element_names, quantity)
        self.item_list.set_items(items, [0] if items else [])
        if quantity in (0, 8):
            biggest = np.max(np.asarray(self.result.prof[-1].Cfam), axis=0)
            self.item_list.select(np.flatnonzero(biggest >= 1e-3 * biggest.max()))

    def on_plot(self, quiet=False):
        if self.result is None:
            if not quiet:
                self.error('Run or load a calculation first.')
            return
        quantity = chosen_index(self.quantity_menu)
        selected = self.item_list.selected()
        if not selected:
            self.clear_plot(quiet, 'Choose at least one item.')
            return
        output = max(chosen_index(self.time_menu), 0)
        try:
            depth_um = float(self.depth_edit.get())
        except ValueError:
            depth_um = 0.0
        try:
            if quantity == 7:
                self.extracted = size_distribution(self.result, selected[0], output, depth_um,
                                                   chosen_index(self.histogram_x_menu), chosen_index(self.histogram_y_menu))
            elif quantity >= 8:
                self.extracted = time_series(self.result, self.element_names, quantity, selected, depth_um)
            else:
                self.extracted = profiles(self.result, self.element_names, quantity, selected, output)
        except Exception as error:  # shown in a dialog (or the plot is cleared)
            self.clear_plot(quiet, str(error))
            return
        scales = dict(log_x=bool(self.log_x_var.get()), log_y=False,
                      log_data=bool(self.log_y_var.get()) and quantity not in (2, 3))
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
        workspace['D3RP_sol'] = self.result
        print('KROGER.D3RP1D: the plotted data are in pykroger.gui.workspace["extracted"], the full result in ["D3RP_sol"]')
