"""Window for looking at KROGER loop results (loops.loop_calculation) and
extracting lower-dimensional data sets from them (MATLAB: core/KROGER_loop_viewer.m).

  LoopViewer()               opens the window; use "Load results"
  LoopViewer(results_file)   opens it with a results file (.json)
  LoopViewer(results)        opens it with a results Struct
Steps: 1. load a results file (its dimensions: temperature and every looped
variable); 2. choose the stage (equilibrium or full quench), the table
(chargestates, defects, groups, carriers, elements) and one or more items
(each its own curve or surface; "sum selected items" plots their sum);
3. for every dimension choose its role: x axis, y axis, or held at one of
its values (one axis plots a curve, two axes a surface); 4. plot, then save
the data set (.json, .mat or text) or put it in pykroger.gui.workspace
('extracted').  The item lists leave out items that are zero everywhere.  A
loaded file is plotted at once: the x axis is the first varying loop variable
(else T), on a log scale when it spans two decades or more, and the items
selected are the largest ones (within 1e-3 of the largest).
"""

import tkinter as tk
from tkinter import ttk

import numpy as np

from ..io import load_json
from ..loops import loop_export, loop_extract
from ..struct import Struct
from .data import dimension_labels, listed_items
from .plot_extracted import plot_extracted
from .widgets import MultiList, PlotPanel, Window, chosen_index, combobox, set_choices, workspace

ROLES = ['x axis', 'y axis', 'held at']


class LoopViewer(Window):
    """The loop viewer window."""

    def __init__(self, results_file=None, master=None):
        super().__init__('KROGER loop viewer', '1250x760', master)
        self.results = None
        self.listed = np.zeros(0, dtype=int)
        self.dimension_rows = []
        self.extracted = None
        top = self.top
        controls = ttk.Frame(top, padding=6)
        controls.grid(row=0, column=0, sticky='nsew')
        self.plot = PlotPanel(top)
        self.plot.grid(row=0, column=1, sticky='nsew')
        top.columnconfigure(1, weight=1)
        top.rowconfigure(0, weight=1)
        ttk.Button(controls, text='Load results...', command=self.on_load).grid(row=0, column=0, sticky='w')
        self.file_text = ttk.Label(controls, text='no results loaded', wraplength=330)
        self.file_text.grid(row=1, column=0, columnspan=2, sticky='w')
        ttk.Label(controls, text='Stage').grid(row=2, column=0, sticky='w')
        self.stage_menu = combobox(controls, ['equilibrium'], 2, 1, width=22, command=self.on_table_change)
        ttk.Label(controls, text='Table').grid(row=3, column=0, sticky='w')
        self.table_menu = combobox(controls, ['cs'], 3, 1, width=22, command=self.on_table_change)
        ttk.Label(controls, text='Items (one curve each)').grid(row=4, column=0, sticky='w')
        self.sum_var = tk.IntVar(master=top, value=0)
        ttk.Checkbutton(controls, text='sum selected items', variable=self.sum_var).grid(row=4, column=1, sticky='w')
        self.item_list = MultiList(controls, height=14, width=40)
        self.item_list.grid(row=5, column=0, columnspan=2, sticky='nsew')
        ttk.Label(controls, text='Dimensions: role and held value').grid(row=6, column=0, columnspan=2, sticky='w')
        self.dimension_frame = ttk.Frame(controls)
        self.dimension_frame.grid(row=7, column=0, columnspan=2, sticky='ew')
        scales = ttk.Frame(controls)
        scales.grid(row=8, column=0, columnspan=2, sticky='w', pady=4)
        self.log_x_var = tk.IntVar(master=top, value=0)
        self.log_y_var = tk.IntVar(master=top, value=0)
        self.log_data_var = tk.IntVar(master=top, value=1)
        for column, (text, variable) in enumerate((('log x', self.log_x_var), ('log y', self.log_y_var),
                                                   ('log data', self.log_data_var))):
            ttk.Checkbutton(scales, text=text, variable=variable).grid(row=0, column=column, padx=4)
        ttk.Button(controls, text='Plot', style='Bold.TButton', command=self.on_plot).grid(row=9, column=0, columnspan=2,
                                                                                           sticky='ew', pady=4)
        saving = ttk.Frame(controls)
        saving.grid(row=10, column=0, columnspan=2, sticky='ew')
        ttk.Button(saving, text='Save data...', command=self.on_save).grid(row=0, column=0, padx=2)
        ttk.Button(saving, text='Save text...', command=lambda: self.on_save('.txt')).grid(row=0, column=1, padx=2)
        ttk.Button(saving, text='To workspace', command=self.on_to_workspace).grid(row=0, column=2, padx=2)
        controls.rowconfigure(5, weight=1)
        if results_file is not None:
            self.load_results(results_file)

    def on_load(self):
        path = self.ask_open('KROGER loop results')
        if path:
            self.load_results(path)

    def load_results(self, source):
        if isinstance(source, str):
            loaded = load_json(source)
            name = source
        else:
            loaded = source
            name = 'results from the workspace'
        results = loaded.get('results', loaded) if hasattr(loaded, 'get') else loaded
        if 'dimension_names' not in results or 'equilibrium' not in results:
            self.error('This file has no results of loops.loop_calculation.', 'KROGER loop viewer')
            return
        self.results = results
        self.file_text.configure(text=f'{name}   (dimensions: {", ".join(dimension_labels(results))})')
        stages = [stage for stage in ('equilibrium', 'fullquench') if stage in results]
        set_choices(self.stage_menu, stages)
        self.build_dimension_controls()
        self.item_list.set_items([])
        self.on_table_change()
        self.on_plot(quiet=True)

    def build_dimension_controls(self):
        for child in self.dimension_frame.winfo_children():
            child.destroy()
        self.dimension_rows = []
        results = self.results
        labels = dimension_labels(results)
        values = [np.atleast_1d(results.T)] + [np.atleast_1d(v) for v in results.loop_values]
        sizes = np.array([v.size for v in values])
        varying = np.flatnonzero(sizes > 1)
        loop_varying = varying[varying > 0]
        default_x = int(loop_varying[0]) if loop_varying.size else (int(varying[0]) if varying.size else 0)
        # a default x axis spanning two decades or more starts on a log scale
        x_values = values[default_x]
        self.log_x_var.set(int(bool(np.all(x_values > 0) and x_values.max() >= 100 * x_values.min())))
        for dimension, (text, dimension_values) in enumerate(zip(labels, values)):
            ttk.Label(self.dimension_frame, text=text).grid(row=dimension, column=0, sticky='w')
            role = combobox(self.dimension_frame, ROLES, dimension, 1, width=8,
                            value=ROLES[0] if dimension == default_x else ROLES[2])
            held = combobox(self.dimension_frame, [f'{v:.4g}' for v in dimension_values], dimension, 2, width=10)
            self.dimension_rows.append(Struct(role=role, value=held))

    def stage(self):
        return self.stage_menu.get()

    def on_table_change(self):
        if self.results is None:
            return
        stage = self.stage()
        tables = list(dict.keys(self.results[stage]))
        current = self.table_menu.get()
        set_choices(self.table_menu, tables, tables.index(current) if current in tables else 0)
        table = self.table_menu.get()
        previous = set(self.item_list.selected_items()) if self.listed.size else set()
        all_names = list(self.results.item_names[table])
        self.listed, largest = listed_items(self.results[stage][table])
        names = [all_names[k] for k in self.listed]
        selected = [k for k, name in enumerate(names) if name in previous] or list(largest)
        self.item_list.set_items(names, selected)

    def on_plot(self, quiet=False):
        if self.results is None:
            return
        items = [int(self.listed[k]) for k in self.item_list.selected()]
        if not items:
            if not quiet:
                self.error('Choose at least one item.', 'KROGER loop viewer')
            return
        roles = [chosen_index(row.role) for row in self.dimension_rows]
        held = [max(chosen_index(row.value), 0) for row in self.dimension_rows]
        x_dimension = [d for d, role in enumerate(roles) if role == 0]
        y_dimension = [d for d, role in enumerate(roles) if role == 1]
        if len(x_dimension) > 1 or len(y_dimension) > 1:
            self.error('Choose at most one x axis and one y axis.', 'KROGER loop viewer')
            return
        if not x_dimension and y_dimension:
            x_dimension, y_dimension = y_dimension, []
        combine = 'sum' if self.sum_var.get() else 'separate'
        try:
            self.extracted = loop_extract(self.results, self.stage(), self.table_menu.get(), items, x_dimension + y_dimension,
                                          held, combine)
        except Exception as error:  # shown in a dialog
            self.error(str(error), 'KROGER loop viewer')
            return
        scales = dict(log_x=bool(self.log_x_var.get()), log_y=bool(self.log_y_var.get()), log_data=bool(self.log_data_var.get()))
        plot_extracted(self.plot.figure, self.extracted, scales)
        self.plot.draw()

    def on_save(self, extension='.json', path=None):
        if self.extracted is None:
            self.error('Plot a data set first.', 'KROGER loop viewer')
            return
        if path is None:
            patterns = (('text', '*.txt'), ('CSV', '*.csv')) if extension == '.txt' else (('pyKROGER JSON', '*.json'),
                                                                                         ('MATLAB', '*.mat'))
            path = self.ask_save('Save the extracted data', patterns, extension)
        if path:
            loop_export(self.extracted, path)

    def on_to_workspace(self):
        if self.extracted is None:
            self.error('Plot a data set first.', 'KROGER loop viewer')
            return
        workspace['extracted'] = self.extracted
        print('KROGER loop viewer: the plotted data are in pykroger.gui.workspace["extracted"]')
