"""Panel of the 0D calculation windows with the settings applied to every point
(MATLAB: core/KROGER_gui_settings_panel.m):
  - a material setting (materials.kroger_materials variables, e.g. pO2 or
    [Te]/([Te]+[Cd])) at one value
  - fixed element totals (loops.set_fixed_element_total)
  - fixed defect concentrations (loops.set_fixed_defect_concentration)
The tables are what is run: a ticked row is fixed at its value, an unticked
row is released (equilibrates), also when the problem had fixed it.  The
defects excluded in the main window are already fixed at zero and are not
listed; the element table lists the elements of the included defects (and
any element the problem fixes).
"""

from tkinter import ttk

import numpy as np

from ..loops import elements_in_defects, set_fixed_defect_concentration, set_fixed_element_total
from .values import gui_values
from .widgets import EditableTable, chosen_index, combobox, set_text


def _label(variable):
    return f'{variable.name} ({variable.units})' if variable.units else variable.name


def _number(value, label):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f'{label}: give one number (cm^-3).') from None
    if not np.isfinite(number):
        raise ValueError(f'{label}: give one number (cm^-3).')
    return number


class SettingsPanel(ttk.LabelFrame):
    """The settings panel; apply() returns (conditions, description)."""

    def __init__(self, parent, conditions, defects, settings):
        super().__init__(parent, text='Settings applied to every point')
        material = settings.get('material')
        self.variables = list(material.variables) if material is not None else []
        labels = ['(no material setting)'] + [_label(v) for v in self.variables]
        ttk.Label(self, text='Material setting').grid(row=0, column=0, sticky='w', padx=3, pady=2)
        self.variable_menu = combobox(self, labels, 0, 1, width=28, command=self.on_variable)
        self.variable_edit = ttk.Entry(self, width=16)
        self.variable_edit.grid(row=0, column=2, sticky='ew', padx=3, pady=2)

        # element totals (the elements of the included defects, and fixed ones)
        element_names = list(defects.element_names)
        num_elements = len(element_names)
        flags = np.ravel(conditions.get('fixed_conc_flag', np.zeros(num_elements)))
        is_fixed_element = flags == 1 if flags.size == num_elements else np.zeros(num_elements, dtype=bool)
        excluded = list(settings.get('excluded_defect_names', []))
        listed = np.flatnonzero(elements_in_defects(defects, excluded) | is_fixed_element)
        values = np.ravel(conditions.get('fixed_conc_values', np.zeros(num_elements)))
        element_rows = [[element_names[k], bool(is_fixed_element[k]), float(values[k]) if is_fixed_element[k] else 0.0]
                        for k in listed]
        ttk.Label(self, text='Fixed element totals (cm^-3)').grid(row=1, column=0, columnspan=3, sticky='w', padx=3)
        self.element_table = EditableTable(self, ['element', 'fixed', 'total'], ['text', 'bool', 'number'],
                                           [False, True, True], element_rows, height=5)
        self.element_table.grid(row=2, column=0, columnspan=3, sticky='nsew', padx=3, pady=2)

        # defect concentrations (the included defects)
        defect_names = list(defects.defect_names)
        num_defects = len(defect_names)
        fixed_defects = np.ravel(conditions.get('fixed_defects', np.zeros(num_defects)))
        concentrations = np.ravel(conditions.get('fixed_defects_concentrations', np.zeros(num_defects)))
        defect_rows = []
        for k, name in enumerate(defect_names):
            if name in excluded:
                continue
            is_fixed = fixed_defects.size == num_defects and fixed_defects[k] == 1
            value = float(concentrations[k]) if is_fixed and concentrations.size == num_defects else 0.0
            defect_rows.append([name, bool(is_fixed), value])
        ttk.Label(self, text='Fixed defect concentrations (cm^-3, all chargestates)').grid(row=3, column=0, columnspan=3,
                                                                                          sticky='w', padx=3)
        self.defect_table = EditableTable(self, ['defect', 'fixed', 'concentration'], ['text', 'bool', 'number'],
                                          [False, True, True], defect_rows, height=9)
        self.defect_table.grid(row=4, column=0, columnspan=3, sticky='nsew', padx=3, pady=2)
        self.columnconfigure(1, weight=1)
        self.columnconfigure(2, weight=1)
        self.rowconfigure(4, weight=1)

    def on_variable(self):
        choice = chosen_index(self.variable_menu) - 1
        set_text(self.variable_edit, self.variables[choice].default_value if choice >= 0 else '')

    def set_enabled(self, enabled):
        self.element_table.set_enabled(enabled)
        self.defect_table.set_enabled(enabled)

    def apply(self, conditions, defects, include_constraints=True):
        """The conditions with the settings applied, and a description of them.

        include_constraints False: only the material setting; every element
        and every listed defect is released (full equilibrium).
        """
        conditions = conditions.copy()
        parts = []
        choice = chosen_index(self.variable_menu) - 1
        if choice >= 0:
            variable = self.variables[choice]
            value = gui_values(self.variable_edit.get(), f'Material setting {variable.name}', 'one')[0]
            result = variable.apply(conditions, defects, value)
            if result is not None:
                conditions = result
            parts.append(f'{variable.name} = {value:g}')
        element_names = list(defects.element_names)
        for name, ticked, total in self.element_table.get_data():
            if include_constraints and ticked:
                total = _number(total, f'Fixed total of {name}')
                conditions = set_fixed_element_total(conditions, defects, name, total)
                parts.append(f'[{name}] = {total:g}')
            else:
                flags = np.ravel(conditions.get('fixed_conc_flag', []))
                k = element_names.index(name)
                if flags.size > k and flags[k] == 1:
                    conditions = set_fixed_element_total(conditions, defects, name, np.nan)
        defect_names = list(defects.defect_names)
        for name, ticked, concentration in self.defect_table.get_data():
            if include_constraints and ticked:
                concentration = _number(concentration, f'Fixed concentration of {name}')
                conditions = set_fixed_defect_concentration(conditions, defects, name, concentration)
                parts.append(f'{name} fixed at {concentration:g}')
            else:
                fixed = np.ravel(conditions.get('fixed_defects', []))
                k = defect_names.index(name)
                if fixed.size > k and fixed[k] == 1:
                    conditions = set_fixed_defect_concentration(conditions, defects, name, np.nan)
        return conditions, ', '.join(parts)
