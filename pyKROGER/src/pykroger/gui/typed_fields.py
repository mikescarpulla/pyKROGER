"""Fields that say what kind of value they take and check it as it is typed.

A TypedField shows, under its entry box, the kind of value it wants (text,
a name, a number with its units, a vector, a matrix, ...) with an example
of the syntax, and turns red with a message when what is typed cannot be
read.  Numbers, vectors and matrices use the MATLAB notation of the other
KROGER fields (pykroger.gui.values): 0.35, 1e-3, [2 1 0 -1], 2:-1:-1,
[-2 0; -1 0].  read_value() returns the value (or raises ValueError with a
message for the user); the kinds and their rules are in KINDS.
"""

import re
import tkinter as tk
from tkinter import ttk

import numpy as np

from .values import evaluate, gui_values
from .widgets import tooltip

KINDS = {
    'text': ('text', 'any text, e.g. Ga2O3 from doped, PBE0'),
    'name': ('a KROGER name', 'letters, digits and _ { } , + - (no ^: charges are added), e.g. V_{Cd}, Cl_{Te}-V_{Cd}'),
    'number': ('one number', 'e.g. 0.35, 1e-3, -1.2'),
    'positive': ('one number above zero', 'e.g. 300, 1e19'),
    'nonnegative': ('one number, zero or above', 'e.g. 0 (immobile) or 1e-3'),
    'integer': ('one whole number', 'e.g. 4'),
    'vector': ('a number, or a vector with one number per item', 'e.g. 0.8, or [1.6 2.1 2.6]'),
    'integer_vector': ('a vector of whole numbers', 'e.g. [2 1 0 -1] or 2:-1:-1'),
    'matrix': ('a matrix, rows separated by ;', 'e.g. [-2 0; -1 0] (one row per item)'),
    'choice': ('one of the listed choices', ''),
    'bool': ('on or off', ''),
}

NAME_PATTERN = re.compile(r'^[A-Za-z0-9_{},+\-. ]+$')


def read_value(text, kind, label='This field', count=None, optional=False):
    """The value of a field's text for its kind; ValueError with a message for the user."""
    text = str(text).strip()
    if optional and not text:
        return None
    if kind == 'text':
        return text
    if kind == 'name':
        if not text:
            raise ValueError(f'{label} is empty: give a name such as V_{{Cd}}.')
        if not NAME_PATTERN.match(text) or text.count('{') != text.count('}'):
            raise ValueError(f'{label}: "{text}" is not a KROGER name. Use letters, digits, spaces and _ {{ }} , + - only, '
                             'with matching braces and no ^ (the charge is added for each charge state), '
                             'e.g. V_{Cd}, Cd_{i,Te} or Cl_{Te}-V_{Cd}.')
        return text
    if kind in ('number', 'positive', 'nonnegative', 'integer'):
        value = float(gui_values(text, label, 'one')[0])
        if kind == 'positive' and not value > 0:
            raise ValueError(f'{label} must be above zero, not {value:g}.')
        if kind == 'nonnegative' and value < 0:
            raise ValueError(f'{label} must be zero or above, not {value:g}.')
        if kind == 'integer':
            if value != round(value):
                raise ValueError(f'{label} must be a whole number, not {value:g}.')
            return int(round(value))
        return value
    if kind in ('vector', 'integer_vector'):
        values = gui_values(text, label)
        if kind == 'integer_vector':
            if np.any(values != np.round(values)):
                raise ValueError(f'{label}: give whole numbers, e.g. [2 1 0 -1] (not "{text}").')
            values = values.astype(int)
        if count is not None and values.size not in (count, 1 if kind == 'vector' else count):
            raise ValueError(f'{label}: give {count} numbers{" (or one for all)" if kind == "vector" else ""}, '
                             f'not {values.size} ("{text}").')
        return values
    if kind == 'matrix':
        rows = [r for r in text.strip().lstrip('[').rstrip(']').split(';')]
        try:
            matrix = [list(np.atleast_1d(evaluate('[' + r + ']'))) for r in rows if r.strip()]
        except (SyntaxError, NameError, TypeError, ValueError, ZeroDivisionError):
            raise ValueError(f'{label}: cannot read "{text}" as a matrix; write rows of numbers separated by ;, '
                             'e.g. [-2 0; -1 0].') from None
        widths = {len(r) for r in matrix}
        if len(widths) != 1:
            raise ValueError(f'{label}: every row needs the same number of numbers ("{text}").')
        if count is not None and len(matrix) != count:
            raise ValueError(f'{label}: give {count} rows, not {len(matrix)} ("{text}").')
        return np.asarray(matrix, dtype=float)
    raise ValueError(f'unknown kind {kind}')


def value_text(value, kind):
    """Text for a field holding value."""
    if value is None:
        return ''
    if kind == 'matrix':
        return '[' + '; '.join(' '.join(f'{v:g}' for v in row) for row in np.atleast_2d(value)) + ']'
    if kind in ('vector', 'integer_vector'):
        array = np.atleast_1d(np.asarray(value, dtype=float))
        if array.size == 1:
            return f'{array[0]:g}'
        return '[' + ' '.join(f'{v:g}' for v in array) + ']'
    if kind in ('number', 'positive', 'nonnegative'):
        return f'{float(value):.6g}'
    return str(value)


class TypedField:
    """A label, an entry box and a line that says what to type (red with the reason when it cannot be read)."""

    def __init__(self, parent, row, label_text, kind, value=None, units='', help_text='', example='', count=None,
                 optional=False, choices=(), width=34, on_change=None):
        self.kind = kind
        self.label_text = label_text
        self.count = count
        self.optional = optional
        self.on_change = on_change
        what, default_example = KINDS[kind]
        unit_text = f' ({units})' if units else ''
        hint = f'{what}{unit_text}' + ('; may be left empty' if optional else '')
        example = example or default_example
        if example:
            hint += f'; {example}'
        self.hint = hint
        self.label = ttk.Label(parent, text=label_text, anchor='w')
        self.label.grid(row=row, column=0, sticky='nw', padx=3, pady=(4, 0))
        tooltip(self.label, help_text or hint)
        self.variable = tk.StringVar(value='' if value is None else value_text(value, kind))
        if kind == 'choice':
            self.widget = ttk.Combobox(parent, values=list(choices), textvariable=self.variable, state='readonly',
                                       width=width)
            self.widget.bind('<<ComboboxSelected>>', lambda _e: self._changed())
        elif kind == 'bool':
            self.flag = tk.BooleanVar(value=bool(value))
            self.widget = ttk.Checkbutton(parent, variable=self.flag, command=self._changed)
        else:
            self.widget = ttk.Entry(parent, textvariable=self.variable, width=width)
            self.variable.trace_add('write', lambda *_a: self._changed())
        self.widget.grid(row=row, column=1, sticky='ew', padx=3, pady=(4, 0))
        tooltip(self.widget, help_text or hint)
        self.message = ttk.Label(parent, text='' if kind in ('bool', 'choice') else hint, foreground='gray40',
                                 wraplength=420, justify='left')
        self.message.grid(row=row + 1, column=1, sticky='w', padx=3)
        self._check()

    def set(self, value):
        if self.kind == 'bool':
            self.flag.set(bool(value))
        else:
            self.variable.set('' if value is None else value_text(value, self.kind))
        self._check()

    def text(self):
        return self.variable.get()

    def get(self):
        """The value; ValueError with the message shown under the field."""
        if self.kind == 'bool':
            return bool(self.flag.get())
        if self.kind == 'choice':
            return self.variable.get()
        return read_value(self.variable.get(), self.kind, self.label_text.rstrip(':'), self.count, self.optional)

    def valid(self):
        return self._check()

    def _check(self):
        if self.kind in ('bool', 'choice'):
            return True
        try:
            self.get()
        except ValueError as error:
            self.message.configure(text=str(error), foreground='red3')
            return False
        self.message.configure(text=self.hint, foreground='gray40')
        return True

    def _changed(self):
        self._check()
        if self.on_change is not None:
            self.on_change()

    def destroy(self):
        for widget in (self.label, self.widget, self.message):
            widget.destroy()
