"""Building blocks of the KROGER windows (tkinter): windows, labelled fields,
multi-selection lists, editable tables, tooltips, plot panels and running
calculations without freezing the window."""

import json
import os
import threading
import tkinter as tk
import traceback
from tkinter import filedialog, messagebox, ttk

# Set to True by tests: dialogs are not shown, messages are kept in
# Window.messages, and calculations run in the calling thread.
TESTING = False

from .data import workspace  # noqa: F401,E402  (the stand-in for the MATLAB base workspace)

SETTINGS_FILE = os.path.join(os.path.expanduser('~'), '.pykroger', 'gui_settings.json')


def load_preferences():
    try:
        with open(SETTINGS_FILE, encoding='utf-8') as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return {}


def save_preference(name, value):
    preferences = load_preferences()
    preferences[name] = value
    try:
        os.makedirs(os.path.dirname(SETTINGS_FILE), exist_ok=True)
        with open(SETTINGS_FILE, 'w', encoding='utf-8') as handle:
            json.dump(preferences, handle, indent=1)
    except OSError:
        pass


def tk_root():
    """The Tk root of the application (created, hidden, when a window is opened on its own)."""
    root = tk._default_root
    if root is None:
        root = tk.Tk()
        root.withdraw()
    return root


class Tooltip:
    """Text shown when the pointer rests on a widget (MATLAB TooltipString)."""

    def __init__(self, widget, text):
        self.widget = widget
        self.text = text
        self.window = None
        widget.bind('<Enter>', self.show, add='+')
        widget.bind('<Leave>', self.hide, add='+')

    def show(self, _event=None):
        if not self.text or self.window is not None:
            return
        x = self.widget.winfo_rootx() + 20
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 4
        self.window = tk.Toplevel(self.widget)
        self.window.wm_overrideredirect(True)
        self.window.wm_geometry(f'+{x}+{y}')
        tk.Label(self.window, text=self.text, justify='left', background='#ffffe0', relief='solid', borderwidth=1,
                 wraplength=420).pack()

    def hide(self, _event=None):
        if self.window is not None:
            self.window.destroy()
            self.window = None


def tooltip(widget, text):
    if text:
        Tooltip(widget, text)
    return widget


class Window:
    """A KROGER window: a Toplevel with message dialogs and background runs."""

    def __init__(self, title, geometry=None, master=None):
        self.top = tk.Toplevel(master or tk_root())
        self.top.title(title)
        if geometry:
            self.top.geometry(geometry)
        self.messages = []
        self.running = False
        self.top.protocol('WM_DELETE_WINDOW', self.close)

    def close(self):
        """Closes the window; the application ends when its last window is closed."""
        self.top.destroy()
        root = tk._default_root
        if root is None or TESTING:
            return
        windows = [w for w in root.winfo_children() if isinstance(w, tk.Toplevel) and w.winfo_exists()]
        if not windows and not root.winfo_viewable():
            root.destroy()

    # dialogs -----------------------------------------------------------
    def error(self, message, title='KROGER'):
        self.messages.append(('error', str(message)))
        if not TESTING:
            messagebox.showerror(title, str(message), parent=self.top)

    def info(self, message, title='KROGER'):
        self.messages.append(('info', str(message)))
        if not TESTING:
            messagebox.showinfo(title, str(message), parent=self.top)

    def ask_open(self, title, patterns=(('pyKROGER JSON', '*.json'), ('MATLAB', '*.mat'), ('all files', '*'))):
        if TESTING:
            return ''
        return filedialog.askopenfilename(parent=self.top, title=title, filetypes=list(patterns))

    def ask_save(self, title, patterns=(('pyKROGER JSON', '*.json'),), default_extension='.json'):
        if TESTING:
            return ''
        return filedialog.asksaveasfilename(parent=self.top, title=title, filetypes=list(patterns),
                                            defaultextension=default_extension)

    def ask_folder(self, title):
        if TESTING:
            return ''
        return filedialog.askdirectory(parent=self.top, title=title)

    def update_idletasks(self):
        if not TESTING:
            self.top.update_idletasks()

    # running calculations without freezing the window --------------------
    def run_in_background(self, work, done, failed, buttons=()):
        """work() runs in a thread; done(result) or failed(message, details) in the window's thread."""
        if TESTING:
            try:
                result = work()
            except Exception as error:  # reported in the window
                failed(str(error), traceback.format_exc())
                return
            done(result)
            return
        self.running = True
        for button in buttons:
            button.configure(state='disabled')
        outcome = {}

        def target():
            try:
                outcome['result'] = work()
            except Exception as error:  # reported in the window
                outcome['error'] = (str(error), traceback.format_exc())

        thread = threading.Thread(target=target, daemon=True)
        thread.start()

        def poll():
            if thread.is_alive():
                self.top.after(200, poll)
                return
            self.running = False
            for button in buttons:
                try:
                    button.configure(state='normal')
                except tk.TclError:
                    return
            if 'error' in outcome:
                print(outcome['error'][1])
                failed(*outcome['error'])
            else:
                done(outcome['result'])

        self.top.after(200, poll)


def label(parent, text, row, column=0, help_text='', **grid):
    widget = ttk.Label(parent, text=text, anchor='w')
    widget.grid(row=row, column=column, sticky='w', padx=3, pady=2, **grid)
    return tooltip(widget, help_text)


def entry_row(parent, row, text, value='', help_text='', width=18, column=0):
    """A label and its field on one grid row; returns the field (ttk.Entry with .get/.set via text_of/set_text)."""
    label(parent, text, row, column, help_text)
    field = ttk.Entry(parent, width=width)
    field.insert(0, value)
    field.grid(row=row, column=column + 1, sticky='ew', padx=3, pady=2)
    return tooltip(field, help_text)


def set_text(field, text):
    state = str(field.cget('state')) if 'state' in field.keys() else 'normal'
    if state == 'disabled':
        field.configure(state='normal')
    field.delete(0, 'end')
    field.insert(0, str(text))
    if state == 'disabled':
        field.configure(state='disabled')


def combobox(parent, values, row, column, width=24, command=None, value=None):
    box = ttk.Combobox(parent, values=list(values), state='readonly', width=width)
    if values:
        box.set(value if value is not None else values[0])
    box.grid(row=row, column=column, sticky='ew', padx=3, pady=2)
    if command is not None:
        box.bind('<<ComboboxSelected>>', lambda _event: command())
    return box


def set_choices(box, values, index=0):
    box.configure(values=list(values))
    box.set(values[index] if values else '')


def chosen_index(box):
    values = list(box.cget('values'))
    return values.index(box.get()) if box.get() in values else -1


class MultiList(ttk.Frame):
    """A multi-selection list with a scroll bar (MATLAB listbox with Max = 2)."""

    def __init__(self, parent, height=12, width=30, command=None):
        super().__init__(parent)
        self.listbox = tk.Listbox(self, selectmode='extended', exportselection=False, height=height, width=width)
        scroll = ttk.Scrollbar(self, orient='vertical', command=self.listbox.yview)
        self.listbox.configure(yscrollcommand=scroll.set)
        self.listbox.grid(row=0, column=0, sticky='nsew')
        scroll.grid(row=0, column=1, sticky='ns')
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)
        if command is not None:
            self.listbox.bind('<<ListboxSelect>>', lambda _event: command())
        self.items = []

    def set_items(self, items, selected=()):
        self.items = list(items)
        self.listbox.delete(0, 'end')
        for item in self.items:
            self.listbox.insert('end', item)
        self.select(selected)
        self.listbox.yview_moveto(0)

    def select(self, indices):
        self.listbox.selection_clear(0, 'end')
        for index in indices:
            self.listbox.selection_set(int(index))

    def selected(self):
        return [int(i) for i in self.listbox.curselection()]

    def selected_items(self):
        return [self.items[i] for i in self.selected()]


class EditableTable(ttk.Frame):
    """A table with text, number and tick-box columns (MATLAB uitable).

    kinds: one of 'text', 'number', 'bool' per column; editable: booleans.
    Double-click edits a text or number cell, a click toggles a tick box.
    """

    def __init__(self, parent, columns, kinds, editable, rows=(), height=8, widths=None):
        super().__init__(parent)
        self.columns = list(columns)
        self.kinds = list(kinds)
        self.editable = list(editable)
        self.enabled = True
        self.tree = ttk.Treeview(self, columns=[str(i) for i in range(len(columns))], show='headings', height=height,
                                 selectmode='browse')
        for index, name in enumerate(columns):
            self.tree.heading(str(index), text=name)
            width = widths[index] if widths else (60 if kinds[index] == 'bool' else 120)
            self.tree.column(str(index), width=width, anchor='center' if kinds[index] == 'bool' else 'w', stretch=True)
        scroll = ttk.Scrollbar(self, orient='vertical', command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.grid(row=0, column=0, sticky='nsew')
        scroll.grid(row=0, column=1, sticky='ns')
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)
        self.tree.bind('<Button-1>', self._on_click)
        self.tree.bind('<Double-1>', self._on_double_click)
        self.editor = None
        self.data = []
        self.set_data(rows)

    def _display(self, value, kind):
        if kind == 'bool':
            return '☑' if value else '☐'
        if kind == 'number':
            if isinstance(value, str) or value is None:
                return value or ''
            return f'{float(value):.6g}'
        return str(value)

    def set_data(self, rows):
        self.data = [list(row) for row in rows]
        self.tree.delete(*self.tree.get_children())
        for index, row in enumerate(self.data):
            self.tree.insert('', 'end', iid=str(index), values=[self._display(v, k) for v, k in zip(row, self.kinds)])

    def get_data(self):
        return [list(row) for row in self.data]

    def set_cell(self, row, column, value):
        kind = self.kinds[column]
        if kind == 'bool':
            value = bool(value)
        elif kind == 'number' and not isinstance(value, str):
            value = float(value)
        self.data[row][column] = value
        self.tree.item(str(row), values=[self._display(v, k) for v, k in zip(self.data[row], self.kinds)])

    def set_enabled(self, enabled):
        self.enabled = bool(enabled)

    def _cell(self, event):
        if self.tree.identify_region(event.x, event.y) != 'cell':
            return None, None
        row = self.tree.identify_row(event.y)
        column = self.tree.identify_column(event.x)
        if not row or not column:
            return None, None
        return int(row), int(column[1:]) - 1

    def _on_click(self, event):
        row, column = self._cell(event)
        if row is None or not self.enabled:
            return
        if self.kinds[column] == 'bool' and self.editable[column]:
            self.set_cell(row, column, not self.data[row][column])

    def _on_double_click(self, event):
        row, column = self._cell(event)
        if row is None or not self.enabled or self.kinds[column] == 'bool' or not self.editable[column]:
            return
        x, y, width, height = self.tree.bbox(str(row), f'#{column + 1}')
        self.editor = ttk.Entry(self.tree)
        self.editor.insert(0, '' if self.data[row][column] is None else str(self.data[row][column]))
        self.editor.place(x=x, y=y, width=width, height=height)
        self.editor.focus_set()

        def commit(_event=None):
            if self.editor is None:
                return
            text = self.editor.get().strip()
            self.editor.destroy()
            self.editor = None
            if self.kinds[column] == 'number':
                try:
                    value = float(text) if text else 0.0
                except ValueError:
                    value = text   # kept as typed: reported when the table is used
            else:
                value = text
            self.data[row][column] = value
            self.tree.item(str(row), values=[self._display(v, k) for v, k in zip(self.data[row], self.kinds)])

        self.editor.bind('<Return>', commit)
        self.editor.bind('<FocusOut>', commit)
        self.editor.bind('<Escape>', lambda _event: (self.editor.destroy(), setattr(self, 'editor', None)))


class PlotPanel(ttk.Frame):
    """A matplotlib figure with its navigation toolbar."""

    def __init__(self, parent):
        super().__init__(parent)
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        from matplotlib.figure import Figure
        self.figure = Figure(figsize=(7, 5), dpi=100, layout='tight')
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        toolbar = NavigationToolbar2Tk(self.canvas, self, pack_toolbar=False)
        toolbar.update()
        toolbar.grid(row=1, column=0, sticky='ew')
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky='nsew')
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)

    def draw(self):
        self.canvas.draw_idle()

    def clear(self):
        self.figure.clear()
        self.canvas.draw_idle()
