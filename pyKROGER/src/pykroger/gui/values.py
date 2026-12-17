"""Numbers typed into the fields of the KROGER windows.

MATLAB: core/KROGER_gui_values.m.  A field holds a number, a vector or an
expression in MATLAB notation (2100:-100:500, logspace(-8, 0, 5),
[1e16 1e17 1e18], 0.5 + (-2:2)*1e-5); Python lists and ** also work.
The expressions are parsed here (no eval): numbers, + - * / ^ (and .* ./ .^
**), parentheses, colon ranges, [ ] concatenation (elements separated by
commas or spaces, rows by ;) and the functions logspace, linspace, exp,
log, log10, log2, sqrt, abs, round, floor, ceil, ones, zeros and the
constants pi, Inf, NaN.
"""

import re

import numpy as np

_TOKEN = re.compile(r"""
    (?P<number>(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)
  | (?P<name>[A-Za-z_][A-Za-z_0-9]*(?:\.[A-Za-z_][A-Za-z_0-9]*)*)
  | (?P<op>\.\*|\./|\.\^|\*\*|[-+*/^:(),;\[\]'])
  | (?P<space>\s+)
""", re.VERBOSE)

_FUNCTIONS = {
    'exp': np.exp, 'log': np.log, 'log10': np.log10, 'log2': np.log2, 'sqrt': np.sqrt, 'abs': np.abs,
    'round': np.round, 'floor': np.floor, 'ceil': np.ceil,
}
_CONSTANTS = {'pi': np.pi, 'Inf': np.inf, 'inf': np.inf, 'NaN': np.nan, 'nan': np.nan, 'true': 1.0, 'false': 0.0}


class _Token:
    def __init__(self, kind, text, space_before, space_after):
        self.kind = kind
        self.text = text
        self.space_before = space_before
        self.space_after = space_after


def _tokenize(text):
    raw = []
    position = 0
    while position < len(text):
        match = _TOKEN.match(text, position)
        if not match:
            raise SyntaxError(f'unexpected character {text[position]!r}')
        raw.append((match.lastgroup, match.group()))
        position = match.end()
    tokens = []
    for index, (kind, value) in enumerate(raw):
        if kind == 'space':
            continue
        before = index > 0 and raw[index - 1][0] == 'space'
        after = index + 1 < len(raw) and raw[index + 1][0] == 'space'
        tokens.append(_Token(kind, value, before, after))
    return tokens


def _colon_range(start, step, stop):
    start, step, stop = (float(np.ravel(v)[0]) for v in (start, step, stop))
    if step == 0 or (stop - start) * step < 0 or not np.isfinite(start + step + stop):
        return np.zeros(0)
    count = int(np.floor((stop - start) / step * (1 + 1e-10) + 1e-10))
    return start + np.arange(count + 1) * step


class _Parser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.position = 0
        self.in_brackets = 0

    def peek(self, offset=0):
        index = self.position + offset
        return self.tokens[index] if index < len(self.tokens) else None

    def take(self, text=None):
        token = self.peek()
        if token is None or (text is not None and token.text != text):
            expected = text if text is not None else 'more input'
            raise SyntaxError(f'expected {expected}')
        self.position += 1
        return token

    def parse(self):
        value = self.expression()
        if self.peek() is not None:
            raise SyntaxError(f'unexpected {self.peek().text!r}')
        return value

    def expression(self):
        first = self.additive()
        if self.peek() is not None and self.peek().text == ':':
            self.take(':')
            second = self.additive()
            if self.peek() is not None and self.peek().text == ':':
                self.take(':')
                third = self.additive()
                return _colon_range(first, second, third)
            return _colon_range(first, 1.0, second)
        return first

    def _element_boundary(self):
        """Inside [ ], a space followed by a new term starts a new element ([1 -2] = two elements)."""
        token = self.peek()
        if not self.in_brackets or token is None or not token.space_before:
            return False
        if token.text in ('+', '-'):
            return not token.space_after
        return token.kind in ('number', 'name') or token.text in ('(', '[')

    def additive(self):
        value = self.term()
        while self.peek() is not None and self.peek().text in ('+', '-') and not self._element_boundary():
            operator = self.take().text
            right = self.term()
            value = value + right if operator == '+' else value - right
        return value

    def term(self):
        value = self.unary()
        while self.peek() is not None and self.peek().text in ('*', '/', '.*', './'):
            operator = self.take().text
            right = self.unary()
            value = value * right if operator in ('*', '.*') else value / right
        return value

    def unary(self):
        token = self.peek()
        if token is not None and token.text in ('-', '+'):
            self.take()
            value = self.unary()
            return -value if token.text == '-' else value
        return self.power()

    def power(self):
        value = self.postfix()
        while self.peek() is not None and self.peek().text in ('^', '.^', '**'):
            self.take()
            exponent = self.unary()
            value = np.power(value, exponent)
        return value

    def postfix(self):
        value = self.primary()
        while self.peek() is not None and self.peek().text == "'" and not self.peek().space_before:
            self.take()
        return value

    def primary(self):
        token = self.peek()
        if token is None:
            raise SyntaxError('incomplete expression')
        if token.kind == 'number':
            self.take()
            return np.array(float(token.text))
        if token.text == '(':
            self.take('(')
            saved = self.in_brackets
            self.in_brackets = 0
            value = self.expression()
            self.in_brackets = saved
            self.take(')')
            return value
        if token.text == '[':
            return self.matrix()
        if token.kind == 'name':
            self.take()
            name = token.text
            for prefix in ('np.', 'numpy.'):
                if name.startswith(prefix):
                    name = name[len(prefix):]
            if self.peek() is not None and self.peek().text == '(' and not (self.in_brackets and self.peek().space_before):
                return self.call(name)
            if name in _CONSTANTS:
                return np.array(_CONSTANTS[name])
            raise NameError(f'unknown name {token.text}')
        raise SyntaxError(f'unexpected {token.text!r}')

    def arguments(self):
        self.take('(')
        saved = self.in_brackets
        self.in_brackets = 0
        arguments = []
        if self.peek() is not None and self.peek().text != ')':
            arguments.append(self.expression())
            while self.peek() is not None and self.peek().text == ',':
                self.take(',')
                arguments.append(self.expression())
        self.in_brackets = saved
        self.take(')')
        return arguments

    def call(self, name):
        arguments = self.arguments()
        scalars = [float(np.ravel(a)[0]) if np.size(a) else np.nan for a in arguments]
        if name in ('logspace', 'linspace'):
            if len(arguments) not in (2, 3):
                raise TypeError(f'{name} takes 2 or 3 arguments')
            count = int(round(scalars[2])) if len(arguments) == 3 else (50 if name == 'logspace' else 100)
            function = np.logspace if name == 'logspace' else np.linspace
            return function(scalars[0], scalars[1], count)
        if name in ('ones', 'zeros'):
            shape = [int(round(s)) for s in scalars] or [1]
            size = shape[0] * shape[0] if len(shape) == 1 else int(np.prod(shape))
            return np.ones(size) if name == 'ones' else np.zeros(size)
        if name in _FUNCTIONS:
            if len(arguments) != 1:
                raise TypeError(f'{name} takes one argument')
            return _FUNCTIONS[name](arguments[0])
        raise NameError(f'unknown function {name}')

    def matrix(self):
        self.take('[')
        self.in_brackets += 1
        rows = [[]]
        while self.peek() is not None and self.peek().text != ']':
            token = self.peek()
            if token.text in (',',):
                self.take()
                continue
            if token.text == ';':
                self.take()
                rows.append([])
                continue
            rows[-1].append(np.atleast_1d(self.expression()))
        self.in_brackets -= 1
        self.take(']')
        parts = [np.concatenate(row) for row in rows if row]
        return np.concatenate(parts) if parts else np.zeros(0)


def evaluate(text):
    """The numbers of an expression in MATLAB notation (a 1-D array).

    As MATLAB's str2num, the text is read as the inside of [ ]: numbers
    separated by spaces are a vector (1500 1300).
    """
    with np.errstate(all='ignore'):
        return np.atleast_1d(np.asarray(_Parser(_tokenize('[' + text + ']')).parse(), dtype=float)).ravel()


def _empty_message(text, label):
    """Why an expression gives no numbers: most often a colon range counting the wrong way."""
    message = f'{label}: "{text}" gives no numbers.'
    inner = text.strip()
    if len(inner) > 1 and inner[0] == '[' and inner[-1] == ']':
        inner = inner[1:-1]
    parts = inner.split(':')
    try:
        numbers = [float(p.strip()) for p in parts]
    except ValueError:
        return message
    if len(numbers) == 2:
        first, last = numbers
        if first > last:
            message = (f'{label}: the range {text} is empty, because a range first:last counts up in steps of 1. '
                       f'To count down from {first:g} to {last:g}, give the step with a minus sign, e.g. '
                       f'{first:g}:-1:{last:g} or {first:g}:-100:{last:g}.')
    elif len(numbers) == 3:
        first, step, last = numbers
        if step == 0:
            message = f'{label}: the range {text} is empty, because its step is zero.'
        elif np.sign(step) != np.sign(last - first):
            direction = 'down' if step < 0 else 'up'
            message = (f'{label}: the range {text} is empty, because its step ({step:g}) counts {direction}, away from the '
                       f'end value {last:g}. Did you mean {first:g}:{-step:g}:{last:g}?')
    return message


def gui_values(text, label='This field', count='any'):
    """Reads the numbers typed into a field: a number, a vector or an expression.

    label: what the field holds, used in the error messages; count: 'any'
    (at least one number), 'one' (exactly one) or 'optional' (any number; an
    empty field or [] gives an empty array).  Raises ValueError with a
    message for the user.
    """
    text = str(text).strip()
    if not text:
        if count == 'optional':
            return np.zeros(0)
        raise ValueError(f'{label} is empty: give a number, a vector or an expression such as 2100:-100:500.')
    try:
        values = evaluate(text)
    except (SyntaxError, NameError, TypeError, ValueError, ZeroDivisionError) as error:
        raise ValueError(f'{label}: cannot read "{text}" as a number or vector ({error}; give an expression such as '
                         '2100:-100:500 or logspace(-8, 0, 5)).') from None
    if values.size == 0:
        if count == 'optional' and re.sub(r'\s', '', text) == '[]':
            return values
        raise ValueError(_empty_message(text, label))
    if not np.all(np.isfinite(values)):
        raise ValueError(f'{label}: "{text}" gives values that are not finite real numbers.')
    if count == 'one' and values.size != 1:
        raise ValueError(f'{label} needs one number, not "{text}" ({values.size} numbers).')
    return values


def values_text(values, digits=6):
    """A vector as text for a field: first:step:last when evenly spaced, else [a b c]."""
    values = np.atleast_1d(np.asarray(values, dtype=float)).ravel()
    if values.size == 1:
        return f'{values[0]:.{digits}g}'
    if values.size >= 3:
        step = values[1] - values[0]
        if step != 0 and np.all(np.abs(np.diff(values) - step) <= 1e-9 * np.max(np.abs(values))):
            return f'{values[0]:g}:{step:g}:{values[-1]:g}'
    return '[' + ' '.join(f'{v:.{digits}g}' for v in values) + ']'


def times_text(t_out):
    """Output times as logspace(...) when they are log-spaced, else as a vector."""
    t_out = np.atleast_1d(np.asarray(t_out, dtype=float)).ravel()
    if t_out.size > 2 and np.all(t_out > 0):
        steps = np.diff(np.log10(t_out))
        if np.all(np.abs(steps - np.log10(t_out[1] / t_out[0])) < 1e-6):
            return f'logspace({np.log10(t_out[0]):.4g}, {np.log10(t_out[-1]):.4g}, {t_out.size})'
    return '[' + ' '.join(f'{v:.6g}' for v in t_out) + ']'
