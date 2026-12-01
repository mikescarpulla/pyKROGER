"""MATLAB-style structure: a dict whose keys can also be used as attributes.

KROGER keeps its inputs in a few flat structures (``conditions``,
``defects``, ``rxns``) and returns results in structures.  :class:`Struct`
reproduces that style in Python::

    conditions = Struct()
    conditions.T_equilibrium = np.arange(2100, 499, -200)
    'T_equilibrium' in conditions        # MATLAB isfield(conditions, 'T_equilibrium')

Assignment in MATLAB copies a structure (``c = conditions`` gives an
independent copy); in Python it does not.  Use ``c = conditions.copy()``,
which is a deep copy, whenever a modified version of a structure is needed.
"""

import copy as _copy


_DICT_NAMES = frozenset(dir(dict))


class Struct(dict):
    """A dict with attribute access (``s.name`` is ``s['name']``).

    A field whose name is also a dict method (values, items, keys, get, ...)
    is returned by attribute access when it exists, as in MATLAB
    (``loop_variable.values``); the method stays available otherwise.
    """

    def __getattribute__(self, name):
        if name in _DICT_NAMES and dict.__contains__(self, name):
            return dict.__getitem__(self, name)
        return super().__getattribute__(name)

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None

    def __setattr__(self, name, value):
        self[name] = value

    def __delattr__(self, name):
        try:
            del self[name]
        except KeyError:
            raise AttributeError(name) from None

    def copy(self):
        """Deep copy, like assigning a struct in MATLAB."""
        return _copy.deepcopy(self)

    def __deepcopy__(self, memo):
        result = Struct()
        memo[id(self)] = result
        for key, value in dict.items(self):
            result[key] = _copy.deepcopy(value, memo)
        return result

    def __dir__(self):
        return list(dict.keys(self)) + list(super().__dir__())

    def __repr__(self):
        keys = ', '.join(dict.keys(self))
        return f'Struct({keys})'


def get_field(structure, name, default=None):
    """Value of a field, or ``default`` if the structure does not have it."""
    if name in structure:
        return structure[name]
    return default
