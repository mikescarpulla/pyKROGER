"""Functions named in conditions (ambient chemical potentials, g_unit, ...).

MATLAB conditions name such functions by a string that feval resolves
(e.g. conditions.ambient_mu_function = 'D3RP_Ga2O3_ambient_mu').  In
pyKROGER the field may hold the function itself or one of the names
registered here (the MATLAB names work), so conditions saved to JSON keep a
usable reference.
"""

_registry = {}


def register(name, function):
    """Register a function under a name usable in conditions."""
    _registry[name] = function
    return function


def resolve(function):
    """The callable for a function or a registered name."""
    if callable(function):
        return function
    if isinstance(function, str):
        if function not in _registry:
            import pykroger.d3rp  # noqa: F401  (registers the material functions)
            import pykroger.materials  # noqa: F401
        if function in _registry:
            return _registry[function]
        raise KeyError(f'function {function} is not registered (pykroger.functions.register)')
    raise TypeError(f'not a function or function name: {function!r}')
