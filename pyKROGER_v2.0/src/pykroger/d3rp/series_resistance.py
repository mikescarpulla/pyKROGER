"""Series resistance of the external circuit of D3RP1D_TD, and the device area.

MATLAB: D3RP/D3RP_series_resistance.m, D3RP_series_resistance_problems.m,
D3RP_device_area.m, D3RP_checked_series_resistance.m.

Every D3RP1D_TD run states the series resistance R_s of its external circuit in
ohms, conditions.bias_series_resistance_ohm (0 for none; it may come from
outside the device, e.g. a load or the test circuit).  There is no default: a
missing value is an error.  The device area conditions.device_area_cm2 (cm^2)
converts it to the solver's ohm cm^2 (R_s * area), and the current densities
(A/cm^2) to currents (A).  Without a device area the code takes 1 cm^2 and
says so (DEVICE_AREA_MISSING): on the screen, in result.warnings and in the
post-run checks.  The old input bias_series_resistance_ohm_cm2 is refused,
with the conversion.
"""

import numpy as np

SERIES_RESISTANCE_FIELD = 'bias_series_resistance_ohm'
OLD_SERIES_RESISTANCE_FIELD = 'bias_series_resistance_ohm_cm2'
DEVICE_AREA_FIELD = 'device_area_cm2'
DEVICE_AREA_MISSING = ('conditions.device_area_cm2 (the device area) is not given, so 1 cm2 is used: the series '
                       'resistance in ohms then acts as ohm cm2, and the currents in A equal the current densities '
                       'in A/cm2')


def _value(conditions, field):
    """The scalar value of a field, None when absent or empty, NaN when not one number."""
    value = conditions.get(field, None)
    if value is None:
        return None
    values = np.ravel(np.asarray(value, dtype=float))
    if values.size == 0:
        return None
    if values.size != 1:
        return np.nan
    return float(values[0])


def series_resistance_problems(conditions):
    """The error messages about the series resistance and the device area of a
    D3RP1D_TD run (an empty list when both are fine)."""
    errors = []
    if OLD_SERIES_RESISTANCE_FIELD in conditions:
        errors.append(f'conditions.{OLD_SERIES_RESISTANCE_FIELD} is no longer an input: give the series resistance '
                      f'in ohms as {SERIES_RESISTANCE_FIELD} (ohm = ohm cm2 / device area in cm2) and the device '
                      f'area as {DEVICE_AREA_FIELD}')
    resistance = _value(conditions, SERIES_RESISTANCE_FIELD)
    if resistance is None:
        errors.append(f'the series resistance conditions.{SERIES_RESISTANCE_FIELD} (ohm, of the external circuit) '
                      'is missing: every D3RP1D_TD run states it (0 for none)')
    elif not (np.isfinite(resistance) and resistance >= 0):
        errors.append(f'conditions.{SERIES_RESISTANCE_FIELD} (the series resistance) must be one finite number, '
                      'zero or positive')
    area = _value(conditions, DEVICE_AREA_FIELD)
    if area is not None and not (np.isfinite(area) and area > 0):
        errors.append(f'conditions.{DEVICE_AREA_FIELD} (the device area) must be one positive number')
    return errors


def device_area(conditions):
    """(device area in cm^2, True if the conditions give it); 1 cm^2 when absent."""
    area = _value(conditions, DEVICE_AREA_FIELD)
    if area is None:
        return 1.0, False
    return area, True


def series_resistance_ohm_cm2(conditions):
    """R_s * area (ohm cm^2), the series resistance the solver uses; raises
    ValueError when the inputs are missing or wrong (series_resistance_problems)."""
    errors = series_resistance_problems(conditions)
    if errors:
        raise ValueError('D3RP1D_TD: ' + '; '.join(errors))
    return _value(conditions, SERIES_RESISTANCE_FIELD) * device_area(conditions)[0]


def checked_series_resistance_ohm_cm2(conditions):
    """R_s * area (ohm cm^2) for re-checking a finished run, never raising: from
    bias_series_resistance_ohm and the device area, else from the old
    bias_series_resistance_ohm_cm2 of an older result, else 0."""
    resistance = _value(conditions, SERIES_RESISTANCE_FIELD)
    if resistance is not None and np.isfinite(resistance):
        return resistance * device_area(conditions)[0]
    old = _value(conditions, OLD_SERIES_RESISTANCE_FIELD)
    if old is not None and np.isfinite(old):
        return old
    return 0.0
