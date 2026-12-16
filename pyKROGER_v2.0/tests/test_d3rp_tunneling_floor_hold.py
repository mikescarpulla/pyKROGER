"""Held tunneling energy floor (conditions.solver.tunneling_floor_hold,
pykroger.d3rp.schottky_tunneling.floor_to_hold; MATLAB
D3RP/D3RP_schottky_tunneling_floor_hold.m, examples/E37_tunneling_floor_hold.m).

A floor taken afresh at every step moves every energy bin of the tunneling
source a little, so near a contact that carries a large gross current the
potential jumps at the start of every step by an amount that no smaller step
removes; at a tight rtol the steps then stay small (the study's E085 strike
stage at rtol 2e-3).  The held floor is kept while it lies inside the barrier,
the integrand there is at most 1e-6 of its peak and the energy range above it
is at most 1.25 times the range above the fresh floor."""

import numpy as np
import pytest

from pykroger.d3rp.problem_check import new_report
from pykroger.d3rp.problem_check import _check_current_step_control
from pykroger.d3rp.schottky_tunneling import floor_to_hold, tunneling_floor_eV
from pykroger.struct import Struct

from test_d3rp_tunneling_feedback import CONDITIONS, T, _nodes_nm

# held floor = fresh floor + these shifts (eV), and whether it is kept; the
# same table in KROGER examples/E37_tunneling_floor_hold.m
SHIFTS = (0.0, -0.05, -0.4, 0.1, 0.2, 0.3, -0.5, -40.0, 3.0)
KEPT = (True, True, True, True, True, False, False, False, False)


def _ramp():
    """A triangular barrier from 1.2 eV falling at 2 MV/cm: the floor is set
    by the integrand, well above the lowest barrier value in the depth."""
    x_nm = _nodes_nm()
    return x_nm, 1.2 - 2e6 * x_nm * 1e-7, np.full(x_nm.size, -0.3)


def test_held_floor_kept_while_good():
    x_nm, barrier, EFn = _ramp()
    fresh = tunneling_floor_eV(x_nm, barrier, EFn, T, CONDITIONS)
    assert floor_to_hold(x_nm, barrier, T, CONDITIONS, None, fresh) == fresh
    kept = tuple(floor_to_hold(x_nm, barrier, T, CONDITIONS, fresh + shift, fresh) == fresh + shift
                 for shift in SHIFTS)
    assert kept == KEPT


def test_checker():
    conditions = Struct(solver=Struct(tunneling_floor_hold='yes'))
    report = new_report()
    _check_current_step_control(conditions, report)
    assert any('tunneling_floor_hold must be true or false' in error for error in report.errors)
    conditions = Struct(solver=Struct(tunneling_floor_hold=True))
    report = new_report()
    _check_current_step_control(conditions, report)
    assert report.errors == []
    assert any('tunneling_floor_hold is on without schottky_tunneling_feedback' in note for note in report.notes)
    conditions.schottky_tunneling_feedback = True
    report = new_report()
    _check_current_step_control(conditions, report)
    assert report.errors == [] and report.notes == []


# KROGER examples/E37_tunneling_floor_hold.m (c): end J_tunneling (A/cm2) of
# -2 V on the AB wafer for 1 us, fresh floor and held floor
MATLAB_FRESH = -6.330377770169e-08
MATLAB_HELD = -6.330374588942e-08


def test_held_floor_run():
    """The same run with the floor held: the floor changes at a few steps
    instead of every step, and the result is the same within its time error
    (both codes agree to 1e-10)."""
    from pykroger.d3rp.time_dependent import D3RP1D_TD
    from test_d3rp_trap_tunneling import _ab, _biased, _quiet
    runs = {}
    for hold in (False, True):
        conditions, defects, rxns, _ = _ab(False, False)
        conditions.schottky_tunneling_feedback = True
        _biased(conditions, -2.0)
        conditions.solver.tunneling_floor_hold = hold
        runs[hold] = _quiet(D3RP1D_TD, conditions, defects, rxns, accept_warnings=True)
    fresh = float(np.ravel(runs[False].currents.J_tunneling)[-1])
    held = float(np.ravel(runs[True].currents.J_tunneling)[-1])
    assert fresh == pytest.approx(MATLAB_FRESH, rel=1e-9)
    assert held == pytest.approx(MATLAB_HELD, rel=1e-9)
    assert held == pytest.approx(fresh, rel=1e-5)
