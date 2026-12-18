"""Steady state (conditions.steady_state, the 1D.SS solver) with electronic
interface states (conditions.interface_defects): the occupancies of the
states are unknowns of the steady residual, the total of each bin of states
held, and Newton solves it directly (pykroger.d3rp.steady_state).  Before
December 2026 such runs went to a time integration to 1e12 s with no Newton
check, which could take hours.  Each steady state is checked against a
time-dependent run held at the same bias to 1e4 s.  MATLAB:
examples/E43_steady_interface_states.m."""

import contextlib
import io
import time

import numpy as np
import pytest

from pykroger import D3RP1D_TD
from pykroger.d3rp import hypothetical_ab
from pykroger.d3rp.steady_state import interface_laws

NA = 1e17
ND = 1e16
DONOR = dict(name='s', location='left', kind='donor', sheet_density_cm2=1e10, center_below_Ec_eV=0.5,
             capture_carriers=['e^{-}'], capture_cross_section_cm2=[1e-15])
AMPHOTERIC = dict(name='s', location='left', kind='amphoteric', density_per_eV_cm2=1e12, U_eV=0.2,
                  neutral_level_below_Ec_eV=1.2, width_eV=1.0, bins=6, capture_carriers=['e^{-}', 'h^{+}'],
                  capture_cross_section_cm2=[1e-15, 1e-15], metal_exchange_rate_s=1e3)
ACCEPTOR = dict(name='s', location=1, kind='acceptor', sheet_density_cm2=1e11, center_below_Ec_eV=0.6,
                capture_carriers=['e^{-}', 'h^{+}'], capture_cross_section_cm2=[1e-15, 1e-15])
# MATLAB (Octave 8.4) E43_steady_interface_states.m gives the same values
# to round-off: psi at the front face (V), the state densities at the end
# (cm^-2) and, for the boundary states, the current (A/cm2)
PINS = {
    'donor': (DONOR, -1.0, -1.7439750675215606, [9.999999999999994e+09, 0.0], None),
    'amphoteric': (AMPHOTERIC, -1.0, -1.7439750675215606,
                   [1.666666666666667e+11, 2.902229311985138e-06, 0, 1.666666666666649e+11, 1.830414609116815e-03, 0,
                    1.666666666655121e+11, 1.154586874021675e+00, 0, 1.666666659383775e+11, 7.282888543894005e+02,
                    1.523858372820541e-09, 1.666662072788018e+11, 4.593878643218176e+05, 5.529151570726754e-04,
                    1.663773964844205e+11, 2.892699626305326e+08, 2.196139358022779e+02], None),
    'acceptor': (ACCEPTOR, 1.6, -1.7439750675215606, [9.926650064900029e+10, 7.334993498271716e+08],
                 1.650227300347325),
}


def _run(entry, voltage, steady):
    parameters = hypothetical_ab.default_parameters()
    parameters.acceptor_total_cm3 = 1e5
    parameters.donor_total_cm3 = 1e5
    parameters.donor_mobility_cm2_Vs = 0.0
    parameters.right_donor_concentration_cm3 = 1e5
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        conditions, defects, rxns = hypothetical_ab.setup(parameters)
    del conditions['thickness_um']
    conditions.EFs_ref = ['bulk', 'bulk']
    conditions.carrier_vsat_cm_s = [np.nan, np.nan]
    conditions.carrier_vsat_beta = [np.nan, np.nan]
    conditions.bias_series_resistance_ohm = 0.0
    conditions.device_area_cm2 = 1.0
    conditions.mesh_hmax_um = 0.02
    conditions.layers = [dict(name='p', thickness_um=1.0, acceptor_density_cm3=NA),
                         dict(name='n', thickness_um=2.0, donor_density_cm3=ND)]
    conditions.steady_state = steady
    if steady:
        conditions.bias_times_s = [0.0]
        conditions.bias_voltages_V = [voltage]
        conditions.t_out = [1e-9, 1e-6]
    else:
        conditions.bias_times_s = [0.0, 1e-6]
        conditions.bias_voltages_V = [0.0, voltage]
        conditions.t_out = [1e-6, 1e4]
    conditions.interface_defects = [dict(entry)]
    start = time.time()
    with contextlib.redirect_stdout(out):
        result = D3RP1D_TD(conditions, defects, rxns, accept_warnings=True)
    return result, time.time() - start, out.getvalue()


@pytest.mark.parametrize('name', list(PINS))
def test_steady_state_with_interface_states(name):
    entry, voltage, psi0, states_pin, current_pin = PINS[name]
    result, seconds, log = _run(entry, voltage, True)
    assert seconds < 60
    assert 'Steady state (Newton)' in log
    assert result.steady_state.converged
    held = _run(entry, voltage, False)[0]
    assert np.max(np.abs(np.asarray(result.prof[-1].psi) - np.asarray(held.prof[-1].psi))) < 1e-9
    states = np.asarray(result.interface_states.density_cm2)[:, -1]
    total = np.sum(states)
    assert np.max(np.abs(states - np.asarray(held.interface_states.density_cm2)[:, -1])) / total < 1e-7
    assert abs(result.prof[-1].psi[0] - psi0) < 1e-9
    assert np.max(np.abs(states - states_pin)) / total < 1e-7
    assert not [row.name for row in result.checks if row.status == 'fail']
    if current_pin is not None:
        J = np.ravel(result.currents.J_total)[-1]
        assert abs(J - np.ravel(held.currents.J_total)[-1]) / abs(J) < 1e-7
        assert abs(J - current_pin) / current_pin < 1e-7


def test_interface_laws():
    """One law per bin of states (its charge states), none when interface
    reactions or an immobile capture carrier rule the steady residual out."""
    from pykroger.struct import Struct
    model = Struct(D_depth=np.array([1.0, 1.0, 0.0]))
    interface = Struct(n_unknowns=5, u_entry=np.array([0, 0, 0, 0, 1]), u_bin=np.array([0, 0, 1, 1, 0]),
                       m_species=np.array([0, 1]), faces=None)
    laws = interface_laws(interface, model)
    assert [list(members) for members in laws] == [[0, 1], [2, 3], [4]]
    interface.m_species = np.array([0, 2])
    assert interface_laws(interface, model) is None
    interface.m_species = np.array([0])
    interface.faces = Struct(first_unknown=4, r_entry=np.array([0]))
    assert interface_laws(interface, model) is None
    interface.faces = Struct(first_unknown=4, r_entry=np.zeros(0, dtype=int))
    assert [list(members) for members in interface_laws(interface, model)] == [[0, 1], [2, 3], [4]]
