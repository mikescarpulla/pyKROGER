"""Mobile ions in KROGER.D3RP1D and pyKROGER.D3RP1D-TD: site exclusion
(d3rp.site_exclusion), the hypothetical AB problem (d3rp.hypothetical_ab),
bias, light, C-V, and the examples E22-E25."""

import contextlib
import io
import os
import runpy
import sys
import warnings

import numpy as np

from pykroger.d3rp import hypothetical_ab
from pykroger.d3rp.assemble import assemble
from pykroger.d3rp.geometry import mesh_from_nodes, surface_bc
from pykroger.d3rp.site_exclusion import site_exclusion_excess, site_exclusion_setup, site_exclusion_surface
from pykroger.kinetics import kinetic_network
from pykroger.struct import Struct

warnings.simplefilter('ignore')
EXAMPLES = os.path.join(os.path.dirname(__file__), '..', 'examples')


def _quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def _run_example(name):
    if EXAMPLES not in sys.path:
        sys.path.insert(0, EXAMPLES)
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        runpy.run_path(os.path.join(EXAMPLES, name), run_name='__main__')
    text = output.getvalue()
    assert '[PASS]' in text and '[FAIL]' not in text, text
    return text


def _ab_model():
    conditions, defects, rxns = _quiet(hypothetical_ab.setup)
    model = kinetic_network(defects, conditions, conditions.T_anneal, rxns)
    model.site_exclusion = site_exclusion_setup(model, conditions, defects)
    return conditions, defects, rxns, model


def _finite_difference_jacobian(y, model, conditions, mesh, bcL, bcR, ts):
    jacobian = np.zeros((y.size, y.size))
    for k in range(y.size):
        step = 1e-6 * max(1, abs(y[k]))
        y_plus = y.copy()
        y_minus = y.copy()
        y_plus[k] += step
        y_minus[k] -= step
        jacobian[:, k] = (assemble(y_plus, model, conditions, mesh, bcL, bcR, ts, False)[0] -
                          assemble(y_minus, model, conditions, mesh, bcL, bcR, ts, False)[0]) / (2 * step)
    return jacobian


def test_site_exclusion_jacobian_matches_finite_differences():
    conditions, defects, rxns, model = _ab_model()
    mesh = mesh_from_nodes(Struct(), np.linspace(0, 1e-5, 7))
    mesh.symmetric = False
    bcL = surface_bc(model, conditions, defects, 'left', 0.24)
    bcR = surface_bc(model, conditions, defects, 'right', 0.24)
    rng = np.random.default_rng(1)
    Ns = model.Ns
    J = mesh.J
    c = np.exp(rng.uniform(np.log(1e10), np.log(1e18), (Ns, J)))
    names = list(model.names)
    c[names.index('M_{i}^{+1}')] = [1e16, 3e22, 4.5e22, 4.9e22, 2e22, 1e18, 9e15]
    c[names.index('M_{i}^{0}')] = [1e10, 1e21, 2e21, 0.5e21, 1e21, 1e15, 1e10]
    Y = np.vstack([rng.normal(0, 3, J), np.log(c + conditions.solver.c_shift)])
    y = np.append(Y.ravel(order='F'), 0.3)
    ts = Struct(a0=1.5, dt=1e-9, H=-1e15 * np.ones((Ns, J)), HD=0.0, noscale=True)
    jacobian = assemble(y, model, conditions, mesh, bcL, bcR, ts, True)[1].toarray()
    reference = _finite_difference_jacobian(y, model, conditions, mesh, bcL, bcR, ts)
    scale = np.maximum(np.abs(reference).max(axis=1, keepdims=True), 1e-300)
    assert np.max(np.abs(jacobian - reference) / scale) < 1e-4


def test_site_exclusion_saturates_and_is_consistent():
    conditions, defects, rxns, model = _ab_model()
    site_exclusion = model.site_exclusion
    names = list(model.names)
    members = [names.index('M_{i}^{+1}'), names.index('M_{i}^{0}')]
    sites = conditions.num_sites[hypothetical_ab.SITE_INTERSTITIAL]
    # surface values: lattice gas c_i = x_i*N/(N + sum x)
    active = np.zeros(model.Ns, dtype=bool)
    active[members] = True
    for total_dilute in (1e10, 1e22, 1e30):
        lnc = np.full(model.Ns, -np.inf)
        lnc[members] = np.log(total_dilute * np.array([0.75, 0.25]))
        c = site_exclusion_surface(site_exclusion, lnc, active)
        expected = total_dilute * np.array([0.75, 0.25]) * sites / (sites + total_dilute)
        assert np.allclose(c[members], expected, rtol=1e-10)
        assert c[members].sum() < sites
        # c_i*exp(gamma_i) recovers the dilute value
        gamma = site_exclusion_excess(site_exclusion, c)[0][:, 0]
        assert np.allclose(np.log(c[members]) + gamma[members], lnc[members], atol=1e-8)


def test_E22_mobile_donor_midgap_contact():
    text = _run_example('E22_D3RP_mobile_donor_midgap_contact.py')
    assert 'open-circuit voltage' in text


# ---------------------------------------------------------------- D3RP1D_TD
def _resistor_problem():
    """The AB wafer without donors, ohmic at both faces: a resistor of holes."""
    parameters = hypothetical_ab.default_parameters()
    parameters.donor_total_cm3 = 1e5
    parameters.donor_mobility_cm2_Vs = 0.0
    parameters.right_donor_concentration_cm3 = 1e5
    conditions, defects, rxns = _quiet(hypothetical_ab.setup, parameters)
    conditions.EFs_ref = 'bulk'
    conditions.bias_series_resistance_ohm = 0.0
    conditions.device_area_cm2 = 1.0
    return conditions, defects, rxns


def _resistor_conductance(result, conditions):
    P = result.prof[-1]
    thickness = (P.x_um[-1] - P.x_um[0]) * 1e-4
    middle = P.x_um.size // 2
    mobility = conditions.carrier_mu300
    return conditions.q * (mobility[1] * P.C[middle, 1] + mobility[0] * P.C[middle, 0]) / thickness, thickness


def test_bias_protocol_tables():
    from pykroger.d3rp.protocols import bias_table_cyclic_sweep, bias_table_steps
    from pykroger.d3rp.time_dependent import BiasProtocol
    times, voltages = bias_table_cyclic_sweep(0.0, [1.0, -0.5], 10.0, cycles=2)
    assert np.allclose(np.diff(times), np.abs(np.diff(voltages)) / 10.0)
    assert voltages[0] == 0 and voltages[-1] == 0 and voltages.size == 7
    conditions = Struct(bias_series_resistance_ohm=0.0, device_area_cm2=1.0)
    conditions.bias_times_s, conditions.bias_voltages_V = bias_table_steps([1.0, 2.0], [0.5, -0.2], V_initial=0.1)
    protocol = BiasProtocol(conditions)
    assert protocol.voltage(0.5) == 0.1
    assert protocol.voltage(1.0) == 0.1          # left-continuous at the step
    assert protocol.voltage_after(1.0) == 0.5
    assert protocol.voltage(1.5) == 0.5
    assert protocol.voltage(5.0) == -0.2
    assert np.allclose(protocol.jump_times, [1.0, 2.0])
    from pykroger.d3rp.protocols import bias_table_staircase
    conditions = Struct(bias_series_resistance_ohm=0.0, device_area_cm2=1.0)
    conditions.bias_times_s, conditions.bias_voltages_V, measure = bias_table_staircase(0.0, 1.0, 4, 1e-3)
    protocol = BiasProtocol(conditions)
    assert np.allclose(measure, [1e-3, 2e-3, 3e-3, 4e-3, 5e-3])
    assert np.allclose([protocol.voltage(t) for t in measure], [0.0, 0.25, 0.5, 0.75, 1.0])
    assert protocol.voltage_after(2e-3) == 0.5


def test_bias_resistor_and_series_resistance():
    from pykroger import D3RP1D_TD
    conditions, defects, rxns = _resistor_problem()
    conditions.bias_times_s = [0, 1e-9, 1e-6]
    conditions.bias_voltages_V = [0, 0.1, 0.1]
    conditions.t_out = [1e-9, 1e-7, 1e-6]
    result = _quiet(D3RP1D_TD, conditions, defects, rxns)
    conductance, _ = _resistor_conductance(result, conditions)
    assert abs(result.currents.J_total[-1] / (0.1 * conductance) - 1) < 1e-8
    assert np.max(result.currents.continuity_error) < 1e-10
    # a series resistance equal to the wafer resistance halves the current
    conditions.bias_series_resistance_ohm = 1 / conductance
    result = _quiet(D3RP1D_TD, conditions, defects, rxns)
    assert abs(result.currents.J_total[-1] / (0.05 * conductance) - 1) < 1e-8
    assert abs(result.currents.V_device[-1] - 0.05) < 1e-9


def test_bias_impedance_of_the_resistor():
    from pykroger import D3RP1D_TD
    from pykroger.d3rp import small_signal_impedance
    conditions, defects, rxns = _resistor_problem()
    frequency = 1e10
    conditions.bias_function = 'sine'
    conditions.bias_sine_offset_V = 0.0
    conditions.bias_sine_amplitude_V = 1e-3
    conditions.bias_sine_frequency_Hz = frequency
    conditions.t_out = [4 / frequency]
    result = _quiet(D3RP1D_TD, conditions, defects, rxns)
    conductance, thickness = _resistor_conductance(result, conditions)
    capacitance = conditions.eps_r * conditions.eps0 / thickness
    expected = 1 / (conductance + 1j * 2 * np.pi * frequency * capacitance)
    assert abs(small_signal_impedance(result, frequency) / expected - 1) < 1e-2


def test_bias_open_circuit_equals_floating_D3RP1D():
    from pykroger import D3RP1D, D3RP1D_TD
    conditions, defects, rxns = _quiet(hypothetical_ab.setup)
    conditions.t_out = np.logspace(-12, -6, 7)
    floating = _quiet(D3RP1D, conditions, defects, rxns)
    conditions.bias_times_s = [0.0]
    conditions.bias_voltages_V = [0.0]
    conditions.bias_series_resistance_ohm = 1e40
    conditions.device_area_cm2 = 1.0
    biased = _quiet(D3RP1D_TD, conditions, defects, rxns)
    assert np.max(np.abs(biased.vR - floating.vR)) < 2e-3 * np.max(np.abs(floating.vR))
    # zero current, up to the round-off of the large displacement and ionic currents
    currents = biased.currents
    assert np.max(np.abs(currents.J_total)) < 1e-5 * np.max(np.abs(currents.J_displacement_left))


def test_E23_D3RP1D_TD_mobile_donor():
    text = _run_example('E23_D3RP1D_TD_mobile_donor.py')
    assert 'without site exclusion' in text


def test_E24_D3RP1D_TD_light_soaking():
    text = _run_example('E24_D3RP1D_TD_light_soaking.py')
    assert 'circulating donor flux' in text


def test_E25_D3RP1D_TD_device_checks():
    text = _run_example('E25_D3RP1D_TD_device_checks.py')
    assert 'thermionic' in text


def _schottky_problem():
    """The AB wafer without donors: p-type 1e16 with the midgap-pinned left contact."""
    parameters = hypothetical_ab.default_parameters()
    parameters.donor_total_cm3 = 1e5
    parameters.donor_mobility_cm2_Vs = 0.0
    parameters.right_donor_concentration_cm3 = 1e5
    conditions, defects, rxns = _quiet(hypothetical_ab.setup, parameters)
    return conditions, defects, rxns


def _schottky_equilibrium():
    from pykroger import D3RP1D
    conditions, defects, rxns = _schottky_problem()
    conditions.t_out = np.logspace(-12, 0, 13)
    return conditions, defects, rxns, _quiet(D3RP1D, conditions, defects, rxns)


def test_light_generation_and_collection():
    import copy
    from pykroger import D3RP1D_TD
    from pykroger.d3rp.light import LightSource
    conditions, defects, rxns, equilibrium = _schottky_equilibrium()
    mesh = mesh_from_nodes(Struct(), equilibrium.prof[-1].x_um * 1e-4)
    thickness = mesh.x[-1] - mesh.x[0]
    for side in ('left', 'right'):
        light = Struct(light_photon_flux_cm2_s=1e17, light_absorption_cm=1e4, light_side=side, light_reflectance=0.1)
        generation = LightSource(light).cell_generation(mesh, 0.0)
        assert abs(generation.sum() / (0.9e17 * (1 - np.exp(-1e4 * thickness))) - 1) < 1e-12
        assert (generation[0] > generation[-1]) == (side == 'left')
    # short circuit, light absorbed within 10 nm of the left contact: every
    # photoelectron generated outside the Dirichlet half cell of the contact
    # node is collected there
    lit = copy.deepcopy(conditions)
    lit.light_photon_flux_cm2_s = 1e17
    lit.light_absorption_cm = 1e6
    lit.light_times_s = [0, 1e-9, 1e-6]
    lit.light_factors = [0, 1, 1]
    lit.bias_times_s = [0.0]
    lit.bias_voltages_V = [0.0]
    lit.bias_series_resistance_ohm = 0.0
    lit.device_area_cm2 = 1.0
    lit.t_out = [1e-9, 1e-6]
    result = _quiet(D3RP1D_TD, lit, defects, rxns, start=equilibrium)
    half_cell = 0.5 * (mesh.x[1] - mesh.x[0])
    electrons = result.currents.J_species_left[-1, list(result.names).index('e^{-}')] / (lit.q * 1e17)
    assert abs(electrons - np.exp(-1e6 * half_cell)) < 1e-6
    assert np.max(result.currents.continuity_error) < 1e-8


def test_capacitance_voltage_mott_schottky():
    from pykroger.d3rp import capacitance_voltage
    conditions, defects, rxns, equilibrium = _schottky_equilibrium()
    conditions.bias_series_resistance_ohm = 0.0
    conditions.device_area_cm2 = 1.0
    cv = capacitance_voltage(conditions, defects, rxns, equilibrium, [0.0, 0.2, 0.4, 0.6], 1e5, hold_s=1e-4)
    slope = np.polyfit(cv.V, 1 / cv.C ** 2, 1)[0]
    doping = 2 / (conditions.q * conditions.eps_r * conditions.eps0 * slope)
    assert abs(doping / 1e16 - 1) < 0.02


def test_thermionic_velocity_and_frozen_species():
    from pykroger import D3RP1D_TD
    from pykroger.d3rp import thermionic_emission_velocity
    conditions, defects, rxns = _quiet(hypothetical_ab.setup)
    expected = np.sqrt(conditions.kB * 300 * conditions.q / (2 * np.pi * 0.3 * 9.1093837015e-31)) * 100
    assert abs(thermionic_emission_velocity(conditions, 0) / expected - 1) < 1e-12
    # frozen donors do not move under a reverse bias
    conditions.frozen_species_names = ['M_{i}^{+1}', 'M_{i}^{0}']
    conditions.bias_times_s = [0, 1e-9, 1e-5]
    conditions.bias_voltages_V = [0, 1.0, 1.0]
    conditions.bias_series_resistance_ohm = 0.0
    conditions.device_area_cm2 = 1.0
    conditions.t_out = [1e-9, 1e-5]
    result = _quiet(D3RP1D_TD, conditions, defects, rxns)
    family = list(result.fam_names).index('M_{i}')
    assert np.max(np.abs(result.prof[-1].Cfam[:, family] / result.prof[0].Cfam[:, family] - 1)) < 1e-6
    assert np.max(np.abs(result.prof[-1].J_species[:, list(result.names).index('M_{i}^{+1}')])) == 0
