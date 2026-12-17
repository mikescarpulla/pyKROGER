"""E25: device-level checks of pyKROGER.D3RP1D-TD (pykroger.D3RP1D_TD) against
closed forms, on the made-up AB semiconductor of E22 without its donors
(p-type, 1e16 cm^-3 acceptors):
  (a) ohmic contacts at both faces: a resistor, J = sigma*V/L; with a series
      resistance equal to the wafer resistance the current halves
  (b) its small-signal impedance at 10 GHz: Z = 1/(G + i*omega*C) with the
      geometric capacitance C = eps/L (dielectric relaxation)
  (c) the midgap-pinned left contact (Schottky contact for holes): the
      Mott-Schottky slope of the 100 kHz C-V gives the acceptor density
  (d) light: the Beer-Lambert generation integrates exactly to
      Phi*(1 - R)*(1 - exp(-alpha*L)) from either face, and at short circuit
      every photoelectron generated outside the Dirichlet half cell of the
      contact node is collected (alpha = 1e6 cm^-1)
  (e) the thermionic-emission velocity sqrt(kBT/(2*pi*m*))
"""

import contextlib
import copy
import io

import numpy as np

import _setup  # noqa: F401
from pykroger import D3RP1D, D3RP1D_TD
from pykroger.d3rp import capacitance_voltage, hypothetical_ab, small_signal_impedance, thermionic_emission_velocity
from pykroger.d3rp.geometry import mesh_from_nodes
from pykroger.d3rp.light import LightSource
from pykroger.loops import report_check
from pykroger.struct import Struct


def quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


parameters = hypothetical_ab.default_parameters()
parameters.donor_total_cm3 = 1e5
parameters.donor_mobility_cm2_Vs = 0.0
parameters.right_donor_concentration_cm3 = 1e5
conditions, defects, rxns = quiet(hypothetical_ab.setup, parameters)
# the external circuit of the D3RP1D_TD runs: no series resistance, a 1 cm2 device
conditions.bias_series_resistance_ohm = 0.0
conditions.device_area_cm2 = 1.0
q = conditions.q
eps = conditions.eps_r * conditions.eps0

print('(a) resistor (ohmic at both faces)')
resistor = copy.deepcopy(conditions)
resistor.EFs_ref = 'bulk'
resistor.bias_times_s = [0, 1e-9, 1e-6]
resistor.bias_voltages_V = [0, 0.1, 0.1]
resistor.t_out = [1e-9, 1e-7, 1e-6]
result = quiet(D3RP1D_TD, resistor, defects, rxns)
P = result.prof[-1]
thickness = (P.x_um[-1] - P.x_um[0]) * 1e-4
middle = P.x_um.size // 2
conductance = q * (conditions.carrier_mu300[1] * P.C[middle, 1] + conditions.carrier_mu300[0] * P.C[middle, 0]) / thickness
report_check('J / (sigma*V/L) - 1', abs(result.currents.J_total[-1] / (0.1 * conductance) - 1), 1e-8)
report_check('continuity error of the total current', np.max(result.currents.continuity_error), 1e-10)
resistor.bias_series_resistance_ohm = 1 / conductance
result = quiet(D3RP1D_TD, resistor, defects, rxns)
report_check('with R_s = R: J / (sigma*V/(2L)) - 1', abs(result.currents.J_total[-1] / (0.05 * conductance) - 1), 1e-8)
report_check('with R_s = R: |V_device - V/2| (V)', abs(result.currents.V_device[-1] - 0.05), 1e-9)

print('\n(b) impedance of the resistor at 10 GHz')
frequency = 1e10
sine = copy.deepcopy(conditions)
sine.EFs_ref = 'bulk'
sine.bias_function = 'sine'
sine.bias_sine_offset_V = 0.0
sine.bias_sine_amplitude_V = 1e-3
sine.bias_sine_frequency_Hz = frequency
sine.t_out = [4 / frequency]
result = quiet(D3RP1D_TD, sine, defects, rxns)
Z = small_signal_impedance(result, frequency)
expected = 1 / (conductance + 1j * 2 * np.pi * frequency * eps / thickness)
report_check('|Z / (1/(G + i*omega*eps/L)) - 1|', abs(Z / expected - 1), 1e-2)
print(f'  Z = {Z.real:.4e} {Z.imag:+.4e}i ohm cm2')

print('\n(c) Schottky contact: Mott-Schottky doping from the 100 kHz C-V')
schottky = copy.deepcopy(conditions)
schottky.t_out = np.logspace(-12, 0, 13)
equilibrium = quiet(D3RP1D, schottky, defects, rxns)
cv = capacitance_voltage(schottky, defects, rxns, equilibrium, [0.0, 0.2, 0.4, 0.6], 1e5, hold_s=1e-4)
slope = np.polyfit(cv.V, 1 / cv.C ** 2, 1)[0]
doping = 2 / (q * eps * slope)
report_check('Mott-Schottky doping / acceptor density - 1', abs(doping / parameters.acceptor_total_cm3 - 1), 0.02)
print(f'  doping {doping:.4e} cm^-3')

print('\n(d) light')
mesh = mesh_from_nodes(Struct(), equilibrium.prof[-1].x_um * 1e-4)
for side in ('left', 'right'):
    light = Struct(light_photon_flux_cm2_s=1e17, light_absorption_cm=1e4, light_side=side, light_reflectance=0.1)
    generation = LightSource(light).cell_generation(mesh, 0.0)
    total = 0.9e17 * (1 - np.exp(-1e4 * (mesh.x[-1] - mesh.x[0])))
    report_check(f'generation integral / Phi*(1 - R)*(1 - exp(-alpha*L)) - 1, light from the {side}',
                 abs(generation.sum() / total - 1), 1e-12)
lit = copy.deepcopy(schottky)
lit.light_photon_flux_cm2_s = 1e17
lit.light_absorption_cm = 1e6
lit.light_times_s = [0, 1e-9, 1e-6]
lit.light_factors = [0, 1, 1]
lit.bias_times_s = [0.0]
lit.bias_voltages_V = [0.0]
lit.t_out = [1e-9, 1e-6]
result = quiet(D3RP1D_TD, lit, defects, rxns, start=equilibrium)
half_cell = 0.5 * (mesh.x[1] - mesh.x[0])
names = list(result.names)
electrons = result.currents.J_species_left[-1, names.index('e^{-}')] / (q * 1e17)
report_check('collected photoelectrons / exp(-alpha*h0/2) - 1', abs(electrons / np.exp(-1e6 * half_cell) - 1), 1e-6)
print(f'  short-circuit current {result.currents.J_total[-1]:.4e} A/cm2 = {result.currents.J_total[-1] / (q * 1e17):.3f} q*Phi '
      f'(holes lost to the contact: {result.currents.J_species_left[-1, names.index("h^{+}")] / (q * 1e17):.3f} q*Phi)')

print('\n(e) thermionic-emission velocity')
expected = 100 * np.sqrt(conditions.kB * 300 * q / (2 * np.pi * 0.3 * 9.1093837015e-31))
report_check('v_th(electrons) / sqrt(kBT/(2 pi m*)) - 1', abs(thermionic_emission_velocity(conditions, 0) / expected - 1), 1e-12)
print(f'  electrons {thermionic_emission_velocity(conditions, 0):.3e} cm/s, holes {thermionic_emission_velocity(conditions, 1):.3e} cm/s')
