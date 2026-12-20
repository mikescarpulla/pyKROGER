"""Trap-assisted tunneling at the left Schottky contact and the Hurkx field
enhancement (pykroger.d3rp.trap_tunneling; MATLAB D3RP_trap_tunneling_*.m,
D3RP_field_enhancement_*.m): off by default, no exchange in equilibrium with
the metal, the Jacobian, Gamma, the checker and short runs of the AB wafer."""

import contextlib
import io

import numpy as np
import pytest
from scipy.integrate import quad

from pykroger.d3rp import hypothetical_ab
from pykroger.d3rp.assemble import assemble
from pykroger.d3rp.geometry import mesh_from_nodes, surface_bc
from pykroger.d3rp.problem_check import check_conditions
from pykroger.d3rp.site_exclusion import site_exclusion_setup
from pykroger.d3rp.time_dependent import D3RP1D_TD
from pykroger.d3rp.trap_tunneling import (field_enhancement_factors, field_enhancement_setup, hurkx_gamma,
                                          trap_tunneling_setup, trap_tunneling_terms)
from pykroger.kinetics import kinetic_network
from pykroger.struct import Struct

E_REF = 0.24
# MATLAB (Octave 8.4) KROGER.D3RP1D_TD of the reverse-bias run below: the end
# values of J_total, J_trap_tunneling and J_trap_tunneling_left (A/cm2); with
# one barrier on the left the two trap currents are the same (the exchange of
# the traps at the contact node crosses no face and is left out)
MATLAB_REVERSE_RUN = (-2.712628801339e+01, -1.094379936425e-07, -1.094379936425e-07)


def _quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def _ab(trap=True, enhance=True):
    """The AB wafer with a 1 eV Schottky barrier from Ec, the WKB constants,
    and the metal exchange of the X_B and M_i electron captures."""
    conditions, defects, rxns = _quiet(hypothetical_ab.setup)
    conditions.EFs_ref = ['Ec', 'bulk']
    conditions.EFs_left_eV = 1.0
    conditions.schottky_tunneling_mass = 0.3
    conditions.schottky_ifl_eps_r = 10.0
    conditions.schottky_richardson_A_cm2K2 = 41.0
    conditions.mesh_h0_nm = 0.2
    # the KROGER numbers these tests compare with were made at rtol 0.02, the
    # default before December 2026
    conditions.solver.rtol = 0.02
    names = list(rxns.rxn_names)
    if trap:
        conditions.schottky_trap_tunneling_reactions = [names[0], names[2]]
    if enhance:
        conditions.trap_field_enhancement_reactions = [names[0], names[2]]
    model = kinetic_network(defects, conditions, conditions.T_anneal, rxns)
    model.site_exclusion = site_exclusion_setup(model, conditions, defects)
    return conditions, defects, rxns, model


def _biased(conditions, voltage):
    conditions.bias_times_s = [0, 1e-9, 1e-6]
    conditions.bias_voltages_V = [0, voltage, voltage]
    conditions.t_out = [1e-9, 1e-7, 1e-6]
    conditions.bias_series_resistance_ohm = 0.0
    conditions.device_area_cm2 = 1.0
    return conditions


def _run(voltage, trap=True, enhance=True):
    conditions, defects, rxns, model = _ab(trap, enhance)
    return _quiet(D3RP1D_TD, _biased(conditions, voltage), defects, rxns, accept_warnings=True)


@pytest.fixture(scope='module')
def reverse():
    return _run(-2.0)


def _fine_mesh():
    nodes = np.concatenate([[0, 0.5e-7, 1.2e-7, 2e-7, 3.5e-7, 6e-7, 1e-6, 3e-6], np.linspace(1e-5, 1e-3, 6)])
    mesh = mesh_from_nodes(Struct(), nodes)
    mesh.symmetric = False
    return mesh


def test_off_by_default():
    absent = _run(-2.0, trap=False, enhance=False)
    conditions, defects, rxns, model = _ab(False, False)
    conditions.schottky_trap_tunneling_reactions = []
    conditions.trap_field_enhancement_reactions = []
    empty = _quiet(D3RP1D_TD, _biased(conditions, -2.0), defects, rxns, accept_warnings=True)
    assert 'J_trap_tunneling' not in absent.currents
    assert np.array_equal(np.ravel(absent.currents.t), np.ravel(empty.currents.t))
    assert np.array_equal(np.ravel(absent.currents.J_total), np.ravel(empty.currents.J_total))


def test_no_exchange_in_equilibrium_with_the_metal():
    """Traps filled as the metal's Fermi level says (c_X-/c_X = a_m/K) neither
    gain nor lose electrons, whatever the barrier."""
    conditions, defects, rxns, model = _ab()
    mesh = _fine_mesh()
    setup = trap_tunneling_setup(model, conditions, mesh)
    m = setup.num_nodes
    kT = conditions.kB * conditions.T_anneal
    x_nm = (mesh.x - mesh.x[0]) * 1e7
    barrier = 1.0 - 0.25 * x_nm[:m]
    activity = np.exp(setup.ln_N - barrier / kT)
    trap = np.full((setup.reactions.size, m), 1e17)
    filled = trap * activity[None, :] / np.exp(setup.ln_K)[:, None]
    out = trap_tunneling_terms(setup, x_nm, barrier, trap, filled, mesh.V[:m], conditions.T_anneal, conditions, False)
    one_way = np.exp(setup.ln_kf + setup.ln_N)[:, None] * out.transmission * (trap + filled)
    assert np.all(np.abs(out.rate) <= 1e-12 * one_way)
    assert np.all(out.transmission[:, 0] == 1.0)
    assert np.all(np.diff(out.transmission, axis=1) <= 0)


def test_jacobian_matches_finite_differences():
    conditions, defects, rxns, model = _ab()
    conditions.trap_field_enhancement_mass_hole = 0.5
    names = list(model.rx.label)
    conditions.trap_field_enhancement_reactions = [names[0], names[1], names[2]]
    mesh = _fine_mesh()
    bcL = surface_bc(model, conditions, defects, 'left', E_REF)
    bcR = surface_bc(model, conditions, defects, 'right', E_REF)
    nv = model.Ns + 1
    J = mesh.J
    rng = np.random.default_rng(1)
    kT = conditions.kB * conditions.T_anneal
    phi = np.linspace(float(bcL.phi), float(bcL.phi) - 60, J) + rng.normal(0, 2, J)
    w = np.log(10 ** rng.uniform(8, 17, (model.Ns, J)) + 1e3)
    y = np.concatenate([np.vstack([phi, w]).ravel(order='F'), [0.3]])
    ts = Struct(a0=1.5, dt=1e-6, H=-1.5 * np.exp(w), HD=0.0, noscale=True,
                trap_tunneling=[Struct(metal_EF_eV=bcL.EFs - kT * bcL.phi,
                                       setup=trap_tunneling_setup(model, conditions, mesh))],
                field_enhancement=field_enhancement_setup(model, conditions))
    F, Jm, aux = assemble(y, model, conditions, mesh, bcL, bcR, ts, True)
    factors = field_enhancement_factors(ts.field_enhancement, phi, mesh.x, conditions)[0]
    assert np.all(factors.max(axis=1) > 2) and np.max(np.abs(aux.trap_tunneling[0].rate)) > 0
    analytic = Jm.toarray()
    numeric = np.zeros_like(analytic)
    for k in range(y.size):
        step = 1e-6 * max(1.0, abs(y[k]))
        up = y.copy()
        down = y.copy()
        up[k] += step
        down[k] -= step
        numeric[:, k] = (assemble(up, model, conditions, mesh, bcL, bcR, ts, False)[0]
                         - assemble(down, model, conditions, mesh, bcL, bcR, ts, False)[0]) / (2 * step)
    row_max = np.maximum(np.abs(analytic).max(axis=1), np.abs(numeric).max(axis=1))
    assert np.max(np.abs(numeric - analytic) / row_max[:, None]) < 1e-6


@pytest.mark.parametrize('depth, field', [(0.8, 1e3), (0.8, 1e5), (0.8, 1e6), (0.8, 3e6), (1.95, 3e6), (1.95, 3e7)])
def test_hurkx_gamma_matches_the_integral(depth, field):
    kT = 0.025852
    mass = 0.3
    gamma, dgamma = hurkx_gamma(depth, [field, -field], mass, kT)
    K = 4.0 / 3.0 * np.sqrt(2 * mass * 9.1093837e-31 * (kT * 1.602176634e-19) ** 3) / (
        1.602176634e-19 * 1.054571817e-34 * field * 100)
    upper = depth / kT
    peak = min((2.0 / (3.0 * K)) ** 2, upper)
    top = peak - K * peak ** 1.5
    exact = quad(lambda u: np.exp(u - K * u ** 1.5 - top), 0, upper, limit=2000, epsabs=0, epsrel=1e-12,
                 points=[peak] if peak < upper else None)[0] * np.exp(top)
    assert gamma[0] == pytest.approx(exact, rel=1e-5)
    assert gamma[1] == gamma[0]
    up = hurkx_gamma(depth, [field * (1 + 1e-6)], mass, kT)[0][0]
    down = hurkx_gamma(depth, [field * (1 - 1e-6)], mass, kT)[0][0]
    assert dgamma[0] == pytest.approx((up - down) / (2e-6 * field), rel=1e-5)


def test_hurkx_gamma_vanishes_at_low_field():
    """Gamma falls smoothly to 0 at F = 0 (the field enters as F_eff =
    F^2/sqrt(F^2 + (1 V/cm)^2)): no jump at 1 V/cm, where a hard cut made the
    capture rates jump by ~3e-4 and stalled a run."""
    gamma = hurkx_gamma(0.8, [0.0, 0.5, 10.0, 1e3], 0.3, 0.025852)[0]
    assert gamma[0] == 0
    assert 0 < gamma[1] < gamma[2] < gamma[3] < 0.05
    fields = np.linspace(0.9, 1.1, 21)
    gamma_near, dgamma_near = hurkx_gamma(0.8, fields, 0.3, 0.025852)
    steps = np.diff(gamma_near)
    assert np.all(steps > 0) and np.max(steps) < 1.1 * np.min(steps)
    # dGamma/dF is that of the function (central differences)
    step = 1e-6
    up = hurkx_gamma(0.8, fields + step, 0.3, 0.025852)[0]
    down = hurkx_gamma(0.8, fields - step, 0.3, 0.025852)[0]
    assert np.allclose(dgamma_near, (up - down) / (2 * step), rtol=1e-6)


def test_zero_bias_run_has_no_trap_current(reverse):
    """The AB wafer relaxes at zero bias (a small transient current), so the
    exchange with the metal dies away with it."""
    zero = _run(0.0)
    reverse_current = abs(float(np.ravel(reverse.currents.J_trap_tunneling)[-1]))
    assert reverse_current > 1e-9
    assert abs(float(np.ravel(zero.currents.J_trap_tunneling)[-1])) < 1e-9 * reverse_current


def test_reverse_run_passes_the_checks(reverse):
    status = {row.name: row.status for row in reverse.checks}
    for name in ('Poisson residual', 'charge balance', 'charge conservation', 'element conservation',
                 'current continuity', 'external circuit'):
        assert status[name] == 'pass', name
    currents = reverse.currents
    # electrons from the metal into the traps: a negative charge current along +x
    assert float(np.ravel(currents.J_trap_tunneling_left)[-1]) < 0
    assert 'J_trap_tunneling' in reverse.prof[-1]


@pytest.mark.parametrize('change, text', [
    (dict(schottky_trap_tunneling_reactions=['no such reaction']), 'is not a reaction of the rxns database'),
    (dict(schottky_trap_tunneling_reactions=[4]), 'is not an electron capture'),
    (dict(schottky_trap_tunneling_reactions=[1]), 'is not an electron capture'),
    (dict(trap_field_enhancement_reactions=[1]), 'needs trap_field_enhancement_mass_hole'),
    (dict(schottky_trap_tunneling_depth_nm=-1.0), 'schottky_trap_tunneling_depth_nm'),
    (dict(schottky_trap_tunneling_coupling=-1.0), 'schottky_trap_tunneling_coupling'),
    (dict(EFs_ref=['bulk', 'bulk']), 'needs a Schottky barrier at the left contact'),
    (dict(schottky_ifl_eps_r=0.0), 'schottky_ifl_eps_r'),
])
def test_checker_messages(change, text):
    """Reaction lists given as indices here are replaced by the names of the
    AB reactions: 1 hole capture, 4 band-to-band."""
    conditions, defects, rxns, model = _ab()
    names = list(rxns.rxn_names)
    for field, value in change.items():
        if field.endswith('_reactions'):
            value = [names[v] if isinstance(v, int) else v for v in value]
        conditions[field] = value
    report = check_conditions(_biased(conditions, -2.0), defects, rxns, 'D3RP1D_TD')
    assert any(text in message for message in report.errors), report.errors


def test_checker_accepts_the_runs_and_warns_on_a_coarse_mesh():
    conditions, defects, rxns, model = _ab()
    report = check_conditions(_biased(conditions, -2.0), defects, rxns, 'D3RP1D_TD')
    assert not [m for m in report.errors if 'trap' in m]
    assert not [m for m in report.warnings if 'exchange electrons with the metal' in m]
    conditions.mesh_h0_nm = 10.0
    report = check_conditions(conditions, defects, rxns, 'D3RP1D_TD')
    assert any('exchange electrons with the metal' in m for m in report.warnings)


@pytest.mark.skipif(MATLAB_REVERSE_RUN is None, reason='MATLAB values not recorded yet')
def test_matlab_equals_python(reverse):
    J_total, J_trap, J_trap_left = MATLAB_REVERSE_RUN
    currents = reverse.currents
    assert float(np.ravel(currents.J_total)[-1]) == pytest.approx(J_total, rel=1e-8)
    assert float(np.ravel(currents.J_trap_tunneling)[-1]) == pytest.approx(J_trap, rel=1e-8)
    assert float(np.ravel(currents.J_trap_tunneling_left)[-1]) == pytest.approx(J_trap_left, rel=1e-8)
