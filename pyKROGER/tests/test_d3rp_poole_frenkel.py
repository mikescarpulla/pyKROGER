"""Poole-Frenkel lowering of the emission from chosen traps
(conditions.trap_poole_frenkel_reactions; pykroger.d3rp.trap_tunneling,
MATLAB D3RP_field_enhancement_*.m): off by default, the factors against the
formula, together with the Hurkx enhancement, the Jacobian against finite
differences, the problem checks, and a short run of the AB wafer."""

import numpy as np
import pytest

from pykroger.d3rp.assemble import assemble
from pykroger.d3rp.geometry import surface_bc
from pykroger.d3rp.problem_check import check_conditions
from pykroger.d3rp.trap_tunneling import (field_enhancement_factors, field_enhancement_setup,
                                          hurkx_gamma_with_depth, node_field, smooth_field)
from pykroger.struct import Struct

from test_d3rp_trap_tunneling import E_REF, _ab, _biased, _fine_mesh, _quiet

# MATLAB (Octave 8.4) examples/E30_poole_frenkel.m: M_i^{0} summed over the
# nodes within 50 nm at the end of the reverse run without and with the
# lowering, and the end J_total with it (A/cm2)
MATLAB_REVERSE_RUN = (4.028767520343e+05, 9.754210168032e+04, -2.712626413179e+01)

# the AB wafer: reaction 1 (X_B^- + h) and 2 (M_i^+ + e) have a trap that
# attracts the emitted carrier; reaction 0 (X_B^0 + e) does not
ATTRACTIVE = (1, 2)


def _setup(pf, hurkx=()):
    conditions, defects, rxns, model = _ab(trap=False, enhance=False)
    names = list(model.rx.label)
    conditions.trap_poole_frenkel_reactions = [names[k] for k in pf]
    if hurkx:
        conditions.trap_field_enhancement_reactions = [names[k] for k in hurkx]
        conditions.trap_field_enhancement_mass_hole = 0.5
    return conditions, defects, rxns, model


def _phi(conditions, mesh, drop=60.0):
    rng = np.random.default_rng(3)
    return np.linspace(0.0, -drop, mesh.J) + rng.normal(0, 1, mesh.J)


def test_off_by_default():
    conditions, defects, rxns, model = _ab(trap=False, enhance=False)
    assert field_enhancement_setup(model, conditions) is None


def test_lowering_constant():
    """dE = sqrt(q F/(pi eps0 eps_r)): about 0.24 eV at 1 MV/cm with eps_r 10."""
    conditions, defects, rxns, model = _setup(ATTRACTIVE)
    setup = field_enhancement_setup(model, conditions)
    q, eps0 = 1.602176634e-19, 8.8541878128e-12
    expected = np.sqrt(q * 1e8 / (np.pi * eps0 * 10.0))
    assert setup.poole_frenkel_beta * 1e3 == pytest.approx(expected, rel=1e-12)
    assert 0.235 < expected < 0.245


def test_factors_follow_the_formula():
    conditions, defects, rxns, model = _setup(ATTRACTIVE)
    setup = field_enhancement_setup(model, conditions)
    mesh = _fine_mesh()
    kT = conditions.kB * conditions.T_anneal
    phi = _phi(conditions, mesh)
    out = field_enhancement_factors(setup, phi, mesh.x, conditions)
    forward, backward = out[0], out[5]
    field = np.abs(node_field(phi, mesh.x, kT)[0])
    assert np.all(forward == 1.0)
    # the field enters as F_eff = F^2/sqrt(F^2 + (1 V/cm)^2) (smooth_field)
    effective = smooth_field(field)[0]
    for k in range(setup.reactions.size):
        lowering = np.minimum(setup.poole_frenkel_beta * np.sqrt(effective), setup.depth_eV[k])
        assert np.allclose(backward[k], np.exp(lowering / kT), rtol=1e-13)
    # the lowering is capped at the depth of the level (no barrier left)
    assert np.max(backward) > 1.5


def test_hurkx_at_the_lowered_depth():
    conditions, defects, rxns, model = _setup((2,), hurkx=(1, 2))
    setup = field_enhancement_setup(model, conditions)
    assert list(setup.hurkx) == [True, True] and list(setup.poole_frenkel) == [False, True]
    mesh = _fine_mesh()
    kT = conditions.kB * conditions.T_anneal
    phi = _phi(conditions, mesh)
    out = field_enhancement_factors(setup, phi, mesh.x, conditions)
    field = np.abs(node_field(phi, mesh.x, kT)[0])
    lowering = np.minimum(setup.poole_frenkel_beta * np.sqrt(smooth_field(field)[0]), setup.depth_eV[1])
    gamma = hurkx_gamma_with_depth(setup.depth_eV[1] - lowering, field, setup.mass[1], kT)[0]
    assert np.allclose(out[0][1], 1 + gamma, rtol=1e-13)
    assert np.allclose(out[5][1], (1 + gamma) * np.exp(lowering / kT), rtol=1e-13)
    # Hurkx alone: the same factor both ways
    assert np.array_equal(out[0][0], out[5][0])


def test_depth_derivative_of_gamma():
    kT = 0.025852
    field = np.array([1e5, 1e6, 3e6])
    depth = np.array([0.6, 0.8, 0.9])
    gamma, dgamma, dgamma_ddepth = hurkx_gamma_with_depth(depth, field, 0.3, kT)
    step = 1e-6
    up = hurkx_gamma_with_depth(depth + step, field, 0.3, kT)[0]
    down = hurkx_gamma_with_depth(depth - step, field, 0.3, kT)[0]
    assert np.allclose(dgamma_ddepth, (up - down) / (2 * step), rtol=1e-4)


def test_jacobian_matches_finite_differences():
    conditions, defects, rxns, model = _setup((0, 1, 2), hurkx=(1,))
    mesh = _fine_mesh()
    bcL = surface_bc(model, conditions, defects, 'left', E_REF)
    bcR = surface_bc(model, conditions, defects, 'right', E_REF)
    J = mesh.J
    rng = np.random.default_rng(1)
    phi = np.linspace(float(bcL.phi), float(bcL.phi) - 60, J) + rng.normal(0, 2, J)
    w = np.log(10 ** rng.uniform(8, 17, (model.Ns, J)) + 1e3)
    y = np.concatenate([np.vstack([phi, w]).ravel(order='F'), [0.3]])
    ts = Struct(a0=1.5, dt=1e-6, H=-1.5 * np.exp(w), HD=0.0, noscale=True,
                field_enhancement=field_enhancement_setup(model, conditions))
    F, Jm, aux = assemble(y, model, conditions, mesh, bcL, bcR, ts, True)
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


def test_problem_checks():
    conditions, defects, rxns, model = _setup((0, 2))
    report = _quiet(check_conditions, conditions, rxns=rxns)
    warned = [text for text in report.warnings if 'trap_poole_frenkel_reactions' in text]
    assert len(warned) == 1 and 'X_{B}^{0}' in warned[0]
    conditions.trap_poole_frenkel_reactions = ['no such reaction']
    report = _quiet(check_conditions, conditions, rxns=rxns)
    assert any('is not a reaction of the rxns database' in text for text in report.errors)
    conditions.trap_poole_frenkel_reactions = [list(rxns.rxn_names)[4]]
    report = _quiet(check_conditions, conditions, rxns=rxns)
    assert any('trap_poole_frenkel_reactions' in text and 'capture' in text for text in report.errors)
    conditions.trap_poole_frenkel_reactions = [list(rxns.rxn_names)[2]]
    conditions.trap_poole_frenkel_eps_r = -1.0
    report = _quiet(check_conditions, conditions, rxns=rxns)
    assert any('trap_poole_frenkel_eps_r' in text for text in report.errors)


def test_reverse_run_empties_the_traps_faster():
    """Under reverse bias the lowering raises the emission from M_i^0 in the
    depletion layer, so less M_i^0 is left there; the run passes the checks."""
    from pykroger.d3rp.time_dependent import D3RP1D_TD

    def run(pf):
        conditions, defects, rxns, model = _setup((2,) if pf else ())
        if not pf:
            del conditions['trap_poole_frenkel_reactions']
        return _quiet(D3RP1D_TD, _biased(conditions, -2.0), defects, rxns, accept_warnings=True)

    plain = run(False)
    lowered = run(True)
    names = list(plain.names)
    k = names.index('M_{i}^{0}')
    near = np.asarray(plain.prof[-1].x_um) < 0.05
    plain_filled = np.asarray(plain.prof[-1].C)[near, k]
    lowered_filled = np.asarray(lowered.prof[-1].C)[near, k]
    assert np.sum(lowered_filled) < np.sum(plain_filled)
    assert np.sum(plain_filled) == pytest.approx(MATLAB_REVERSE_RUN[0], rel=1e-10)
    assert np.sum(lowered_filled) == pytest.approx(MATLAB_REVERSE_RUN[1], rel=1e-10)
    # the mean over the faces carries the round-off of the large one-way currents
    assert float(np.ravel(lowered.currents.J_total)[-1]) == pytest.approx(MATLAB_REVERSE_RUN[2], rel=1e-7)
    status = {row.name: row.status for row in lowered.checks}
    for name in ('Poisson residual', 'charge conservation', 'element conservation', 'current continuity'):
        assert status[name] == 'pass', name
