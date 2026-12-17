"""The reusable Schottky barrier package (pykroger.d3rp.barrier; MATLAB
D3RP_barrier_*.m): conditions.schottky_barriers names the band carriers and
contacts with a barrier, each worked in its own frame.  The left electron
barrier alone (the default) gives the same results as before; the right
contact mirrors the left; the Jacobian with a right electron barrier and a
left hole barrier; the checker."""

import numpy as np
import pytest

from pykroger.d3rp.assemble import assemble, tunneling_floor
from pykroger.d3rp.barrier import (barrier_problems, contact_metal_fermi_level, frame_energies, make_barrier,
                                   schottky_barriers)
from pykroger.d3rp.geometry import surface_bc
from pykroger.d3rp.problem_check import check_conditions
from pykroger.d3rp.time_dependent import D3RP1D_TD
from pykroger.d3rp.trap_tunneling import field_enhancement_setup, trap_tunneling_setups
from pykroger.struct import Struct

from test_d3rp_trap_tunneling import E_REF, _ab, _biased, _fine_mesh, _quiet


def test_default_is_the_left_electron_barrier():
    conditions, defects, rxns, model = _ab()
    barriers = schottky_barriers(model, conditions)
    assert [b.name for b in barriers] == ['left electron']
    barrier = barriers[0]
    assert barrier.sign == 1 and barrier.charge == -1 and barrier.direction == 1
    assert barrier.constants.mass == 0.3 and barrier.constants.richardson == 41.0


def test_hole_frame_measures_down_from_the_metal():
    """Holes: the barrier is E_F(metal) - E_v and the frame's quasi-Fermi
    level E_F(metal) - E_Fp; the right contact's frame starts at the last node."""
    conditions, defects, rxns, model = _ab()
    conditions.schottky_tunneling_mass_hole = 0.5
    conditions.schottky_richardson_hole_A_cm2K2 = 60.0
    kT = conditions.kB * conditions.T_anneal
    phi = np.linspace(0.0, -40.0, 7)
    hole = make_barrier(model, conditions, 'left hole')
    band = frame_energies(hole, model, phi, 0.1, kT)[0]
    Ev = model.car_E[model.ih] - kT * phi
    assert np.allclose(band, 0.1 - Ev, rtol=0, atol=1e-14)
    assert hole.constants.mass == 0.5 and hole.constants.richardson == 60.0 and hole.charge == 1
    right = make_barrier(model, conditions, 'right electron')
    band_right = frame_energies(right, model, phi, 0.1, kT, vR=2.0)[0]
    Ec = model.car_E[model.ie] - kT * phi
    assert np.allclose(band_right, (Ec - 0.1 - 2.0 * kT)[::-1], rtol=0, atol=1e-14)
    assert right.direction == -1


def _swap_sides(conditions):
    for key in [k for k in list(conditions.keys()) if k.endswith('_left') or '_left_' in k]:
        other = key.replace('_left', '_right')
        if other in conditions:
            conditions[key], conditions[other] = conditions[other], conditions[key]


def test_right_contact_mirrors_the_left():
    """The AB wafer with its Schottky contact on the right and the bias
    reversed runs as the mirror image of the wafer with it on the left: the
    same currents with the opposite sign along +x (tunneling feedback and
    trap-assisted tunneling on)."""
    runs = []
    for mirror in (False, True):
        conditions, defects, rxns, model = _ab()
        conditions.schottky_tunneling_feedback = True
        if mirror:
            _swap_sides(conditions)
            conditions.EFs_ref = ['bulk', 'Ec']
            conditions.schottky_barriers = ['right electron']
        runs.append(_quiet(D3RP1D_TD, _biased(conditions, 2.0 if mirror else -2.0), defects, rxns,
                           accept_warnings=True))
    left, right = runs
    for name in ('J_total', 'J_tunneling', 'J_trap_tunneling'):
        a = float(np.ravel(left.currents[name])[-1])
        b = float(np.ravel(right.currents[name])[-1])
        assert b == pytest.approx(-a, rel=1e-8), name
    assert float(np.ravel(right.currents.J_tunneling_right)[-1]) == pytest.approx(
        -float(np.ravel(left.currents.J_tunneling_left)[-1]), rel=1e-8)
    assert float(np.ravel(right.currents.J_trap_tunneling_right)[-1]) == pytest.approx(
        -float(np.ravel(left.currents.J_trap_tunneling_left)[-1]), rel=1e-8)
    post = {leak.name: leak for leak in right.schottky_leakage_barriers}['right electron']
    assert post.J_tunnel[-1] == pytest.approx(left.schottky_leakage.J_tunnel[-1], rel=1e-8)
    status = {row.name: row.status for row in right.checks}
    for name in ('charge conservation', 'element conservation', 'current continuity', 'external circuit'):
        assert status[name] == 'pass', name


def test_jacobian_with_right_electron_and_left_hole_barriers():
    """Field emission and trap-assisted tunneling through a right electron
    barrier and a left hole barrier (the right one moves with vR)."""
    conditions, defects, rxns, model = _ab()
    names = list(rxns.rxn_names)
    conditions.EFs_ref = ['Ec', 'Ec']
    conditions.EFs_right_eV = 0.8
    conditions.schottky_barriers = ['right electron', 'left hole']
    conditions.schottky_tunneling_mass_hole = 0.5
    conditions.schottky_richardson_hole_A_cm2K2 = 60.0
    conditions.schottky_trap_tunneling_reactions = [names[0], names[1]]
    conditions.trap_field_enhancement_mass_hole = 0.5
    mesh = _fine_mesh()
    bcL = surface_bc(model, conditions, defects, 'left', E_REF)
    bcR = surface_bc(model, conditions, defects, 'right', E_REF)
    J = mesh.J
    rng = np.random.default_rng(2)
    kT = conditions.kB * conditions.T_anneal
    phi = np.linspace(float(bcL.phi), float(bcL.phi) - 60, J) + rng.normal(0, 2, J)
    w = np.log(10 ** rng.uniform(8, 17, (model.Ns, J)) + 1e3)
    y = np.concatenate([np.vstack([phi, w]).ravel(order='F'), [0.3]])
    setups = trap_tunneling_setups(model, conditions, mesh)
    assert sorted(s.barrier.name for s in setups) == ['left hole', 'right electron']
    tunneling = []
    for barrier in schottky_barriers(model, conditions):
        bc = bcL if barrier.side == 'left' else bcR
        metal = contact_metal_fermi_level(barrier, bc, kT)
        vR = y[-1] if barrier.side == 'right' else 0.0
        tunneling.append(Struct(barrier=barrier, metal_EF_eV=metal,
                                floor_eV=tunneling_floor(y, model, conditions, mesh, barrier, metal, vR)))
    ts = Struct(a0=1.5, dt=1e-6, H=-1.5 * np.exp(w), HD=0.0, noscale=True, tunneling=tunneling,
                trap_tunneling=[Struct(setup=s, metal_EF_eV=contact_metal_fermi_level(
                    s.barrier, bcL if s.barrier.side == 'left' else bcR, kT)) for s in setups],
                field_enhancement=field_enhancement_setup(model, conditions))
    F, Jm, aux = assemble(y, model, conditions, mesh, bcL, bcR, ts, True)
    assert len(aux.tunneling) == 2 and len(aux.trap_tunneling) == 2
    assert all(np.max(np.abs(entry.rate)) > 0 for entry in aux.trap_tunneling)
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


@pytest.mark.parametrize('change, text', [
    (dict(schottky_barriers=['middle electron']), 'is not one of left electron'),
    (dict(schottky_barriers=['left electron', 'left electron']), 'twice'),
    (dict(schottky_barriers=[]), 'is empty'),
    (dict(schottky_barriers=['left electron'], schottky_trap_tunneling_reactions=[1]), 'names no hole barrier'),
    (dict(schottky_barriers=['left hole'], schottky_trap_tunneling_reactions=[1]), 'schottky_tunneling_mass_hole'),
    (dict(schottky_barriers=['right electron'], schottky_tunneling_feedback=True), 'Schottky contact at the right'),
])
def test_checker_messages(change, text):
    """Reaction lists given as indices are replaced by the AB reaction names
    (1: a hole capture)."""
    conditions, defects, rxns, model = _ab()
    names = list(rxns.rxn_names)
    for field, value in change.items():
        if field.endswith('_reactions'):
            value = [names[v] if isinstance(v, int) else v for v in value]
        conditions[field] = value
    report = check_conditions(_biased(conditions, -2.0), defects, rxns, 'D3RP1D_TD')
    assert any(text in message for message in report.errors), report.errors


def test_checker_accepts_named_barriers():
    conditions, defects, rxns, model = _ab()
    conditions.schottky_barriers = ['left electron']
    conditions.schottky_tunneling_feedback = True
    report = check_conditions(_biased(conditions, -2.0), defects, rxns, 'D3RP1D_TD')
    assert not [m for m in report.errors if 'barrier' in m or 'schottky' in m], report.errors
    assert barrier_problems(None, conditions) == []
