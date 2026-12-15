"""Interfaces at the faces (conditions.interfaces, pykroger.d3rp.interface_reactions;
MATLAB D3RP/D3RP_interface_reactions_*.m): sheet species, interface reactions
with the bulk at the face and the metal, lattice-gas statistics on the
interface sites, dipole sheet species, the Jacobian, the conservation checks
and short runs of the AB wafer."""

import contextlib
import io

import numpy as np
import pytest

from pykroger.d3rp import hypothetical_ab
from pykroger.d3rp.assemble import assemble
from pykroger.d3rp.geometry import mesh_from_nodes, surface_bc
from pykroger.d3rp.interface_states import build_interface, equilibrium_densities, interface_terms
from pykroger.d3rp.problem_check import check_conditions
from pykroger.d3rp.site_exclusion import site_exclusion_setup
from pykroger.d3rp.time_dependent import D3RP1D_TD
from pykroger.kinetics import kinetic_network
from pykroger.struct import Struct

E_REF = 0.24
DEPTH_EV = 0.4         # level of the donor-like states below Ec
SITES_CM2 = 1e12
SIGMA_E = 1e-15
SIGMA_H = 1e-16


def _quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def _ab(interfaces=None, interface_defects=None):
    conditions, defects, rxns = _quiet(hypothetical_ab.setup)
    conditions.EFs_ref = ['Ec', 'bulk']
    conditions.EFs_left_eV = 1.0
    if interfaces is not None:
        conditions.interfaces = interfaces
    if interface_defects is not None:
        conditions.interface_defects = interface_defects
    model = kinetic_network(defects, conditions, conditions.T_anneal, rxns)
    model.site_exclusion = site_exclusion_setup(model, conditions, defects)
    return conditions, defects, rxns, model


def _setup(interfaces=None, interface_defects=None, J=9):
    conditions, defects, rxns, model = _ab(interfaces, interface_defects)
    mesh = mesh_from_nodes(Struct(), np.linspace(0, 1e-3, J))
    mesh.symmetric = False
    bcL = surface_bc(model, conditions, defects, 'left', E_REF)
    bcR = surface_bc(model, conditions, defects, 'right', E_REF)
    interface = build_interface(conditions, model, mesh, bcL, bcR, defects.element_names)
    return conditions, defects, model, mesh, bcL, bcR, interface


def _donor_states():
    """One donor-like level DEPTH_EV below Ec at the left contact, exchanging
    with band electrons and holes (interface_defects)."""
    return Struct(name='donor states', location='left', kind='donor', sheet_density_cm2=SITES_CM2,
                  center_below_Ec_eV=DEPTH_EV, capture_carriers=['e^{-}', 'h^{+}'],
                  capture_cross_section_cm2=[SIGMA_E, SIGMA_H])


def _donor_sheet(model, initial=(0.0, 0.0)):
    """The same states as sheet species with SRH interface reactions."""
    Ec = float(model.bands.Ec)
    level = Ec - DEPTH_EV
    return Struct(name='donor interface', location='left', reservoir='metal',
                  sites=[Struct(name='D_site', density_cm2=SITES_CM2)],
                  sheet_species=[Struct(name='D^{+1}', charge=1, site='D_site', standard_energy_eV=0.0,
                                        initial_cm2=initial[0]),
                                 Struct(name='D^{0}', charge=0, site='D_site', standard_energy_eV=level,
                                        initial_cm2=initial[1])],
                  reactions=[Struct(name='e capture', reactant_names=['D^{+1}@sheet', 'e^{-}@face'],
                                    product_names=['D^{0}@sheet'], rate_type='SRH', k0=SIGMA_E),
                             Struct(name='h capture', reactant_names=['D^{0}@sheet', 'h^{+}@face'],
                                    product_names=['D^{+1}@sheet'], rate_type='SRH', k0=SIGMA_H)])


def _M_trap(dipole_nm=0.0, metal_rate=1e6, capture_velocity=1e2, kb_mode='DetailedBalance', bind_eV=1.0):
    """M_i^{+1} reaching the left contact is trapped on an interface site as
    M_s^{+1}, which takes an electron from the metal (M_s^{0}); M_s^{0} can be
    a dipole."""
    return Struct(name='M trap', location='left', reservoir='metal',
                  sites=[Struct(name='M_site', density_cm2=1e14)],
                  sheet_species=[Struct(name='M_{s}^{+1}', charge=1, site='M_site', elements={'M': 1},
                                        standard_energy_eV=-bind_eV),
                                 Struct(name='M_{s}^{0}', charge=0, site='M_site', elements={'M': 1},
                                        standard_energy_eV=-bind_eV + 0.5, dipole_separation_nm=dipole_nm,
                                        dipole_eps_r=2.0)],
                  reactions=[Struct(name='M trapping', reactant_names=['M_{i}^{+1}@face', 'M_site@sheet'],
                                    product_names=['M_{s}^{+1}@sheet'], rate_type='velocity', k0=capture_velocity,
                                    kb_mode=kb_mode),
                             Struct(name='metal electron', reactant_names=['M_{s}^{+1}@sheet', 'e^{-}@metal'],
                                    product_names=['M_{s}^{0}@sheet'], rate_type='arrhenius', k0=metal_rate)])


def _y(conditions, phi, c, n, vR=0.0):
    Y = np.vstack([phi, np.log(c + conditions.solver.c_shift)])
    return np.concatenate([Y.ravel(order='F'), np.log(n + conditions.solver.c_shift), [vR]])


def _ts(model, mesh, interface, n, dt=1e-6):
    return Struct(a0=1.5, dt=dt, H=-1e15 * np.ones((model.Ns, mesh.J)), HD=0.0, noscale=True, interface=interface,
                  H_interface=-1.5 * n)


def _terms(interface, model, conditions, mesh, phi, c, n):
    nv = model.Ns + 1
    J = mesh.J
    y = np.concatenate([np.zeros(nv * J), np.log(n + conditions.solver.c_shift), [0.0]])
    zeros = np.zeros((model.Ns, J))
    ts = Struct(a0=0.0, dt=1.0, H_interface=np.zeros(n.size))
    return interface_terms(interface, y, nv, J, phi, c, c + conditions.solver.c_shift, zeros, zeros,
                           np.ones((model.Ns, J)), model, conditions, ts, False)


def test_off_without_entries():
    for entries in (None, []):
        conditions, defects, model, mesh, bcL, bcR, interface = _setup(entries)
        assert interface is None
        report = check_conditions(conditions, defects, None, 'D3RP1D_TD')
        assert not [m for m in report.errors if 'interface' in m]


def test_sheet_species_reproduce_interface_states():
    """Donor states as sheet species with SRH reactions give the rates of
    interface_defects: same state rows and carrier losses."""
    rng = np.random.default_rng(3)
    old = _setup(interface_defects=[_donor_states()])
    conditions, defects, model, mesh, bcL, bcR, _ = old
    new = _setup(interfaces=[_donor_sheet(model)])
    phi = float(bcL.phi) + np.linspace(0, 10.0, mesh.J)
    c = np.exp(rng.uniform(np.log(1e8), np.log(1e17), (model.Ns, mesh.J)))
    n = np.array([3e11, 7e11])
    out_old = _terms(old[-1], model, conditions, mesh, phi, c, n)
    out_new = _terms(new[-1], model, new[0], mesh, phi, c, n)
    assert np.allclose(out_new.F, out_old.F, rtol=1e-12, atol=1e-6)
    assert np.allclose(out_new.carrier_loss, out_old.carrier_loss, rtol=1e-12, atol=1e-6)
    assert np.allclose(out_new.charge, out_old.charge, rtol=0, atol=0)


def test_equilibrium_with_the_metal_is_at_rest_and_langmuir():
    """Sheet densities in equilibrium with the bulk M_i at the face and with
    the metal electrons: every interface reaction is at rest, and the
    coverage follows the lattice-gas (Langmuir) result."""
    conditions, defects, model, mesh, bcL, bcR, interface = _setup([_M_trap()])
    kT = conditions.kB * conditions.T_anneal
    faces = interface.faces
    phi = float(bcL.phi) + np.linspace(0, 5.0, mesh.J)
    c = np.full((model.Ns, mesh.J), 1e12)
    iM = list(model.names).index('M_{i}^{+1}')
    EFm = interface.metal_EF_eV
    # eta of M_i^{+1} at the face, then the sheet densities from the lattice gas
    eta_M = model.g[iM] + kT * np.log(c[iM, 0] / np.exp(model.lnN[iM])) + kT * phi[0]
    g = np.array([-1.0, -0.5])
    eta_sheet = np.array([eta_M, eta_M + EFm])        # M_s^{+1} = M_i^{+1}; M_s^{0} = M_s^{+1} + e-(metal)
    # n_k / empty = exp(-(g_k + q_k kT phi - eta_k)/kT)
    ratio = np.exp(-(g + np.array([1.0, 0.0]) * kT * phi[0] - eta_sheet) / kT)
    N = faces.site_density[0]
    empty = N / (1 + ratio.sum())
    n = empty * ratio
    out = _terms(interface, model, conditions, mesh, phi, c, n)
    total = np.abs(out.face_rate)
    assert np.all(total < 1e-9 * (1 + n.max()))
    assert n.sum() / N == pytest.approx(ratio.sum() / (1 + ratio.sum()), rel=1e-12)


def test_dipole_steps_the_contact_potential():
    """A dipole sheet density n moves phi_0 by q n d/(eps0 eps_r kBT) and the
    electron barrier down by q n d/(eps0 eps_r)."""
    d_nm = 0.5
    conditions, defects, model, mesh, bcL, bcR, interface = _setup([_M_trap(dipole_nm=d_nm)])
    kT = conditions.kB * conditions.T_anneal
    phi = float(bcL.phi) + np.linspace(0, 3.0, mesh.J)
    c = np.full((model.Ns, mesh.J), 1e10)
    c[:, 0] = bcL.c
    n = np.array([0.0, 2e12])
    ts = _ts(model, mesh, interface, n)
    y = _y(conditions, phi, c, n)
    F0 = assemble(y, model, conditions, mesh, bcL, bcR, ts, False)[0][0]
    step = conditions.q * 2e12 * d_nm * 1e-7 / (conditions.eps0 * 2.0)   # V
    assert -F0 * kT == pytest.approx(step, rel=1e-12)
    assert step == pytest.approx(0.09048, rel=1e-3)


@pytest.mark.parametrize('dipole_nm', [0.0, 0.5])
def test_jacobian_matches_finite_differences(dipole_nm):
    conditions, defects, model, mesh, bcL, bcR, interface = _setup([_M_trap(dipole_nm=dipole_nm), ], J=11)
    nv = model.Ns + 1
    rng = np.random.default_rng(7)
    phi = float(bcL.phi) + np.linspace(0, 20.0, mesh.J) + rng.normal(0, 0.5, mesh.J)
    c = np.exp(rng.uniform(np.log(1e10), np.log(1e17), (model.Ns, mesh.J)))
    n = np.array([3e12, 5e12])
    y = _y(conditions, phi, c, n, vR=0.3)
    ts = _ts(model, mesh, interface, n)
    jacobian = assemble(y, model, conditions, mesh, bcL, bcR, ts, True)[1].toarray()
    columns = list(range(nv * mesh.J, nv * mesh.J + interface.n_unknowns)) + list(range(0, nv))
    worst = 0.0
    for k in columns:
        step = 1e-6 * max(1, abs(y[k]))
        y_plus = y.copy()
        y_minus = y.copy()
        y_plus[k] += step
        y_minus[k] -= step
        reference = (assemble(y_plus, model, conditions, mesh, bcL, bcR, ts, False)[0] -
                     assemble(y_minus, model, conditions, mesh, bcL, bcR, ts, False)[0]) / (2 * step)
        scale = np.maximum(np.abs(jacobian).max(axis=1), 1e-300)
        worst = max(worst, np.max(np.abs(jacobian[:, k] - reference) / scale))
    assert worst < 1e-5


@pytest.mark.parametrize('change, text', [
    (lambda e: e.reactions[0].update(product_names=['M_{s}^{0}@sheet']), 'charge does not balance'),
    (lambda e: e.sheet_species[0].update(elements={}), 'element M does not balance'),
    (lambda e: e.reactions[0].update(reactant_names=['M_{i}^{+1}@face']), 'site M_site does not balance'),
    (lambda e: e.reactions[1].update(reactant_names=['M_{s}^{+1}@sheet', 'e^{-}@ambient']), 'not an element'),
    (lambda e: e.reactions[0].update(kb_mode='irreversible'), 'irreversible'),
    (lambda e: e.update(location='middle'), "location must be 'left' or 'right'"),
])
def test_checker_messages(change, text):
    entry = _M_trap()
    change(entry)
    conditions, defects, rxns, model = _ab([entry])
    report = check_conditions(conditions, defects, rxns, 'D3RP1D_TD')
    messages = report.errors + report.warnings
    assert any(text in m for m in messages), messages


def test_checker_accepts_balanced_reactions():
    conditions, defects, rxns, model = _ab([_M_trap()])
    report = check_conditions(conditions, defects, rxns, 'D3RP1D_TD')
    assert not [m for m in report.errors if 'interface' in m], report.errors


def _biased(conditions, voltage):
    conditions.bias_times_s = [0, 1e-9, 1e-6]
    conditions.bias_voltages_V = [0, voltage, voltage]
    conditions.t_out = [1e-9, 1e-7, 1e-6]
    conditions.bias_series_resistance_ohm = 0.0
    conditions.device_area_cm2 = 1.0
    return conditions


def _run(interfaces, voltage=-2.0, closed=False):
    conditions, defects, rxns, model = _ab(interfaces)
    if closed:
        # no exchange of M or X with the ambient: M leaves the bulk only through the interface reaction
        conditions.surface_exchange_flag = 'Robin'
        conditions.surface_velocity_cm_s = 0.0
    return _quiet(D3RP1D_TD, _biased(conditions, voltage), defects, rxns, accept_warnings=True)


@pytest.fixture(scope='module')
def trapped_run():
    return _run([_M_trap(kb_mode='irreversible')], closed=True)


def test_empty_interfaces_give_the_same_run():
    absent = _run(None)
    empty = _run([])
    assert np.array_equal(np.ravel(absent.currents.J_total), np.ravel(empty.currents.J_total))


def test_trapped_atoms_are_conserved(trapped_run):
    """M that leaves the bulk at the face is on the interface: the total M
    (bulk + sheet) stays the same."""
    result = trapped_run
    sheet = np.asarray(result.interface_states.sheet_species_density_cm2)
    assert list(result.interface_states.sheet_species_names) == ['M_{s}^{+1}', 'M_{s}^{0}']
    assert sheet[:, -1].sum() > 1e-3 * result.element_totals[3, 0]
    # element totals count the sheet species: M (bulk + sheet) is conserved
    M_total = np.asarray(result.element_totals)[3]
    assert np.allclose(M_total, M_total[0], rtol=1e-8)
    status = {row.name: row.status for row in result.checks}
    for name in ('Poisson residual', 'charge balance', 'contact conditions', 'current continuity'):
        assert status[name] == 'pass', name
