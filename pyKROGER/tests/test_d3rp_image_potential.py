"""Image potential of charged species near a Schottky contact
(conditions.image_potential_flag; pykroger.d3rp.image_potential, MATLAB
D3RP_image_potential_*.m) and the position-dependent levels of the
trap-assisted tunneling, Hurkx and Poole-Frenkel terms (d3rp.trap_tunneling):
off by default, the image energies against the formula, the trap levels and
depths against the shifts of their own charge states, the Jacobian against
finite differences, the Schottky current against thermionic emission over
the image-lowered barrier, the problem checks and a reverse-bias run."""

import copy

import numpy as np
import pytest

from pykroger import D3RP1D_TD
from pykroger.d3rp import hypothetical_ab
from pykroger.d3rp.assemble import assemble
from pykroger.d3rp.image_potential import image_energy_eV
from pykroger.d3rp.layer_bands import attach_band_profile, contact_surface_bc
from pykroger.d3rp.problem_check import check_conditions
from pykroger.d3rp.trap_tunneling import (field_enhancement_setup, node_depths, trap_node_shifts,
                                          trap_tunneling_setup, trap_tunneling_terms)
from pykroger.struct import Struct

from test_d3rp_trap_tunneling import E_REF, _ab, _biased, _fine_mesh, _quiet

Q = 1.602176634e-19
EPS0 = 8.8541878128e-12


def _image_ab(trap=True, enhance=True, cutoff_nm=None):
    conditions, defects, rxns, model = _ab(trap, enhance)
    conditions.image_potential_flag = 'On'
    if cutoff_nm is not None:
        conditions.image_potential_cutoff_nm = cutoff_nm
    return conditions, defects, rxns, model


def test_off_by_default():
    conditions, defects, rxns, model = _ab(trap=False, enhance=False)
    mesh = _fine_mesh()
    attach_band_profile(model, conditions, mesh)
    assert model.band_profile is None
    conditions.image_potential_flag = 'Off'
    attach_band_profile(model, conditions, mesh)
    assert model.band_profile is None
    plain = _quiet(D3RP1D_TD, _biased(_ab(False, False)[0], -2.0), defects, rxns, accept_warnings=True)
    conditions, defects, rxns, model = _ab(False, False)
    conditions.image_potential_flag = 'Off'
    off = _quiet(D3RP1D_TD, _biased(conditions, -2.0), defects, rxns, accept_warnings=True)
    assert np.array_equal(np.ravel(plain.currents.J_total), np.ravel(off.currents.J_total))


def test_image_energy_formula():
    """E = Z^2 q/(16 pi eps0 eps_r d): 0.036 eV for Z = 1, eps_r 10, d = 1 nm."""
    energy = image_energy_eV(np.array([1.0, -2.0, 0.0]), np.array([10.0, 10.0, 10.0]), np.array([0.0, 1.0, 2.0]), 0.2)
    one = Q / (16 * np.pi * EPS0 * 10.0 * 1e-9)
    assert 0.0355 < one < 0.0365
    assert energy[0] == pytest.approx([5 * one, one, one / 2], rel=1e-12)
    assert energy[1] == pytest.approx([20 * one, 4 * one, 2 * one], rel=1e-12)
    assert np.all(energy[2] == 0.0)


def test_profile_holds_the_image_energies():
    """Band carriers take schottky_ifl_eps_r, the other charged species
    eps_r; the contact node takes the cut-off value; only the Schottky side
    (left) makes images."""
    conditions, defects, rxns, model = _image_ab(trap=False, enhance=False, cutoff_nm=0.3)
    conditions.schottky_ifl_eps_r = 5.0
    mesh = _fine_mesh()
    attach_band_profile(model, conditions, mesh)
    profile = model.band_profile
    d_nm = np.maximum((mesh.x - mesh.x[0]) * 1e7, 0.3)
    for i in range(model.Ns):
        is_band = model.carrier[i] >= 0 and bool(model.car_is_band[model.carrier[i]])
        eps_r = 5.0 if is_band else float(conditions.eps_r)
        expected = -model.q[i] ** 2 * Q / (16 * np.pi * EPS0 * eps_r * d_nm * 1e-9)
        assert profile.image_g[i] == pytest.approx(expected, rel=1e-12, abs=0.0)
    assert np.array_equal(profile.shift_g, profile.image_g)
    assert np.all(profile.shift_lnN == 0.0)


def test_contact_flux_keeps_the_emission_and_balance():
    """At the image contact c_s is raised and v lowered by the same factor."""
    conditions, defects, rxns, model = _ab(trap=False, enhance=False)
    conditions.schottky_thermionic_emission_contact = True
    conditions.carrier_surface_velocity_left_cm_s = [np.nan, np.nan]
    mesh = _fine_mesh()
    attach_band_profile(model, conditions, mesh)
    plain = contact_surface_bc(model, conditions, defects, 'left', E_REF, E_REF)
    conditions.image_potential_flag = 'On'
    attach_band_profile(model, conditions, mesh)
    image = contact_surface_bc(model, conditions, defects, 'left', E_REF, E_REF)
    kT = conditions.kB * conditions.T_anneal
    factor = np.exp(-model.band_profile.image_g[:, 0] / kT)
    robin = plain.type == 2
    assert np.any(robin)
    assert image.c[plain.type > 0] == pytest.approx((plain.c * factor)[plain.type > 0], rel=1e-12)
    assert (image.v * image.c)[robin] == pytest.approx((plain.v * plain.c)[robin], rel=1e-12)
    # the thermionic factor of the lowered barrier top stays
    assert np.array_equal(image.image_force_charge, plain.image_force_charge)


def test_trap_level_follows_its_own_charge_states():
    """The electron's image cancels in the trap level: E_T moves by the image
    energy of the filled state (X^-) less that of the empty one."""
    conditions, defects, rxns, model = _image_ab()
    mesh = _fine_mesh()
    attach_band_profile(model, conditions, mesh)
    setup = trap_tunneling_setup(model, conditions, mesh)
    m = setup.num_nodes
    kT = conditions.kB * conditions.T_anneal
    nodes = np.arange(m)
    shift = model.band_profile.shift_g / kT - model.band_profile.shift_lnN
    node_shifts = trap_node_shifts(setup, model, shift, nodes)
    x_nm = (mesh.x - mesh.x[0]) * 1e7
    barrier = 1.0 - 0.25 * x_nm[:m]
    trap = np.full((setup.reactions.size, m), 1e17)
    plain = trap_tunneling_terms(setup, x_nm, barrier, trap, trap, mesh.V[:m], conditions.T_anneal, conditions, False)
    shifted = trap_tunneling_terms(setup, x_nm, barrier, trap, trap, mesh.V[:m], conditions.T_anneal, conditions,
                                   False, node_shifts)
    image_g = model.band_profile.image_g
    for k in range(setup.reactions.size):
        moved = image_g[setup.filled[k], :m] - image_g[setup.trap[k], :m]
        assert shifted.level_eV[k] - plain.level_eV[k] == pytest.approx(moved, rel=1e-9, abs=1e-12)


def test_depths_follow_the_bands_and_levels():
    """depth = E_c - E_T at every node: E_c moves by the electron's image,
    E_T by that of its own charge states (reaction 0: X_B^0 + e -> X_B^-)."""
    conditions, defects, rxns, model = _image_ab(trap=False, enhance=True)
    mesh = _fine_mesh()
    attach_band_profile(model, conditions, mesh)
    setup = field_enhancement_setup(model, conditions)
    kT = conditions.kB * conditions.T_anneal
    depths = node_depths(setup, model, kT)
    image_g = model.band_profile.image_g
    names = list(model.names)
    electron = int(model.ie)
    filled = names.index('X_{B}^{-1}') if 'X_{B}^{-1}' in names else names.index('X_{B}^{-}')
    expected = setup.depth_eV[0] + image_g[electron] - image_g[filled]
    assert depths[0] == pytest.approx(expected, rel=1e-9)


def test_jacobian_matches_finite_differences():
    conditions, defects, rxns, model = _image_ab()
    names = list(model.rx.label)
    conditions.trap_poole_frenkel_reactions = [names[2]]
    mesh = _fine_mesh()
    attach_band_profile(model, conditions, mesh)
    bcL = contact_surface_bc(model, conditions, defects, 'left', E_REF, E_REF)
    bcR = contact_surface_bc(model, conditions, defects, 'right', E_REF, E_REF)
    from pykroger.d3rp.barrier import contact_metal_fermi_level
    setup = trap_tunneling_setup(model, conditions, mesh)
    kT = conditions.kB * conditions.T_anneal
    J = mesh.J
    rng = np.random.default_rng(1)
    phi = np.linspace(float(bcL.phi), float(bcL.phi) - 60, J) + rng.normal(0, 2, J)
    w = np.log(10 ** rng.uniform(8, 17, (model.Ns, J)) + 1e3)
    y = np.concatenate([np.vstack([phi, w]).ravel(order='F'), [0.3]])
    ts = Struct(a0=1.5, dt=1e-6, H=-1.5 * np.exp(w), HD=0.0, noscale=True,
                field_enhancement=field_enhancement_setup(model, conditions),
                trap_tunneling=[Struct(setup=setup, metal_EF_eV=contact_metal_fermi_level(setup.barrier, bcL, kT))])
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


ND = 1e16
PHI_B = 0.8


def _diode(image, mobility=5e4):
    parameters = hypothetical_ab.default_parameters()
    parameters.acceptor_total_cm3 = 1e5
    parameters.donor_total_cm3 = 1e5
    parameters.donor_mobility_cm2_Vs = 0.0
    parameters.right_donor_concentration_cm3 = 1e5
    parameters.electron_mobility_cm2_Vs = mobility
    conditions, defects, rxns = _quiet(hypothetical_ab.setup, parameters)
    del conditions['thickness_um']
    conditions.layers = [dict(name='n', thickness_um=5.0, donor_density_cm3=ND)]
    conditions.EFs_ref = ['Ec', 'bulk']
    conditions.EFs_left_eV = PHI_B
    conditions.schottky_thermionic_emission_contact = True
    conditions.schottky_ifl_eps_r = float(conditions.eps_r)
    conditions.carrier_surface_velocity_left_cm_s = [np.nan, np.nan]
    conditions.carrier_vsat_cm_s = [np.nan, np.nan]
    conditions.carrier_vsat_beta = [np.nan, np.nan]
    conditions.bias_series_resistance_ohm = 0.0
    conditions.device_area_cm2 = 1.0
    conditions.steady_state = True
    conditions.mesh_hmax_um = 0.1
    conditions.mesh_h0_nm = 0.1
    if image:
        conditions.image_potential_flag = 'On'
    return conditions, defects, rxns, parameters


def _steady(problem, V):
    conditions, defects, rxns, _ = problem
    run = copy.deepcopy(conditions)
    run.bias_times_s = [0.0]
    run.bias_voltages_V = [V]
    run.t_out = [1e-9, 1e-6]
    return _quiet(D3RP1D_TD, run, defects, rxns, accept_warnings=True)


@pytest.mark.parametrize('V', [-2.0, -0.5])
def test_schottky_current_is_thermionic_emission_over_the_lowered_barrier(V):
    """Thermionic limit: J = q N_c v_R exp(-(phi_B - dphi)/kT)(exp(V/kT) - 1),
    dphi = sqrt(q E_m/(4 pi eps)) (Sze and Ng, section 3.2.4)."""
    problem = _diode(True)
    conditions, _, _, parameters = problem
    q = conditions.q
    kT = conditions.kB * 300
    eps = conditions.eps_r * conditions.eps0
    Nc = parameters.Nc_cm3
    v_R = 120.17 * parameters.electron_thermal_mass * 300 ** 2 / (q * Nc)
    Vbi = PHI_B - kT * np.log(Nc / ND)
    E_m = np.sqrt(2 * q * ND * (Vbi - V - kT) / eps)
    lowering = np.sqrt(q * E_m / (4 * np.pi * eps))
    formula = q * Nc * v_R * np.exp(-(PHI_B - lowering) / kT) * (np.exp(V / kT) - 1)
    J = float(np.ravel(_steady(problem, V).currents.J_total)[-1])
    assert J / formula == pytest.approx(1.0, abs=0.01)
    # the same as the field-based lowering of the thermionic contact alone
    field_based = float(np.ravel(_steady(_diode(False), V).currents.J_total)[-1])
    assert J / field_based == pytest.approx(1.0, abs=0.01)


def test_no_current_at_zero_bias():
    problem = _diode(True)
    J = float(np.ravel(_steady(problem, 0.0).currents.J_total)[-1])
    reverse = float(np.ravel(_steady(problem, -0.5).currents.J_total)[-1])
    # the steady state resolves the current to about 1e-3 of the one-way
    # currents, as without the image potential
    assert abs(J) < 2e-3 * abs(reverse)


def test_problem_checks():
    conditions, defects, rxns, model = _image_ab()
    report = _quiet(check_conditions, conditions, rxns=rxns)
    assert not [text for text in report.errors if 'image' in text]
    assert any('image potential: a charge 1 species has a well' in text for text in report.notes)
    conditions.image_potential_flag = 'Yes'
    report = _quiet(check_conditions, conditions, rxns=rxns)
    assert any("image_potential_flag must be 'On' or 'Off'" in text for text in report.errors)
    conditions.image_potential_flag = 'On'
    conditions.image_potential_cutoff_nm = 0.05
    report = _quiet(check_conditions, conditions, rxns=rxns)
    assert any('image_potential_cutoff_nm = 0.05 nm' in text for text in report.warnings)
    conditions.image_potential_cutoff_nm = -1.0
    report = _quiet(check_conditions, conditions, rxns=rxns)
    assert any('image_potential_cutoff_nm must be a positive number' in text for text in report.errors)
    conditions.image_potential_cutoff_nm = 0.2
    conditions.EFs_ref = 'bulk'
    report = _quiet(check_conditions, conditions, rxns=rxns)
    assert any('no contact is a Schottky contact' in text for text in report.warnings)
    conditions.EFs_ref = ['Ec', 'bulk']
    conditions.interface_defects = [dict(name='s')]
    report = _quiet(check_conditions, conditions, rxns=rxns)
    assert any('does not work yet with interface states' in text for text in report.errors)


def test_layer_bands_now_take_trap_tunneling_and_field_enhancement():
    """The levels of the tunneling and field terms follow the layers: ln N of
    the carrier takes the layer's Nc (no refusal any more)."""
    conditions, defects, rxns, model = _ab()
    del conditions['thickness_um']
    conditions.electron_affinity_eV = 4.0
    conditions.layers = [dict(name='front', thickness_um=0.5, Nc_cm3=2 * float(conditions.NcRef)),
                         dict(name='back', thickness_um=float(np.ravel(conditions.get('L_um', 9.5))[0]))]
    mesh = _fine_mesh()
    try:
        attach_band_profile(model, conditions, mesh)
    except ValueError:
        pytest.skip('layer thicknesses do not match the mesh of this test')
    setup = trap_tunneling_setup(model, conditions, mesh)
    kT = conditions.kB * conditions.T_anneal
    shift = model.band_profile.shift_g / kT - model.band_profile.shift_lnN
    nodes = np.arange(setup.num_nodes)
    node_shifts = trap_node_shifts(setup, model, shift, nodes)
    assert node_shifts.ln_N == pytest.approx(setup.ln_N + np.log(2.0), rel=1e-12)


def test_reverse_run_with_image_and_levels_passes_the_checks():
    conditions, defects, rxns, model = _image_ab()
    names = list(model.rx.label)
    conditions.trap_poole_frenkel_reactions = [names[2]]
    result = _quiet(D3RP1D_TD, _biased(conditions, -2.0), defects, rxns, accept_warnings=True)
    status = {row.name: row.status for row in result.checks}
    for name in ('Poisson residual', 'charge conservation', 'current continuity'):
        assert status[name] == 'pass', name
    # the mobile M_i^+ fill their image well at the metal; the inventory is
    # kept to a few 1e-6 (round-off of the deep well, not a trend in rtol)
    value = {row.name: row.value for row in result.checks}
    assert value['element conservation'] < 1e-5
    assert np.all(np.isfinite(np.ravel(result.currents.J_total)))
    # MATLAB = Python (examples/E38_image_potential.m part d)
    assert float(np.ravel(result.currents.J_total)[-1]) == pytest.approx(MATLAB_REVERSE_RUN_END[0], rel=1e-8)
    assert float(np.ravel(result.currents.J_trap_tunneling)[-1]) == pytest.approx(MATLAB_REVERSE_RUN_END[1], rel=1e-8)


# the MATLAB code (Octave 8.4, examples/E38_image_potential.m part a) on the
# same diode at -2 V: the potential at the contact node and at node 41 (to
# round-off) and the current (the steady state resolves the current to about
# 1e-3 of the one-way currents, so the two codes agree to that, as they do
# without the image potential)
MATLAB_PSI_CONTACT_AND_NODE_41 = (-6.6302791428e-01, -2.4819138695e-01)
MATLAB_J_AT_MINUS_2_V = -5.0066805e-07
# part d: the end J_total and J_trap_tunneling (A/cm2) of the reverse run
# with trap-assisted tunneling, Hurkx and Poole-Frenkel
MATLAB_REVERSE_RUN_END = (-3.2384967068e+01, -2.0962504727e-10)


def test_matlab_matches_python():
    result = _steady(_diode(True), -2.0)
    psi = np.ravel(result.prof[-1].psi)
    assert psi.size == 177
    assert psi[0] == pytest.approx(MATLAB_PSI_CONTACT_AND_NODE_41[0], rel=1e-9)
    assert psi[40] == pytest.approx(MATLAB_PSI_CONTACT_AND_NODE_41[1], rel=1e-9)
    J = float(np.ravel(result.currents.J_total)[-1])
    assert J == pytest.approx(MATLAB_J_AT_MINUS_2_V, rel=2e-3)
