"""Post-run solution checker of D3RP1D and D3RP1D_TD.

MATLAB: D3RP/D3RP_solution_check.m, D3RP_solution_check_run.m,
D3RP_solution_check_tolerances.m.

Every run of D3RP1D and D3RP1D_TD ends with these checks.  They are stored in
the result as result.checks, a pass/fail table (a list of Structs, one per
check, with name, status, value, tolerance and detail; status is 'pass',
'fail', 'info' or 'not checked'), and printed as a summary.  A failed check
is printed as a warning; the run is never stopped and never silent.

check_solution(result, conditions, defects, rxns) re-checks a saved result
(it rebuilds the model and the contact conditions from the inputs).

The checks (tolerances in SOLUTION_CHECK_TOLERANCES, the one place where they
are set):
Poisson residual       of the interior nodes, recomputed from psi and the
                       concentrations, scaled as the solver scales it
                       (units of kBT/q), largest over the output times
charge balance         |Q_total| (Q_bulk + both surface charges) / the
                       charge e*integral(|rho|), but at least the sheet
                       charge eps*kBT/(q*thickness); the sheet charge of
                       interface states inside the wafer counts in Q_bulk
                       and in the Poisson residual of its node
element conservation   the change of each element in the interior nodes
                       against the particles carried through the first and
                       last face (sources, reactions and contacts included)
                       and those made inside by conditions.defect_generation
                       (currents.generated); relative to the content
                       (its gross content: every species with |dm|, so
                       that a Frenkel pair's cancelling interstitial and
                       vacancy do not make the scale near zero)
charge conservation    the same with the charges q_i (it holds with
                       generation, reactions and recombination; the tunneled
                       electrons count as carried through the first face;
                       the charge of interface states inside the wafer is
                       part of the content); relative to the larger of the
                       charge content and the one-way charge carried through
                       the two faces so far (currents.gross_current_left/
                       right), since the net transfers are known only to
                       round-off of that
current continuity     largest spread of the total current between the faces
                       of every accepted step, relative to the largest
                       one-way current, but at least the displacement
                       current that the Newton tolerance on the potential
                       allows in the step (currents.continuity_error)
face current gap       info: |J_total(first face) - J_total(last face)| at
                       the end (A/cm2), the smallest current the run resolves
external circuit       source voltage = device voltage + J*R_s*area at every
                       step (R_s in ohm, area in cm2; d3rp.series_resistance),
                       with J the total current through the first face (the
                       current of the solver's circuit row); relative to the
                       larger of max(|V_applied|, kBT/q) and R_s*area times
                       the one-way current at the first face
device area            info: the device area (cm2); says so when the problem
                       gives none and 1 cm2 is used
tunneling: coupled vs post-processed
                       with conditions.schottky_tunneling_feedback: the
                       tunneling current of the solver against the
                       post-processed one (schottky_leakage.J_tunnel) at the
                       output times of low injection (backflow below 1% of
                       the forward part); relative difference
contact conditions     Dirichlet species at their surface values and psi
                       pinned at the faces at the output times after the
                       start (ln c and kBT units); with an
                       interfacial layer at the left contact psi_0 is free
                       and the surface values follow it; with dipole sheet
                       species (conditions.interfaces) psi_0 is the contact
                       value plus their potential step and the surface
                       values follow it
concentrations         every concentration and potential finite, >= 0
site occupancy         the fraction of each site type that is occupied <= 1
detailed balance       largest |forward - backward| / (forward + backward)
                       rate at the last output time: judged when
                       conditions.expect_equilibrium is true (an equilibrium
                       stage), otherwise reported as info
quasi-Fermi levels     the stored quasi-Fermi levels against those recomputed
                       from the concentrations (eV)
output times           every output time reached
step rejections, Newton failures, positivity retries
                       per accepted step
"""

import numpy as np

from ..carriers import carrier_degeneracy
from ..kinetics.network import kinetic_reaction_rates
from ..struct import Struct
from .layer_bands import face_permittivity, node_carrier_energies, node_lnN, node_shift
from .layers import layer_nodes, layers
from .series_resistance import DEVICE_AREA_MISSING, checked_series_resistance_ohm_cm2, device_area

# the tolerances of the checks, in one place (documented above and in README_D3RP)
SOLUTION_CHECK_TOLERANCES = Struct(
    poisson_residual_kT=1e-6,         # scaled Poisson residual, units of kBT/q
    charge_balance=1e-6,              # |Q_total| / (e * integral |rho| dx)
    element_conservation=1e-6,        # relative to the element's content
    charge_conservation=1e-6,         # relative to the charge e * integral sum |q_i| c_i dx
    conservation_floor_cm2=1.0,       # contents and transfers below this are 0 up to round-off
    current_continuity=1e-6,          # relative spread of the total current between faces
    external_circuit=1e-6,            # relative to max(|V_applied|, kBT/q)
    tunneling_coupled_vs_post=0.05,   # coupled against post-processed tunneling current at low injection
    tunneling_low_injection=0.01,     # backflow below this fraction of the forward tunneling current
    contact_conditions=1e-6,          # ln c and psi/kBT at the faces
    site_occupancy=1.0,               # largest occupied fraction of a site type
    detailed_balance=1e-3,            # |forward - backward| / (forward + backward)
    detailed_balance_rate_floor=1e-12,  # rates below this fraction of the largest are left out
    quasi_fermi_levels_eV=1e-9,       # stored against recomputed quasi-Fermi levels
    rejected_steps_per_step=0.5,      # rejected steps per accepted step
    newton_failures_per_step=0.2,     # Newton failures per accepted step
    positivity_retries_per_step=0.2,  # positivity retries per accepted step
)


def _row(name, status, value=np.nan, tolerance=np.nan, detail=''):
    return Struct(name=name, status=status, value=float(value), tolerance=float(tolerance), detail=detail)


def _judge(name, value, tolerance, detail=''):
    status = 'pass' if np.isfinite(value) and value <= tolerance else 'fail'
    return _row(name, status, value, tolerance, detail)


def _volumes(x):
    hh = np.diff(x)
    volume = np.zeros(x.size)
    volume[:-1] += hh / 2
    volume[1:] += hh / 2
    return hh, volume


def _profiles(result):
    """Output times whose profile is stored (index k, profile, x in cm)."""
    out = []
    for k, P in enumerate(result.prof):
        if P is None:
            continue
        out.append((k, P, np.asarray(P.x_um, dtype=float).ravel() * 1e-4))
    return out


def _fixed_charge(conditions, x):
    layer_info = layers(conditions)
    if layer_info is None:
        return np.zeros(x.size)
    return layer_nodes(layer_info, x).fixed_charge


def _interface_sheet(result, k, J, e):
    """Sheet charge (units of e per cm^2) of the interface states at every node
    at output k (conditions.interface_defects), zeros without them."""
    sheet = np.zeros(J)
    states = result.get('interface_states', None)
    if states is None:
        return sheet
    charge = np.atleast_2d(np.asarray(states.charge_C_cm2, dtype=float))
    for entry, node in enumerate(np.atleast_1d(np.asarray(states.node, dtype=int)).ravel()):
        sheet[node] += charge[entry, k] / e
    return sheet


def _check_poisson(result, model, conditions, tolerances):
    kT = conditions.kB * conditions.T_anneal
    e = conditions.q
    worst = 0.0
    balance = 0.0
    for k, P, x in _profiles(result):
        if x.size < 3:
            continue
        hh, volume = _volumes(x)
        eps_kT = face_permittivity(model, conditions, x.size - 1) * conditions.eps0 * kT
        phi = np.asarray(P.psi, dtype=float).ravel() / kT
        c = np.asarray(P.C, dtype=float).T
        rho = model.q @ c + _fixed_charge(conditions, x)
        dphi = np.diff(phi)
        residual = np.zeros(x.size)
        residual[:-1] -= eps_kT * dphi / hh
        residual[1:] += eps_kT * dphi / hh
        residual -= e * volume * rho
        residual -= e * _interface_sheet(result, k, x.size, e)
        scale = np.append(eps_kT / hh, 0) + np.insert(eps_kT / hh, 0, 0)
        worst = max(worst, float(np.max(np.abs(residual[1:-1] / scale[1:-1]))))
        # the scale: the charge in the wafer, but at least the sheet charge
        # that changes the potential by kBT/q across the wafer, so that a
        # nearly neutral wafer does not divide round-off by round-off
        charge_scale = max(e * np.sum(np.abs(rho) * volume), float(np.min(eps_kT)) / (x[-1] - x[0]))
        if 'Q_total' in result:
            balance = max(balance, abs(float(np.ravel(result.Q_total)[k])) / charge_scale)
    return [_judge('Poisson residual', worst, tolerances.poisson_residual_kT, 'interior nodes, units of kBT/q'),
            _judge('charge balance', balance, tolerances.charge_balance, '|Q_total| / max(e*integral |rho| dx, eps*kBT/(q*L))')]


def _transfer_at(currents, t):
    """Particles carried through the first and last face up to time t (Ns each), or None."""
    times = np.asarray(currents.t, dtype=float).ravel()
    if times.size == 0:
        return None
    k = int(np.argmin(np.abs(times - t)))
    if abs(times[k] - t) > 1e-9 * max(abs(t), 1e-30):
        return None
    if 'generated' in currents:
        # the defects made inside (d3rp.defect_generation) count as carried in
        return (np.asarray(currents.transferred_left)[k] + np.asarray(currents.generated)[k],
                np.asarray(currents.transferred_right)[k])
    return np.asarray(currents.transferred_left)[k], np.asarray(currents.transferred_right)[k]


def _gross_transfer(currents, e):
    """Function of t: the one-way charge (in units of e, cm^-2) carried
    through the first and last face up to t, integrated step by step from
    currents.gross_current_left/right; 0 when the run has no such record."""
    if 'gross_current_left' not in currents:
        return lambda t: 0.0
    times = np.asarray(currents.t, dtype=float).ravel()
    gross = (np.abs(np.asarray(currents.gross_current_left, dtype=float).ravel())
             + np.abs(np.asarray(currents.gross_current_right, dtype=float).ravel())) / e
    steps = np.diff(np.concatenate([[0.0], times]))
    total = np.cumsum(steps * gross)

    def at(t):
        k = int(np.argmin(np.abs(times - t)))
        return float(total[k])
    return at


def _check_conservation(result, model, conditions, defects, tolerances):
    names = ('element conservation', 'charge conservation')
    changed_mesh = np.sum(np.asarray(result.get('nodes_inserted', 0))) + np.sum(np.asarray(result.get('nodes_removed', 0)))
    if changed_mesh > 0:
        return [_row(name, 'not checked', detail='the mesh changed (surface growth)') for name in names]
    if 'precips_index' in model:
        return [_row(name, 'not checked', detail='precipitates') for name in names]
    currents = result.get('currents', None)
    profiles = _profiles(result)
    if currents is None or len(profiles) < 2:
        return [_row(name, 'not checked', detail='no accepted steps') for name in names]
    k0, P0, x0 = profiles[0]
    _, volume0 = _volumes(x0)
    c0 = np.asarray(P0.C, dtype=float).T
    interior = slice(1, x0.size - 1)
    dm = np.asarray(model.dm, dtype=float)
    q = np.asarray(model.q, dtype=float)
    content0 = (dm.T @ c0[:, interior]) @ volume0[interior]
    # the gross content: every species counted with |dm| (an element whose
    # species cancel, as a Frenkel pair's interstitial and vacancy, has a
    # net content near zero, so the error is judged against this)
    gross0 = (np.abs(dm).T @ c0[:, interior]) @ volume0[interior]
    e = conditions.q
    charge0 = q @ c0[:, interior] @ volume0[interior] + np.sum(_interface_sheet(result, k0, x0.size, e)[interior])
    charge_scale = np.abs(q) @ c0[:, interior] @ volume0[interior]
    element_error = 0.0
    worst_element = ''
    charge_error = 0.0
    checked = 0
    gross_charge = _gross_transfer(currents, e)
    for k, P, x in profiles[1:]:
        transfer = _transfer_at(currents, float(np.ravel(result.t)[k]))
        if transfer is None or x.size != x0.size:
            continue
        checked += 1
        _, volume = _volumes(x)
        c = np.asarray(P.C, dtype=float).T
        net_in = transfer[0] - transfer[1]
        content = (dm.T @ c[:, interior]) @ volume[interior]
        gross = (np.abs(dm).T @ c[:, interior]) @ volume[interior]
        largest = np.maximum(np.maximum(np.maximum(gross0, gross), np.abs(content0)), np.abs(dm.T @ net_in))
        largest = np.maximum(largest, np.abs(content))
        relative = np.abs(content - content0 - dm.T @ net_in) / np.maximum(largest, 1e-300)
        relative[largest < tolerances.conservation_floor_cm2] = 0
        if relative.size and np.max(relative) > element_error:
            element_error = float(np.max(relative))
            worst_element = str(list(defects.element_names)[int(np.argmax(relative))])
        charge = q @ c[:, interior] @ volume[interior] + np.sum(_interface_sheet(result, k, x.size, e)[interior])
        charge_scale = max(charge_scale, np.abs(q) @ c[:, interior] @ volume[interior])
        # the one-way charge carried through the faces so far: the net
        # transfers are known only to round-off of it
        roundoff_scale = gross_charge(float(np.ravel(result.t)[k]))
        charge_error = max(charge_error, abs(charge - charge0 - q @ net_in) / max(charge_scale, roundoff_scale, 1e-300))
    if checked == 0:
        return [_row(name, 'not checked', detail='no step at the output times') for name in names]
    detail = f'worst: {worst_element}' if worst_element else 'interior nodes'
    return [_judge(names[0], element_error, tolerances.element_conservation, detail),
            _judge(names[1], charge_error, tolerances.charge_conservation, 'interior nodes')]


def _check_currents(result, conditions, tolerances):
    currents = result.get('currents', None)
    rows = []
    if currents is None or np.asarray(currents.t).size == 0:
        rows.append(_row('current continuity', 'not checked', detail='no accepted steps'))
    else:
        rows.append(_judge('current continuity', float(np.max(np.asarray(currents.continuity_error))),
                           tolerances.current_continuity, 'spread of the total current between faces / one-way current'))
        J_left = float(np.sum(np.asarray(currents.J_species_left)[-1]) + np.ravel(currents.J_displacement_left)[-1])
        if 'J_tunneling_left' in currents:
            J_left += float(np.ravel(currents.J_tunneling_left)[-1])
        if 'J_trap_tunneling_left' in currents:
            J_left += float(np.ravel(currents.J_trap_tunneling_left)[-1])
        J_right = float(np.sum(np.asarray(currents.J_species_right)[-1]) + np.ravel(currents.J_displacement_right)[-1])
        if 'J_tunneling_right' in currents:
            J_right += float(np.ravel(currents.J_tunneling_right)[-1])
        if 'J_trap_tunneling_right' in currents:
            J_right += float(np.ravel(currents.J_trap_tunneling_right)[-1])
        rows.append(_row('face current gap', 'info', abs(J_left - J_right), np.nan,
                         f'A/cm2 at the end, first face {J_left:.3g}, last face {J_right:.3g}; '
                         'smaller currents are not resolved'))
    V = np.asarray(currents.V_applied, dtype=float).ravel() if currents is not None else np.zeros(0)
    has_bias = V.size > 0 and np.any(np.isfinite(V))
    if not has_bias:
        rows.append(_row('external circuit', 'not checked', detail='no applied bias'))
        return rows
    kT_q = conditions.kB * conditions.T_anneal
    resistance = checked_series_resistance_ohm_cm2(conditions)
    known = np.isfinite(V)
    device = np.asarray(currents.V_device, dtype=float).ravel()[known]
    # the current of the circuit row: the total current through the first
    # face (the mean over the faces carries the round-off of the large
    # one-way currents at a heavily doped contact)
    current = _first_face_current(currents)[known]
    residual = np.abs(V[known] - device - resistance * current)
    scale = np.maximum(max(float(np.max(np.abs(V[known]))), kT_q), resistance * _gross_left(currents)[known])
    rows.append(_judge('external circuit', float(np.max(residual / scale)), tolerances.external_circuit,
                       'V_applied = V_device + J*R_s*area, J through the first face'))
    area, given = device_area(conditions)
    rows.append(_row('device area', 'info', area, np.nan, 'cm2, from the problem' if given else DEVICE_AREA_MISSING))
    return rows


def _first_face_current(currents):
    """Total current through the first face at every step (A/cm2)."""
    J = np.sum(np.asarray(currents.J_species_left, dtype=float), axis=1) + \
        np.asarray(currents.J_displacement_left, dtype=float).ravel()
    for field in ('J_tunneling_left', 'J_trap_tunneling_left'):
        if field in currents:
            J = J + np.asarray(currents[field], dtype=float).ravel()
    return J


def _gross_left(currents):
    """One-way current scale at the first face per step (A/cm2), 0 without a record."""
    if 'gross_current_left' not in currents:
        return np.zeros(np.asarray(currents.t).size)
    return np.abs(np.asarray(currents.gross_current_left, dtype=float).ravel())


def _check_tunneling(result, tolerances):
    """Tunneling feedback (conditions.schottky_tunneling_feedback): the
    coupled tunneling current against the post-processed one
    (result.schottky_leakage.J_tunnel) at the output times of low injection,
    where the backflow is below tunneling_low_injection of the forward part.
    With conditions.schottky_barriers: one row per barrier, against its entry
    of result.schottky_leakage_barriers."""
    currents = result.get('currents', None)
    if currents is None or 'J_tunneling' not in currents:
        return []
    step_t = np.asarray(currents.t, dtype=float).ravel()
    if 'tunneling_barriers' not in currents:
        name = 'tunneling: coupled vs post-processed'
        leakage = result.get('schottky_leakage', None)
        coupled = -np.asarray(currents.J_tunneling, dtype=float).ravel()
        forward = -np.asarray(currents.J_tunneling_forward, dtype=float).ravel()
        return [_compare_tunneling(name, step_t, coupled, forward, leakage, tolerances)]
    rows = []
    posts = {leak.name: leak for leak in result.get('schottky_leakage_barriers', [])}
    for k, barrier_name in enumerate(currents.tunneling_barriers):
        name = f'tunneling: coupled vs post-processed ({barrier_name})'
        coupled = np.asarray(currents.J_tunneling_from_metal, dtype=float)[:, k]
        forward = np.asarray(currents.J_tunneling_forward_from_metal, dtype=float)[:, k]
        rows.append(_compare_tunneling(name, step_t, coupled, forward, posts.get(barrier_name, None), tolerances))
    return rows


def _compare_tunneling(name, step_t, coupled, forward, leakage, tolerances):
    """One row of _check_tunneling: the coupled current from the metal
    (coupled, its forward part forward, per step) against the post-processed
    leakage.J_tunnel at the output times of low injection."""
    if leakage is None:
        return _row(name, 'not checked', detail='no post-processed Schottky leakage')
    worst = 0.0
    compared = 0
    for t_k, post in zip(np.asarray(leakage.t, dtype=float).ravel(), np.asarray(leakage.J_tunnel, dtype=float).ravel()):
        if t_k <= 0 or not np.isfinite(post) or post <= 0:
            continue
        k = int(np.argmin(np.abs(step_t - t_k)))
        if abs(step_t[k] - t_k) > 1e-9 * t_k or forward[k] <= 0:
            continue
        if abs(coupled[k] - forward[k]) > tolerances.tunneling_low_injection * forward[k]:
            continue
        compared += 1
        worst = max(worst, abs(coupled[k] - post) / post)
    if compared == 0:
        return _row(name, 'not checked', detail='no output time at low injection')
    return _judge(name, worst, tolerances.tunneling_coupled_vs_post,
                  f'largest relative difference over {compared} output times at low injection')


def _check_contacts(result, model, conditions, bcL, bcR, tolerances):
    kT = conditions.kB * conditions.T_anneal
    c_shift = conditions.solver.c_shift
    worst = 0.0
    symmetric = bool(result.get('symmetric', False))
    EF_free = bool(bcL.get('EF_free', False))
    # an interfacial layer at the left contact (conditions.interface_defects):
    # psi there is solved and the surface densities follow it
    states = result.get('interface_states', None)
    interfacial = states is not None and bool(states.get('has_interfacial_layer', False))
    # dipole sheet species (conditions.interfaces): psi at the first node
    # steps by their potential and the surface densities follow psi
    dipole = np.asarray(states.get('dipole_step_V', []), dtype=float).ravel() if states is not None else np.zeros(0)
    dipolar = (not interfacial) and dipole.size > 0 and bool(np.any(dipole != 0))
    # dipole sheet species at the right face: psi there steps below the
    # contact value by their potential, and the surface densities follow it
    dipole_right = (np.asarray(states.get('dipole_step_right_V', []), dtype=float).ravel() if states is not None
                    else np.zeros(0))
    vR = np.asarray(result.get('vR', np.zeros(len(result.prof))), dtype=float).ravel()
    for k, P, x in _profiles(result):
        # the first profile is the state the run starts from (a start of
        # another temperature keeps the contact values of its own run)
        if k == 0:
            continue
        c = np.asarray(P.C, dtype=float).T
        psi = np.asarray(P.psi, dtype=float).ravel()
        faces = [(bcL, 0, 0.0)]
        if not symmetric:
            step_right = dipole_right[k] / kT if k < dipole_right.size else 0.0
            faces.append((bcR, -1, vR[k] / kT + step_right))
        for bc, node, offset in faces:
            dirichlet = np.asarray(bc.type) == 1
            surface = np.asarray(bc.c, dtype=float)
            if (interfacial or dipolar) and node == 0:
                surface = surface * np.exp(-np.asarray(model.q, dtype=float) * (psi[0] / kT - bc.phi))
            if node == -1 and step_right != 0:
                surface = surface * np.exp(np.asarray(model.q, dtype=float) * step_right)
            if np.any(dirichlet):
                difference = np.log(c[dirichlet, node] + c_shift) - np.log(surface[dirichlet] + c_shift)
                worst = max(worst, float(np.max(np.abs(difference))))
            is_free = (EF_free or interfacial) and node == 0
            if dipolar and node == 0:
                offset = -dipole[k] / kT if k < dipole.size else 0.0
            if not is_free:
                worst = max(worst, abs(psi[node] / kT - (bc.phi - offset)))
    return [_judge('contact conditions', worst, tolerances.contact_conditions,
                   'Dirichlet species (ln c) and psi (kBT) at the faces')]


def _check_values(result, model, conditions, defects, tolerances):
    bad = 0
    occupancy = 0.0
    sites = np.asarray(conditions.get('num_sites', []), dtype=float).ravel()
    sites_used = np.atleast_2d(np.asarray(defects.get('cs_num_each_site', np.zeros((0, 0))), dtype=float))
    code = np.asarray(model.code, dtype=int)
    Ns_network = int(model.get('Ns_network', model.Ns))
    on_sites = np.flatnonzero((code >= 0) & (np.arange(model.Ns) < Ns_network))
    for k, P, x in _profiles(result):
        C = np.asarray(P.C, dtype=float)
        bad += int(np.sum(~np.isfinite(C)) + np.sum(C < 0) + np.sum(~np.isfinite(np.asarray(P.psi, dtype=float))))
        if sites.size and sites_used.size and on_sites.size:
            count = np.maximum(sites_used[code[on_sites]][:, :sites.size], 0)   # species x site types
            occupied = C[:, on_sites] @ count                                    # nodes x site types
            valid = sites > 0
            if np.any(valid):
                occupancy = max(occupancy, float(np.max(occupied[:, valid] / sites[valid])))
    rows = [_judge('concentrations', bad, 0, 'entries not finite or negative')]
    if sites.size and sites_used.size:
        rows.append(_judge('site occupancy', occupancy, tolerances.site_occupancy, 'largest occupied fraction of a site type'))
    else:
        rows.append(_row('site occupancy', 'not checked', detail='no site densities'))
    return rows


def _check_detailed_balance(result, model, conditions, tolerances):
    profiles = _profiles(result)
    if not profiles or model.get('rx', None) is None:
        return [_row('detailed balance', 'not checked', detail='no reactions')]
    _, P, x = profiles[-1]
    c = np.maximum(np.asarray(P.C, dtype=float).T, 0)
    lnc = np.log(np.maximum(c, 1e-300))
    icar = model.icar
    delta = carrier_degeneracy(lnc[icar] - node_lnN(model, icar), model.car_is_band, model.car_degen, conditions)[0]
    forward, backward = kinetic_reaction_rates(model.rx, c, lnc, delta)[:2]
    shift = node_shift(model, conditions.kB * conditions.T_anneal)
    if shift is not None:
        backward = backward * np.exp(model.rx.S.T @ shift)
    if forward.size == 0:
        return [_row('detailed balance', 'not checked', detail='no reactions')]
    interior = slice(1, x.size - 1) if x.size > 2 else slice(0, x.size)
    total = (forward + backward)[:, interior]
    net = np.abs(forward - backward)[:, interior]
    keep = total > tolerances.detailed_balance_rate_floor * np.max(total)
    value = float(np.max(net[keep] / total[keep])) if np.any(keep) else 0.0
    if conditions.get('expect_equilibrium', False):
        return [_judge('detailed balance', value, tolerances.detailed_balance, 'at the last output time')]
    return [_row('detailed balance', 'info', value, tolerances.detailed_balance,
                 'at the last output time; judged with expect_equilibrium')]


def _check_quasi_fermi_levels(result, model, conditions, tolerances):
    kT = conditions.kB * conditions.T_anneal
    icar = model.icar
    worst = 0.0
    for k, P, x in _profiles(result):
        c = np.asarray(P.C, dtype=float).T
        psi = np.asarray(P.psi, dtype=float).ravel()
        u = np.log(np.maximum(c[icar], 1e-300))
        xc = u - node_lnN(model, icar)
        delta = carrier_degeneracy(xc, model.car_is_band, model.car_degen, conditions)[0]
        levels = (node_carrier_energies(model) - psi[None, :]) + model.car_sgn[:, None] * (kT * (xc + delta))
        stored = np.asarray(P.EF_carriers, dtype=float).T
        worst = max(worst, float(np.max(np.abs(levels - stored))))
    return [_judge('quasi-Fermi levels', worst, tolerances.quasi_fermi_levels_eV, 'stored against recomputed (eV)')]


def _check_steps(result, conditions, tolerances):
    t_out = np.sort(np.atleast_1d(np.asarray(conditions.t_out, dtype=float)).ravel())
    t = np.asarray(result.t, dtype=float).ravel()
    reached = sum(1 for k, P in enumerate(result.prof) if P is not None and k > 0)
    missing = t_out.size - reached
    if t.size != t_out.size + 1 or not np.allclose(t[1:], t_out, rtol=1e-12, atol=0):
        missing = max(missing, 1)
    rows = [_judge('output times', missing, 0, f'{reached} of {t_out.size} reached')]
    steps = max(int(result.get('nsteps', 0)), 1)
    for name, field, limit in (('step rejections', 'nrejected', tolerances.rejected_steps_per_step),
                               ('Newton failures', 'nfailed', tolerances.newton_failures_per_step),
                               ('positivity retries', 'n_positivity_retries', tolerances.positivity_retries_per_step)):
        count = int(result.get(field, 0))
        rows.append(_judge(name, count / steps, limit, f'{count} in {steps} accepted steps'))
    return rows


def run_checks(result, model, conditions, defects, bcL, bcR, tolerances=None):
    """The checks of a finished run (D3RP1D, D3RP1D_TD): a list of rows."""
    if tolerances is None:
        tolerances = SOLUTION_CHECK_TOLERANCES
    rows = []
    rows += _check_poisson(result, model, conditions, tolerances)
    rows += _check_conservation(result, model, conditions, defects, tolerances)
    rows += _check_currents(result, conditions, tolerances)
    rows += _check_tunneling(result, tolerances)
    rows += _check_contacts(result, model, conditions, bcL, bcR, tolerances)
    rows += _check_values(result, model, conditions, defects, tolerances)
    rows += _check_detailed_balance(result, model, conditions, tolerances)
    rows += _check_quasi_fermi_levels(result, model, conditions, tolerances)
    rows += _check_steps(result, conditions, tolerances)
    return rows


def format_checks(rows):
    """The summary of a checks table: counts, then one line per check."""
    counts = {status: sum(1 for row in rows if row.status == status) for status in ('pass', 'fail', 'info', 'not checked')}
    lines = [f'Solution check: {counts["pass"]} passed, {counts["fail"]} failed, {counts["info"]} info, '
             f'{counts["not checked"]} not checked']
    for row in rows:
        value = '' if not np.isfinite(row.value) else f'{row.value:.3g}'
        tolerance = '' if not np.isfinite(row.tolerance) else f' (tolerance {row.tolerance:.3g})'
        mark = 'WARNING ' if row.status == 'fail' else ''
        lines.append(f'  {mark}{row.name:22s} {row.status:11s} {value}{tolerance}  {row.detail}'.rstrip())
    return '\n'.join(lines)


def store_checks(result, model, conditions, defects, bcL, bcR):
    """Runs the checks, stores them in result.checks and prints the summary."""
    rows = run_checks(result, model, conditions, defects, bcL, bcR)
    result.checks = rows
    print(format_checks(rows))
    return result


def check_solution(result, conditions, defects, rxns, precips=None, print_summary=True):
    """Re-checks a saved result of D3RP1D or D3RP1D_TD with the conditions,
    databases and precipitates it was run with: rebuilds the model and the
    contact conditions, runs the checks and returns the table (the result is
    not changed)."""
    from .geometry import mesh_from_nodes
    from .layer_bands import attach_band_profile, contact_surface_bc
    from .layer_databases import resolve_layer_databases
    from .run import build_model
    defects, rxns, layer_databases = resolve_layer_databases(conditions, defects, rxns)
    setup = build_model(conditions, defects, rxns, precips, layer_databases)
    model = setup.model
    E_ref = float(result.E_ref)
    layer_EF = result.get('layer_EF_bulk', None)
    EF_left = float(np.ravel(layer_EF)[0]) if layer_EF is not None else E_ref
    EF_right = float(np.ravel(layer_EF)[-1]) if layer_EF is not None else E_ref
    # position-dependent bands (d3rp.layer_bands) on the mesh of the last profile
    profiles = _profiles(result)
    if profiles:
        mesh = mesh_from_nodes(Struct(symmetric=bool(result.get('symmetric', False))), profiles[-1][2])
        attach_band_profile(model, conditions, mesh)
    bcL = contact_surface_bc(model, conditions, defects, 'left', E_ref, EF_left)
    bcR = bcL if result.get('symmetric', False) else contact_surface_bc(model, conditions, defects, 'right', E_ref, EF_right)
    rows = run_checks(result, model, conditions, defects, bcL, bcR)
    if print_summary:
        print(format_checks(rows))
    return rows
