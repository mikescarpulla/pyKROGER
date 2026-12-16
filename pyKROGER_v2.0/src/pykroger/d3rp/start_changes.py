"""Changes to the start of a problem stage (stage.add_at_start; MATLAB
D3RP_start_changes.m).

A stage after the first may change the last profile of the stage before it
before it starts from it.  stage.add_at_start holds, all optional:

  species, concentrations_cm3   one concentration (cm^-3) per species, added
                                between x_from_um and x_to_um (as before)
  profile_x_um, profile_values  a depth shape for the added concentrations:
                                each species gets concentrations_cm3 times the
                                shape, linear between the table points and 0
                                outside them, still only between x_from_um and
                                x_to_um (off without them: the same everywhere)
  average_species,              species set to their own average over
  average_x_from_um,            average_x_from_um .. average_x_to_um (the
  average_x_to_um               trapezoid integral over the nodes there divided
                                by the length they span), done before the
                                additions (off without them)
  solve_poisson                 true: the potential is solved again for the
                                changed concentrations with the potential of
                                both faces kept, so the stage starts with
                                Gauss's law met at every interior node (the
                                discretization of the solver and of its
                                checker; default false)

A carrier held at its contact value (infinite surface velocity, not a
thermionic contact) keeps its value at that face node when added to or
averaged.  The derived fields of the changed profile other than C, psi, EC
and EV are not recomputed (a stage starts from C and psi only).
"""
import numpy as np
from scipy.linalg import solve_banded

from ..kinetics.species import kinetic_species
from ..struct import Struct
from .layers import layer_nodes, layers
from .geometry import surface_carrier_velocity
from .thermionic_contact import thermionic_contact_carriers

FIELDS = ('species', 'concentrations_cm3', 'x_from_um', 'x_to_um', 'profile_x_um', 'profile_values', 'average_species',
          'average_x_from_um', 'average_x_to_um', 'solve_poisson')


def _names(value):
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return list(value)


def _number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return np.nan
    return number


def has_profile(additions):
    return 'profile_x_um' in additions or 'profile_values' in additions


def has_average(additions):
    return len(_names(additions.get('average_species', None))) > 0


def additions_problems(additions, known, thickness):
    """Error texts for the fields of add_at_start (known: the species names)."""
    problems = []
    unknown = [field for field in additions if field not in FIELDS]
    if unknown:
        problems.append(f'add_at_start has unknown fields {", ".join(unknown)} (fields: {", ".join(FIELDS)})')
    species = _names(additions.get('species', None))
    if not species and not has_average(additions):
        problems.append('add_at_start changes nothing: give species and concentrations_cm3, or average_species')
    if species:
        x_from = _number(additions.get('x_from_um', None))
        x_to = _number(additions.get('x_to_um', None))
        inside = np.isfinite(x_from) and np.isfinite(x_to) and (0 <= x_from <= x_to <= thickness * (1 + 1e-9)
                                                                 if np.isfinite(thickness) else x_from <= x_to)
        if not inside:
            problems.append(f'add_at_start x_from_um .. x_to_um ({x_from:g} .. {x_to:g} um) is not inside the device '
                            f'(0 .. {thickness:g} um) or is reversed')
    if has_profile(additions):
        x = np.atleast_1d(np.asarray(additions.get('profile_x_um', []), dtype=float)).ravel()
        values = np.atleast_1d(np.asarray(additions.get('profile_values', []), dtype=float)).ravel()
        good = (x.size >= 2 and x.size == values.size and np.all(np.isfinite(x)) and np.all(np.diff(x) > 0)
                and np.all(np.isfinite(values)) and np.all(values >= 0))
        if not good:
            problems.append('add_at_start.profile_x_um and profile_values must be two or more points of equal number, '
                            'x increasing, values finite and >= 0')
        if not species:
            problems.append('add_at_start.profile_x_um needs species and concentrations_cm3 to shape')
    average = _names(additions.get('average_species', None))
    for name in average:
        if name not in known:
            problems.append(f'add_at_start average species {name} is not a species of the defect database or a carrier')
    if average:
        x_from = _number(additions.get('average_x_from_um', None))
        x_to = _number(additions.get('average_x_to_um', None))
        inside = np.isfinite(x_from) and np.isfinite(x_to) and (0 <= x_from < x_to <= thickness * (1 + 1e-9)
                                                                 if np.isfinite(thickness) else x_from < x_to)
        if not inside:
            problems.append(f'add_at_start average_x_from_um .. average_x_to_um ({x_from:g} .. {x_to:g} um) is not '
                            f'inside the device (0 .. {thickness:g} um) or is empty')
    elif 'average_x_from_um' in additions or 'average_x_to_um' in additions:
        problems.append('add_at_start.average_x_from_um needs average_species')
    solve = additions.get('solve_poisson', False)
    if not isinstance(solve, (bool, np.bool_)):
        problems.append('add_at_start.solve_poisson must be true or false')
    return problems


def _held_nodes(name, conditions, J):
    """Nodes where a carrier keeps its contact value (a Dirichlet face)."""
    held = np.zeros(J, dtype=bool)
    carriers = list(conditions.carrier_names)
    if name not in carriers:
        return held
    k = carriers.index(name)
    velocity_left = surface_carrier_velocity(conditions, 'left', len(carriers))
    velocity_right = surface_carrier_velocity(conditions, 'right', len(carriers))
    if np.isinf(velocity_left[k]) and not thermionic_contact_carriers(conditions, 'left')[k]:
        held[0] = True
    if np.isinf(velocity_right[k]) and not thermionic_contact_carriers(conditions, 'right')[k]:
        held[-1] = True
    return held


def shape_at(additions, x_um):
    """The depth shape of the additions at x_um (1 without a profile)."""
    if not has_profile(additions):
        return np.ones(np.size(x_um))
    table_x = np.asarray(additions.profile_x_um, dtype=float).ravel()
    values = np.asarray(additions.profile_values, dtype=float).ravel()
    return np.interp(x_um, table_x, values, left=0.0, right=0.0)


def solve_poisson_kept_faces(x_cm, C, psi_old, charges, conditions, sheet=None):
    """psi (V) meeting Gauss's law at every interior node for the fixed
    concentrations C (J x Ns, species charges `charges`), the layers' fixed
    charge and the interface sheet charge `sheet` (e cm^-2 per node), with
    psi at both faces kept: the discretization of D3RP_assemble and of the
    solution checker."""
    kT = conditions.kB * conditions.T_anneal
    eps_kT = conditions.eps_r * conditions.eps0 * kT
    e = conditions.q
    J = x_cm.size
    h = np.diff(x_cm)
    volume = np.zeros(J)
    volume[:-1] += h / 2
    volume[1:] += h / 2
    rho = C @ charges
    layer_info = layers(conditions)
    if layer_info is not None:
        rho = rho + layer_nodes(layer_info, x_cm).fixed_charge
    source = e * volume * rho
    if sheet is not None:
        source = source + e * sheet
    phi_old = np.asarray(psi_old, dtype=float) / kT
    # rows: eps_kT [(phi_j - phi_{j-1})/h_{j-1} - (phi_{j+1} - phi_j)/h_j] = source_j
    bands = np.zeros((3, J))
    rhs = np.zeros(J)
    bands[1, 0] = 1.0
    rhs[0] = phi_old[0]
    bands[1, -1] = 1.0
    rhs[-1] = phi_old[-1]
    j = np.arange(1, J - 1)
    bands[1, j] = eps_kT * (1 / h[j - 1] + 1 / h[j])
    bands[0, j + 1] = -eps_kT / h[j]
    bands[2, j - 1] = -eps_kT / h[j - 1]
    rhs[j] = source[j]
    return solve_banded((1, 1), bands, rhs) * kT


def _sheet(start, J, e):
    sheet = np.zeros(J)
    states = start.get('interface_states', None)
    if states is None:
        return sheet
    charge = np.atleast_2d(np.asarray(states.charge_C_cm2, dtype=float))
    for entry, node in enumerate(np.atleast_1d(np.asarray(states.node, dtype=int)).ravel()):
        sheet[node] += charge[entry, -1] / e
    return sheet


def change_start(start, additions, conditions, defects):
    """The start of a stage: the last profile of `start` changed by
    `additions` (stage.add_at_start), for a stage with `conditions`."""
    additions = Struct(additions)
    P = Struct(start.prof[-1])
    C = np.array(P.C, dtype=float)
    x = np.asarray(P.x_um, dtype=float).ravel()
    names = list(start.names)
    J = x.size
    for name in _names(additions.get('average_species', None)):
        if name not in names:
            raise ValueError(f'run_problem: add_at_start average species {name} is not simulated')
        a, b = float(additions.average_x_from_um), float(additions.average_x_to_um)
        within = (x >= a - 1e-9) & (x <= b + 1e-9)
        if np.count_nonzero(within) < 2:
            raise ValueError(f'run_problem: add_at_start average range {a:g} .. {b:g} um holds fewer than 2 nodes')
        column = C[:, names.index(name)]
        average = np.trapezoid(column[within], x[within]) / (x[within][-1] - x[within][0])
        nodes = within & ~_held_nodes(name, conditions, J)
        column[nodes] = average
        print(f'Set {name} to its average {average:.4e} cm^-3 at {int(nodes.sum())} nodes (x = {a:g} to {b:g} um)')
    species = _names(additions.get('species', None))
    amounts = np.atleast_1d(np.asarray(additions.get('concentrations_cm3', []), dtype=float))
    if amounts.size != len(species):
        raise ValueError('run_problem: add_at_start needs one concentration per species')
    if species:
        inside = (x >= additions.x_from_um - 1e-9) & (x <= additions.x_to_um + 1e-9)
        shape = shape_at(additions, x)
        for name, amount in zip(species, amounts):
            if name not in names:
                raise ValueError(f'run_problem: add_at_start species {name} is not simulated')
            nodes = inside & ~_held_nodes(name, conditions, J)
            C[nodes, names.index(name)] += amount * shape[nodes]
            how = ' times the profile' if has_profile(additions) else ''
            print(f'Added {amount:.3e} cm^-3{how} of {name} at {int(nodes.sum())} nodes (x = {additions.x_from_um:g} '
                  f'to {additions.x_to_um:g} um)')
    P.C = C
    if bool(additions.get('solve_poisson', False)):
        sp = kinetic_species(defects, conditions, conditions.T_anneal, True)
        charge_of = dict(zip(list(sp.names), np.asarray(sp.q, dtype=float)))
        missing = [name for name in names if name not in charge_of]
        if missing:
            raise ValueError(f'run_problem: add_at_start.solve_poisson: no charge for {", ".join(missing)}')
        charges = np.array([charge_of[name] for name in names])
        psi_old = np.asarray(P.psi, dtype=float).ravel()
        psi = solve_poisson_kept_faces(x * 1e-4, C, psi_old, charges, conditions, _sheet(start, J, conditions.q))
        shift = psi - psi_old
        P.psi = psi
        if 'EC' in P:
            P.EC = np.asarray(P.EC, dtype=float) - shift
        if 'EV' in P:
            P.EV = np.asarray(P.EV, dtype=float) - shift
        print(f'Potential solved again for the changed concentrations (faces kept): moved by up to '
              f'{float(np.max(np.abs(shift))):.3g} V')
    start = Struct(start)
    start.prof = list(start.prof[:-1]) + [P]
    return start
