"""Frozen processes: the slow processes held fixed during a run, so that the
solver can skip them (MATLAB: core/kinetic_reaction_kind.m,
core/kinetic_frozen_processes.m).

conditions.frozen_processes (off by default) holds any of
  defect_transport  True: no defect moves (D = 0 for every species that is
                    not an electronic carrier); carriers still drift and
                    diffuse.  The 1D problem becomes drift-diffusion-
                    reaction-Poisson (DDRP).
  charge_exchange   True: capture and emission at defects stop, so each
                    defect keeps the chargestate mix it starts with and acts
                    as fixed charge; band-to-band generation and
                    recombination go on.
  defect_reactions  True: reactions that change a defect's identity stop
                    (complexes forming or breaking up, Frenkel pairs,
                    relaxation); chargestates still follow capture and
                    emission.
  reactions         names (rxns.rxn_names) of single reactions to freeze
  species           names of single species held in place (no transport),
                    added to conditions.frozen_species_names
  reduced_solver    (default True) when no defect can move or react (every
                    defect frozen in place and in every reaction), solve
                    the electronic carriers and the potential only, with
                    the defects as fixed charge (drift-diffusion-Poisson,
                    DDP; d3rp.reduced_solver); False keeps every species in
                    the solve (to compare)

Every reaction has one kind (reaction_kind):
  'band'             only band carriers take part (radiative and Auger
                     recombination, interband transfer)
  'charge_exchange'  no defect takes part (self-trapping, polaron
                     recombination), or one defect becomes another
                     chargestate of the same defect (capture and emission)
  'defect_reaction'  everything else: a defect's identity changes
"""

import numpy as np

from ..struct import Struct

REACTION_KINDS = ('band', 'charge_exchange', 'defect_reaction')
FROZEN_PROCESS_SWITCHES = ('defect_transport', 'charge_exchange', 'defect_reactions')
FROZEN_PROCESS_LISTS = ('reactions', 'species')
FROZEN_PROCESS_OPTIONS = ('reduced_solver',)
FROZEN_PROCESS_FIELDS = FROZEN_PROCESS_SWITCHES + FROZEN_PROCESS_LISTS + FROZEN_PROCESS_OPTIONS
# switch -> the reaction kind it freezes
_FROZEN_KIND_OF_SWITCH = {'charge_exchange': 'charge_exchange', 'defect_reactions': 'defect_reaction'}


def reaction_kind(reactants, products, species):
    """The kind of the reaction with these reactant and product species
    indices (0-based) in the species Struct of kinetic_species: 'band',
    'charge_exchange' or 'defect_reaction' (see the module notes)."""
    reactants = np.asarray(reactants, dtype=int).ravel()
    products = np.asarray(products, dtype=int).ravel()
    is_carrier = np.asarray(species.carrier) >= 0
    is_band_species = np.zeros(is_carrier.size, dtype=bool)
    is_band_species[np.asarray(species.icar)[np.asarray(species.car_is_band, dtype=bool)]] = True
    everything = np.concatenate([reactants, products])
    if np.all(is_band_species[everything]):
        return 'band'
    defect_reactants = reactants[~is_carrier[reactants]]
    defect_products = products[~is_carrier[products]]
    if defect_reactants.size == 0 and defect_products.size == 0:
        return 'charge_exchange'
    if defect_reactants.size == 1 and defect_products.size == 1:
        if species.fam[defect_reactants[0]] == species.fam[defect_products[0]]:
            return 'charge_exchange'
    return 'defect_reaction'


def _names(value, label):
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    names = list(value)
    for name in names:
        if not isinstance(name, str):
            raise ValueError(f'conditions.frozen_processes.{label} must be a list of names')
    return names


def frozen_process_problems(conditions):
    """Messages (errors) about conditions.frozen_processes; [] when it is
    absent or right."""
    settings = conditions.get('frozen_processes', None)
    if settings is None:
        return []
    if isinstance(settings, str):
        if settings == 'auto':
            return ["conditions.frozen_processes = 'auto' (freezing by the time-scale advice of the problem "
                    "checker) is not built yet: name the processes to freeze"]
        return [f"conditions.frozen_processes must be a structure of switches, not '{settings}'"]
    if not hasattr(settings, 'keys'):
        return ['conditions.frozen_processes must be a structure with the fields ' + ', '.join(FROZEN_PROCESS_FIELDS)]
    problems = []
    for field in settings.keys():
        if field not in FROZEN_PROCESS_FIELDS:
            problems.append(f'conditions.frozen_processes.{field} is not a known field (known: '
                            + ', '.join(FROZEN_PROCESS_FIELDS) + ')')
    for field in FROZEN_PROCESS_SWITCHES + FROZEN_PROCESS_OPTIONS:
        if field in settings:
            value = settings[field]
            if not (isinstance(value, (bool, np.bool_)) or (np.ndim(value) == 0 and value in (0, 1))):
                problems.append(f'conditions.frozen_processes.{field} must be true or false')
    for field in FROZEN_PROCESS_LISTS:
        if field in settings:
            try:
                _names(settings[field], field)
            except ValueError as error:
                problems.append(str(error))
    return problems


def frozen_process_settings(conditions):
    """The frozen processes of conditions.frozen_processes as a Struct:
    defect_transport, charge_exchange, defect_reactions (bool), reactions,
    species (lists of names), reaction_kinds (the frozen reaction kinds),
    reduced_solver (bool, default True) and any (True when anything is
    frozen).  All off when the field is absent."""
    problems = frozen_process_problems(conditions)
    if problems:
        raise ValueError(problems[0])
    given = conditions.get('frozen_processes', None) or {}
    settings = Struct()
    for field in FROZEN_PROCESS_SWITCHES:
        settings[field] = bool(given.get(field, False))
    for field in FROZEN_PROCESS_LISTS:
        settings[field] = _names(given.get(field, None), field)
    settings.reaction_kinds = [kind for switch, kind in _FROZEN_KIND_OF_SWITCH.items() if settings[switch]]
    settings.reduced_solver = bool(given.get('reduced_solver', True))
    settings.any = any(settings[field] for field in FROZEN_PROCESS_SWITCHES) or bool(settings.reactions) or \
        bool(settings.species)
    return settings


def frozen_process_summary(settings):
    """One line naming what is frozen ('' when nothing is)."""
    parts = []
    if settings.defect_transport:
        parts.append('defect transport (drift-diffusion-reaction-Poisson, DDRP)')
    if settings.charge_exchange:
        parts.append('capture and emission at defects (fixed defect charge)')
    if settings.defect_reactions:
        parts.append('defect reactions (complexes, Frenkel pairs, relaxation)')
    if settings.reactions:
        parts.append('reactions ' + ', '.join(settings.reactions))
    if settings.species:
        parts.append('transport of ' + ', '.join(settings.species))
    return '; '.join(parts)
