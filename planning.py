"""Planification symbolique simple (TP3).

On abstrait le terrain en propositions logiques :
  HAS_BALL (l'équipe a le ballon), BALL_DEF / BALL_MID / BALL_ADV (zone du ballon),
  SHOT_RANGE (position de tir), MATE_FREE (un coéquipier est libre en avancé),
  SHOT_CREATED (but symbolique recherché).

Chaque action est décrite par préconditions / effets add / effets del
et on cherche un plan par recherche en largeur (BFS) dans l'espace des états.
Le plan est exécuté en boucle FERMÉE : si la prochaine action n'est plus
applicable selon les croyances courantes (ex. coéquipier marqué), l'agent
replannifie tout en conservant si possible son intention.
"""

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class ActionSchema:
    """Action symbolique générique (préconditions / effets)."""

    name: str
    preconditions: frozenset
    add_effects: frozenset
    del_effects: frozenset


# Catalogue d'actions. Remarques :
# - après PASS_*, l'équipe garde HAS_BALL (abstraction "possession d'équipe") ;
# - une passe vers un coéquipier libre et avancé crée directement une
#   position de tir (SHOT_RANGE) : c'est ce qui rend la passe intéressante.
ACTIONS = [
    ActionSchema("RUN_INTO_SPACE", frozenset({"HAS_BALL"}),
                 frozenset({"MATE_FREE"}), frozenset()),
    ActionSchema("PASS_FORWARD", frozenset({"HAS_BALL", "MATE_FREE", "BALL_MID"}),
                 frozenset({"SHOT_RANGE", "HAS_BALL"}), frozenset({"BALL_MID", "MATE_FREE"})),
    ActionSchema("PASS_FROM_ADV", frozenset({"HAS_BALL", "MATE_FREE", "BALL_ADV"}),
                 frozenset({"SHOT_RANGE", "HAS_BALL"}), frozenset({"BALL_ADV", "MATE_FREE"})),
    ActionSchema("DRIBBLE_MID", frozenset({"HAS_BALL", "BALL_DEF"}),
                 frozenset({"BALL_MID"}), frozenset({"BALL_DEF"})),
    ActionSchema("DRIBBLE_ADV", frozenset({"HAS_BALL", "BALL_MID"}),
                 frozenset({"BALL_ADV"}), frozenset({"BALL_MID"})),
    ActionSchema("ENTER_SHOT_ZONE", frozenset({"HAS_BALL", "BALL_ADV"}),
                 frozenset({"SHOT_RANGE"}), frozenset({"BALL_ADV"})),
    ActionSchema("SHOOT", frozenset({"HAS_BALL", "SHOT_RANGE"}),
                 frozenset({"SHOT_CREATED"}), frozenset({"SHOT_RANGE", "HAS_BALL"})),
]


def applicable(action, state):
    """Une action est applicable si ses préconditions sont vraies
    et qu'elle change vraiment quelque chose (sinon le BFS boucle)."""
    return action.preconditions <= state and not action.add_effects <= state


def apply_action(action, state):
    """Applique les effets d'une action à un état symbolique."""
    return (state - action.del_effects) | action.add_effects


def bfs_plan(initial_state, goal_test, actions=ACTIONS):
    """Recherche en largeur d'un plan (séquence d'actions) vers le but.

    Retourne la liste d'ActionSchema la plus courte, ou None si aucun plan
    n'existe. Le BFS garantit un plan de longueur minimale.
    """
    frontier = deque([(initial_state, [])])
    visited = {initial_state}
    while frontier:
        state, plan = frontier.popleft()
        if goal_test(state):
            return plan
        for action in actions:
            if applicable(action, state):
                new_state = apply_action(action, state)
                if new_state not in visited:
                    visited.add(new_state)
                    frontier.append((new_state, plan + [action]))
    return None


@dataclass(frozen=True)
class PlannedAction:
    """Action planifiée avec son exécutant (planification multi-agent).

    RUN_INTO_SPACE est exécutée par un coéquipier (actor_id) : le porteur
    lui envoie un REQUEST et attend un CONFIRM avant de passer (TP4).
    """

    actor_id: int                  # qui exécute l'action
    name: str                      # nom de l'action symbolique
    target_id: int | None = None   # coéquipier visé (passe, course)


def symbolic_state(agent):
    """Traduit les croyances locales du porteur en état symbolique.

    x = (zone du ballon, pression, possession, coéquipier libre), comme dans le sujet.
    Ici "coéquipier libre" signifie : libre ET plus avancé que le porteur
    (une passe utile), sinon le plan privilégierait le ping-pong latéral.
    """
    props = {"HAS_BALL"}
    props.add("BALL_" + agent.zone_label())            # BALL_DEF / BALL_MID / BALL_ADV
    if agent.dist_to_goal() < agent.model.SURE_SHOT_DIST:
        props.add("SHOT_RANGE")                        # vraie position de tir (proche)
    if agent.find_advanced_mate() is not None:
        props.add("MATE_FREE")
    return frozenset(props)


def is_goal(state):
    """But symbolique : une occasion de tir a été créée."""
    return "SHOT_CREATED" in state


def plan_for(agent):
    """Planifie une attaque courte depuis l'état symbolique courant.

    Retourne une liste de PlannedAction (avec exécutant pour RUN_INTO_SPACE).
    """
    schema_plan = bfs_plan(symbolic_state(agent), is_goal)
    if schema_plan is None:
        return []
    planned = []
    for action in schema_plan:
        if action.name == "RUN_INTO_SPACE":
            mate = agent.find_runner()            # un coéquipier doit faire la course
            if mate is None:
                return []                         # plan impossible : il faudra replannifier
            planned.append(PlannedAction(mate.unique_id, action.name, mate.unique_id))
        elif action.name.startswith("PASS"):
            mate = agent.find_advanced_mate() or agent.find_best_mate()
            planned.append(PlannedAction(agent.unique_id, action.name,
                                         mate.unique_id if mate else None))
        else:
            planned.append(PlannedAction(agent.unique_id, action.name))
    return planned
