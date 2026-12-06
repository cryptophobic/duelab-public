"""The one observation encoder (defined once, never duplicated).

A fixed-length float32 vector in [0, 1], everything relative to the agent:
"me" is the agent, "opp" the opponent, distances are measured toward the
opponent and away from it, so the agent sees the same thing from either side
of the arena (a mirror-invariance test pins this).

Moves are described by their properties (attack or parry, reach, damage,
frames left), never by their index in a moveset: an opponent with other
frame data (bot populations, M4) still reads the same way.

Progress is exact (frames left in the phase), so the observation is Markov
for a memory-less policy. What the agent may see is set by
`Visibility`; by default it sees everything (decided for M2, DESIGN §2).
The opponent may be a delayed view of it (the env's react_delay); the
encoder just encodes the state it is given.

Since M2.4b (literature review, FootsiesGym): `frame_advantage` — who is
free first and by how many frames — and the agent's previous action, by kind.
Since the exhaustion rule (2026-10-25): the EXHAUSTED activity and `debt`,
the stamina shortfall of the current move (the exhaustion it will bring);
`move.damage` includes the move's desperation bonus. Since heavy armor
(2026-10-29): `move.armor`, whether the attack has armor. Since shields
(2026-10-29): `move.shield` (a shield strike) and `shield.absorb`, which
shield the fighter carries (0 for a light one), and the shield strike as a
previous action kind. Since rolls (2026-10-29): `turned`, the fighter has
its back to the opponent, the ROLL activity and the roll as a previous action kind.
"""

from dataclasses import dataclass

import numpy as np

from duelab.core.activity import Activity, activity_of, frames_left
from duelab.core.moves import AttackSpec, Moveset, ParrySpec, RollSpec, ShieldSpec, ShieldStrikeSpec
from duelab.core.state import Config, Fighter, State, toward
from duelab.core.step import MOVE_BASE, Action, current_spec, desperation_bonus

FRAMES_NORM = 60  # frames, one second; longer counts are clipped to 1
REACH_NORM = 1000  # units, attack ranges and the moveset's longest reach


@dataclass(frozen=True, slots=True)
class Visibility:
    opponent_stamina: bool = True  # hidden -> stamina and debt read 0


def _fighter_names(who: str) -> list[str]:
    return [
        f"{who}.hp",
        f"{who}.stamina",
        f"{who}.debt",
        *(f"{who}.activity.{a.name.lower()}" for a in Activity),
        f"{who}.phase_frames_left",
        f"{who}.busy_frames_left",
        f"{who}.move.is_attack",
        f"{who}.move.is_parry",
        f"{who}.move.reach",
        f"{who}.move.damage",
        f"{who}.move.armor",
        f"{who}.move.shield",
        f"{who}.move.riposte",
        f"{who}.move.landed",
        f"{who}.can_feint",
        f"{who}.longest_reach",
        f"{who}.shield.absorb",
        f"{who}.turned",
    ]


# The previous action by kind; a move counts as attack or parry, by property.
PREV_ACTION_KINDS = ("idle", "forward", "back", "block", "feint", "attack", "parry", "shield_strike", "roll")
ABSORB_NORM = 500  # percent: a shield's absorb

FEATURE_NAMES: tuple[str, ...] = (
    *_fighter_names("me"),
    *_fighter_names("opp"),
    "gap",
    "me.room_behind",
    "opp.room_behind",
    "time",
    "frame_advantage",
    *(f"me.prev_action.{kind}" for kind in PREV_ACTION_KINDS),
)


def action_kind(action: int, moveset: Moveset) -> str:
    if action < MOVE_BASE:
        return Action(action).name.lower()
    move = moveset[action - MOVE_BASE]
    if isinstance(move, ShieldStrikeSpec):
        return "shield_strike"
    if isinstance(move, RollSpec):
        return "roll"
    return "attack" if isinstance(move, AttackSpec) else "parry"


def _clip_frames(frames: int) -> float:
    return min(frames, FRAMES_NORM) / FRAMES_NORM


def _longest_reach(moveset: Moveset) -> int:
    return max((m.range for m in moveset if isinstance(m, AttackSpec)), default=0)


def _fighter_features(
    fighter: Fighter, moveset: Moveset, shield: ShieldSpec, cfg: Config, show_stamina: bool
) -> list[float]:
    activity = activity_of(fighter, moveset)
    phase_left, busy_left = frames_left(fighter, moveset)
    move_spec = current_spec(fighter, moveset)
    attack = move_spec if isinstance(move_spec, AttackSpec) else None
    can_feint = attack is not None and fighter.move_frame <= attack.feint_until
    return [
        fighter.hp / cfg.max_hp,
        fighter.stamina / cfg.max_stamina if show_stamina else 0.0,
        min(fighter.debt, cfg.max_stamina) / cfg.max_stamina if show_stamina else 0.0,
        *(1.0 if activity == a else 0.0 for a in Activity),
        _clip_frames(phase_left),
        _clip_frames(busy_left),
        1.0 if attack is not None else 0.0,
        1.0 if isinstance(move_spec, ParrySpec) else 0.0,
        min(attack.range, REACH_NORM) / REACH_NORM if attack else 0.0,
        min(attack.damage + desperation_bonus(fighter, attack, attack.damage, cfg), cfg.max_hp) / cfg.max_hp
        if attack else 0.0,
        1.0 if attack is not None and attack.armor else 0.0,
        1.0 if isinstance(move_spec, ShieldStrikeSpec) else 0.0,
        1.0 if fighter.riposte else 0.0,
        1.0 if fighter.move_hit else 0.0,
        1.0 if can_feint else 0.0,
        min(_longest_reach(moveset), REACH_NORM) / REACH_NORM,
        min(shield.absorb, ABSORB_NORM) / ABSORB_NORM,
        1.0 if fighter.turned else 0.0,
    ]


class ObservationEncoder:
    """`encode(state, agent, cfg)` -> np.ndarray of `size` float32 in [0, 1]."""

    names = FEATURE_NAMES
    size = len(FEATURE_NAMES)

    def __init__(self, visibility: Visibility = Visibility()) -> None:
        self.visibility = visibility

    def encode(self, state: State, agent: int, cfg: Config, prev_action: int | None = None) -> np.ndarray:
        """`prev_action`: what the agent chose last step (None at the start)."""
        opponent = 1 - agent
        me, opp = state.fighters[agent], state.fighters[opponent]
        width = cfg.arena_width
        # Distances measured toward the opponent and away: identical from either side.
        gap = abs(opp.x - me.x)
        right = toward(me, opp) > 0  # the opponent is to the agent's right
        me_behind = me.x if right else width - me.x
        opp_behind = width - opp.x if right else opp.x
        me_free = frames_left(me, cfg.movesets[agent])[1]
        opp_free = frames_left(opp, cfg.movesets[opponent])[1]
        values = [
            *_fighter_features(me, cfg.movesets[agent], cfg.shields[agent], cfg, True),
            *_fighter_features(opp, cfg.movesets[opponent], cfg.shields[opponent], cfg,
                               self.visibility.opponent_stamina),
            gap / width,
            me_behind / width,
            opp_behind / width,
            min(state.frame, cfg.time_limit) / cfg.time_limit,
            # opponent's frames until free minus mine: > 0.5 = I act first
            0.5 + max(-FRAMES_NORM, min(FRAMES_NORM, opp_free - me_free)) / (2 * FRAMES_NORM),
            *self._prev_action(prev_action, cfg.movesets[agent]),
        ]
        assert len(values) == self.size
        return np.asarray(values, dtype=np.float32)

    @staticmethod
    def _prev_action(action: int | None, moveset: Moveset) -> list[float]:
        kind = None if action is None else action_kind(action, moveset)
        return [1.0 if kind == k else 0.0 for k in PREV_ACTION_KINDS]

    def describe(self, observation: np.ndarray) -> dict[str, float]:
        """Feature name -> value, for debugging and analysis reports."""
        return dict(zip(self.names, (float(v) for v in observation)))
