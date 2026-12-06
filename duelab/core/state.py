"""Game state and tunable rules. All values are integers (1 step = 100 units).

Player 0 starts on the left, player 1 on the right; their bodies never
overlap, but they may change places (a forward roll). A fighter faces the
opponent (`toward`), unless it is `turned`: crossed while it couldn't turn
(in a move or stunned), it has its back to the opponent until it is free
again (`facing`).
"""

from dataclasses import dataclass
from enum import IntEnum

from duelab.core import pcg
from duelab.core.intmath import div
from duelab.core.moves import DEFAULT_MOVESET, LIGHT_SHIELD, Moveset, ShieldSpec, fits_shield

UNITS_PER_STEP = 100


@dataclass(frozen=True, slots=True)
class Config:
    arena_width: int = 30 * UNITS_PER_STEP
    min_gap: int = UNITS_PER_STEP  # bodies never get closer than this
    start_gap: int = 6 * UNITS_PER_STEP
    walk_forward: int = 25  # units per frame
    walk_back: int = 20
    max_hp: int = 100
    max_stamina: int = 100
    regen: int = 1  # stamina per frame while free and not blocking
    # A move started with less stamina than it costs leaves the fighter
    # exhausted after it, this many frames per unit of the shortfall (debt).
    # 0 turns exhaustion off (the rule before 2026-10-25).
    exhaustion_per_debt: int = 1
    # Desperation: a move started in debt hits harder, by this percentage of
    # its damage at full debt (debt == cost) and 0 HP, scaled down by the
    # share of the cost in debt and by the attacker's HP left. 0 = no bonus.
    desperation: int = 100
    time_limit: int = 900  # ticks (60 s at 15 ticks/s); then the higher HP wins
    movesets: tuple[Moveset, Moveset] = (DEFAULT_MOVESET, DEFAULT_MOVESET)
    shields: tuple[ShieldSpec, ShieldSpec] = (LIGHT_SHIELD, LIGHT_SHIELD)

    def __post_init__(self) -> None:
        if not 0 < self.min_gap <= self.start_gap <= self.arena_width:
            raise ValueError("need 0 < min_gap <= start_gap <= arena_width")
        if self.walk_forward < 0 or self.walk_back < 0:
            raise ValueError("walk speeds must be non-negative")
        if self.max_hp <= 0 or self.max_stamina <= 0 or self.time_limit <= 0:
            raise ValueError("max_hp, max_stamina and time_limit must be positive")
        for player in (0, 1):
            why = fits_shield(self.movesets[player], self.shields[player])
            if why is not None:
                raise ValueError(f"player {player}: {why}")
        if self.regen < 0 or self.exhaustion_per_debt < 0 or self.desperation < 0:
            raise ValueError("regen, exhaustion_per_debt and desperation must be non-negative")


DEFAULT_CONFIG = Config()


@dataclass(frozen=True, slots=True)
class Fighter:
    x: int
    hp: int
    stamina: int
    move: int | None = None  # index into this fighter's moveset
    move_frame: int = 0  # frames of `move` already played, 1..total
    riposte: bool = False  # `move` is played as its riposte variant
    move_hit: bool = False  # current move already connected (one hit per move)
    stun: int = 0  # upcoming frames in which the fighter can't act
    blocking: bool = False  # guarding this frame; with stun > 0 it is blockstun
    parry_stunned: bool = False  # current stun comes from being parried
    debt: int = 0  # stamina owed (a move's cost, a block's guard_damage); paid with exhaustion
    stake: int = 0  # the part of the debt taken on when the current move started (desperation)
    exhausted: bool = False  # current stun is exhaustion after a move started in debt
    roll_dir: int = 0  # a roll still travelling: +1 right, -1 left; 0 once it has passed the opponent
    turned: bool = False  # back to the opponent: crossed while busy or stunned, turns when free

    def __post_init__(self) -> None:
        if (self.move is None) != (self.move_frame == 0):
            raise ValueError("move and move_frame must be set together")
        if (self.move_hit or self.riposte) and self.move is None:
            raise ValueError("move_hit / riposte without a move")
        if self.hp < 0 or self.stamina < 0 or self.stun < 0:
            raise ValueError("hp, stamina and stun must be non-negative")
        if self.stun > 0 and self.move is not None:
            raise ValueError("a stunned fighter can't be in a move")
        if self.blocking and self.move is not None:
            raise ValueError("a blocking fighter can't be in a move")
        if self.parry_stunned and (self.move is not None or self.blocking):
            raise ValueError("a parry-stunned fighter can't be in a move or blocking")
        if self.debt < 0 or not 0 <= self.stake <= self.debt:
            raise ValueError("need debt >= 0 and 0 <= stake <= debt")
        if self.stake and self.move is None:
            raise ValueError("stake belongs to a move")
        if self.roll_dir not in (-1, 0, 1) or (self.roll_dir and self.move is None):
            raise ValueError("roll_dir is -1, 0 or 1 and belongs to a move")
        if self.exhausted and (self.move is not None or self.blocking or self.parry_stunned or self.debt):
            raise ValueError("an exhausted fighter can't be in a move, blocking, parry-stunned or in debt")


class Outcome(IntEnum):
    P0_WINS = 0
    P1_WINS = 1
    DRAW = 2


@dataclass(frozen=True, slots=True)
class State:
    frame: int
    fighters: tuple[Fighter, Fighter]
    rng: pcg.Rng
    outcome: Outcome | None = None  # set when the round is over

    def gap(self) -> int:
        return abs(self.fighters[1].x - self.fighters[0].x)


def toward(me: Fighter, opponent: Fighter) -> int:
    """+1 if the opponent is to the right of `me`, -1 if to the left."""
    return 1 if opponent.x > me.x else -1


def facing(me: Fighter, opponent: Fighter) -> int:
    """The way `me` looks: toward the opponent, or away from it if turned."""
    return -toward(me, opponent) if me.turned else toward(me, opponent)


def initial_state(seed: int, cfg: Config = DEFAULT_CONFIG) -> State:
    left = div(cfg.arena_width - cfg.start_gap, 2)
    return State(
        frame=0,
        fighters=(
            Fighter(left, cfg.max_hp, cfg.max_stamina),
            Fighter(left + cfg.start_gap, cfg.max_hp, cfg.max_stamina),
        ),
        rng=pcg.seed(seed),
    )