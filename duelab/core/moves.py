"""Move frame data. Moves are data, not code: later they come from a BotSpec.

Frames of a move are counted from 1; the frame on which the move is chosen
is frame 1. Frame i is
  STARTUP   if i <= startup,
  ACTIVE    if startup < i <= startup + active,
  RECOVERY  if i > startup + active,
and after frame `total` the fighter is free again on the very next frame.

MoveSpec holds the frame data shared by all moves; AttackSpec and ParrySpec
add what is specific to each kind; ShieldStrikeSpec is an attack made with a
heavy shield. RollSpec is a roll forward or back. ShieldSpec is the shield
a fighter carries: it sets what a blocked hit costs, and which special move
the fighter has (a light shield parries, a heavy one strikes).
"""

from dataclasses import dataclass
from enum import IntEnum

from duelab.core.intmath import div


class Phase(IntEnum):
    STARTUP = 0
    ACTIVE = 1
    RECOVERY = 2


@dataclass(frozen=True, slots=True)
class MoveSpec:
    name: str
    startup: int  # frames
    active: int  # frames
    recovery: int  # frames
    stamina_cost: int  # paid when the move starts

    def __post_init__(self) -> None:
        if self.startup < 1 or self.active < 1 or self.recovery < 0:
            raise ValueError(f"{self.name}: need startup >= 1, active >= 1, recovery >= 0")
        if self.stamina_cost < 0:
            raise ValueError(f"{self.name}: need stamina_cost >= 0")

    @property
    def total(self) -> int:
        return self.startup + self.active + self.recovery

    def phase(self, frame: int) -> Phase:
        if not 1 <= frame <= self.total:
            raise ValueError(f"{self.name}: frame {frame} outside 1..{self.total}")
        if frame <= self.startup:
            return Phase.STARTUP
        if frame <= self.startup + self.active:
            return Phase.ACTIVE
        return Phase.RECOVERY


@dataclass(frozen=True, slots=True)
class AttackSpec(MoveSpec):
    range: int  # units, measured from the attacker's body to the opponent's
    damage: int
    crit_damage: int  # damage instead of `damage` when the target is parry-stunned
    hitstun: int  # frames the defender can't act after being hit
    blockstun: int  # frames a blocking defender stays locked in block
    chip: int  # HP damage dealt through block
    guard_damage: int  # stamina the blocker loses; chip + guard_damage >= 1
    # Variant played instead when this attack is chosen while the opponent is
    # parry-stunned. Nested, so it can't be chosen directly as an action.
    riposte: AttackSpec | None = None
    # FEINT cancels the move if at most this many of its frames were played;
    # <= startup, so a feint never reaches the active frames. 0 = no feint.
    feint_until: int = 0
    # Armor: in startup and active, a hit by an attack without armor doesn't
    # interrupt this move (no hitstun, no knockback); its damage still lands.
    # An armored attack is interrupted as usual by another armored one.
    armor: bool = False
    # On a hit the target is pushed this many units
    # away from the attacker, at once, stopping at the wall. 0 = no push.
    knockback: int = 0

    def __post_init__(self) -> None:
        MoveSpec.__post_init__(self)
        if self.range <= 0 or self.damage < 0 or self.hitstun < 0:
            raise ValueError(f"{self.name}: need range > 0, damage >= 0, hitstun >= 0")
        if self.crit_damage < self.damage:
            raise ValueError(f"{self.name}: need crit_damage >= damage")
        if self.blockstun < 0 or self.chip < 0 or self.guard_damage < 0:
            raise ValueError(f"{self.name}: need blockstun, chip, guard_damage >= 0")
        if self.chip + self.guard_damage < 1:
            raise ValueError(f"{self.name}: need chip + guard_damage >= 1 (block must cost)")
        if self.riposte is not None and self.riposte.riposte is not None:
            raise ValueError(f"{self.name}: a riposte can't have its own riposte")
        if self.knockback < 0:
            raise ValueError(f"{self.name}: need knockback >= 0")
        if not 0 <= self.feint_until <= self.startup:
            raise ValueError(f"{self.name}: need 0 <= feint_until <= startup")


@dataclass(frozen=True, slots=True)
class ParrySpec(MoveSpec):
    """ACTIVE frames are the parry window; a whiff plays out the recovery."""

    parry_stun: int  # frames the parried attacker can't act

    def __post_init__(self) -> None:
        MoveSpec.__post_init__(self)
        if self.parry_stun < 1:
            raise ValueError(f"{self.name}: need parry_stun >= 1")


@dataclass(frozen=True, slots=True)
class ShieldStrikeSpec(AttackSpec):
    """A strike with a heavy shield held up in front. In its startup and
    active frames the shield takes every hit: no HP is lost, the absorbed
    hit costs the striker stamina like a block with its shield, the move
    goes on, and the attacker is stunned for `guard_stun` frames. The strike
    itself can't be parried, and it pushes everyone who doesn't block, an
    armored move too. When it is blocked it doesn't push, but costs the
    blocker its guard_damage whatever the shield."""

    guard_stun: int = 0  # frames an attacker hitting the shield can't act

    def __post_init__(self) -> None:
        AttackSpec.__post_init__(self)
        if self.guard_stun < 1:
            raise ValueError(f"{self.name}: need guard_stun >= 1")
        if self.riposte is not None or self.feint_until or self.armor:
            raise ValueError(f"{self.name}: a shield strike has no riposte, feint or armor")


@dataclass(frozen=True, slots=True)
class RollSpec(MoveSpec):
    """A roll. STARTUP frames are invulnerable: an attack landing then passes
    through (Dodged). The body travels `distance` over the STARTUP and ACTIVE
    frames, in the direction it had when it started; RECOVERY is getting up.
    Rolling into the opponent (forward, or back after the opponent rolled
    past), the roller passes it if the rest of the roll lands it at least
    min_gap behind the opponent, inside the arena; otherwise it stops in
    front, as a walk does. A rolling fighter ends facing the opponent."""

    direction: int  # +1 toward the opponent (as the roll starts), -1 away
    distance: int  # units

    def __post_init__(self) -> None:
        MoveSpec.__post_init__(self)
        if self.direction not in (1, -1) or self.distance <= 0:
            raise ValueError(f"{self.name}: need direction +1 or -1 and distance > 0")

    def travelled(self, frame: int) -> int:
        """Units covered by the end of `frame` (0 before the roll)."""
        moving = self.startup + self.active
        return div(self.distance * min(frame, moving), moving)


@dataclass(frozen=True, slots=True)
class ShieldSpec:
    """The shield a fighter carries."""

    name: str
    # What a blocked hit costs: 0 = the attack's own chip and guard_damage (a
    # light shield); > 0 = no chip, and this percentage of the hit's damage
    # in stamina (a heavy shield takes the whole hit).
    absorb: int = 0

    def __post_init__(self) -> None:
        if self.absorb < 0:
            raise ValueError(f"{self.name}: need absorb >= 0")


Move = AttackSpec | ParrySpec | RollSpec
Moveset = tuple[Move, ...]

# Placeholder numbers; tuned once the frame rate is decided (DESIGN.md §2).
RIPOSTE = AttackSpec(
    "riposte", startup=4, active=2, recovery=10, stamina_cost=15, range=200,
    damage=6, crit_damage=25, hitstun=20, blockstun=6, chip=2, guard_damage=15,
)
JAB = AttackSpec(
    "jab", startup=3, active=1, recovery=4, stamina_cost=10, range=180,
    damage=5, crit_damage=10, hitstun=6, blockstun=3, chip=1, guard_damage=8,
    riposte=RIPOSTE,
)
HEAVY = AttackSpec(
    "heavy", startup=8, active=2, recovery=12, stamina_cost=25, range=250,
    damage=12, crit_damage=24, hitstun=15, blockstun=8, chip=3, guard_damage=30,
    riposte=RIPOSTE, feint_until=6, knockback=375, armor=True,  # knockback: 1.5 x its range
)
PARRY = ParrySpec("parry", startup=2, active=3, recovery=14, stamina_cost=15, parry_stun=20)
# Blocked, it leaves the striker 6 frames short of the blocker: punishable.
SHIELD_STRIKE = ShieldStrikeSpec(
    "shield_strike", startup=3, active=2, recovery=12, stamina_cost=30, range=150,
    damage=4, crit_damage=8, hitstun=8, blockstun=6, chip=0, guard_damage=30,
    knockback=375, guard_stun=4,
)
# Rolls: invulnerable on frames 1-4, travelling on 1-6, getting up on 7-9.
ROLL_FORWARD = RollSpec("roll_forward", startup=4, active=2, recovery=3, stamina_cost=40, direction=1, distance=300)
ROLL_BACK = RollSpec("roll_back", startup=4, active=2, recovery=3, stamina_cost=40, direction=-1, distance=250)
ROLLS = (ROLL_FORWARD, ROLL_BACK)
DEFAULT_MOVESET: Moveset = (JAB, HEAVY, PARRY)
HEAVY_SHIELD_MOVESET: Moveset = (JAB, HEAVY, SHIELD_STRIKE)  # the strike where a light shield parries

LIGHT_SHIELD = ShieldSpec("light")
HEAVY_SHIELD = ShieldSpec("heavy", absorb=250)


# What a fighter can carry: its moveset and shield, by the shield's name.
# Agents and humans roll; the moves keep their indices, the rolls come after.
LOADOUTS: dict[str, tuple[Moveset, ShieldSpec]] = {
    "light": (DEFAULT_MOVESET + ROLLS, LIGHT_SHIELD),
    "heavy": (HEAVY_SHIELD_MOVESET + ROLLS, HEAVY_SHIELD),
}


def fits_shield(moveset: Moveset, shield: ShieldSpec) -> str | None:
    """Why `moveset` can't be used with `shield`, or None: a light shield
    parries and can't strike, a heavy one strikes and can't parry."""
    if shield.absorb == 0 and any(isinstance(m, ShieldStrikeSpec) for m in moveset):
        return f"{shield.name} shield: a shield strike needs a heavy shield (absorb > 0)"
    if shield.absorb > 0 and any(isinstance(m, ParrySpec) for m in moveset):
        return f"{shield.name} shield: a heavy shield can't parry"
    return None