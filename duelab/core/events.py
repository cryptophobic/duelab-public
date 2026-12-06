"""Events emitted by step(): what happened this frame, for rewards and analysis."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Hit:
    attacker: int  # player index
    move: int  # index into the attacker's moveset
    damage: int
    crit: bool = False  # landed on a parry-stunned or exhausted target
    riposte: bool = False  # the move was played as its riposte variant
    desperate: bool = False  # started in stamina debt: damage includes the desperation bonus
    armored: bool = False  # landed on an armored move: damage only, the move goes on
    backstab: bool = False  # landed in the back of a turned fighter: a crit nothing guards


@dataclass(frozen=True, slots=True)
class Blocked:
    attacker: int
    move: int
    chip: int  # damage that went through the block
    riposte: bool = False
    debt: int = 0  # guard_damage the blocker's stamina couldn't cover: paid with exhaustion


@dataclass(frozen=True, slots=True)
class Absorbed:
    attacker: int  # whose attack hit the shield of a shield strike (and is stunned for it)
    move: int
    debt: int = 0  # stamina the striker couldn't cover: paid with exhaustion
    riposte: bool = False


@dataclass(frozen=True, slots=True)
class Parried:
    attacker: int  # whose attack was parried
    move: int  # the attacker's move
    riposte: bool = False


@dataclass(frozen=True, slots=True)
class Feinted:
    attacker: int  # who cancelled their own move
    move: int
    riposte: bool = False


@dataclass(frozen=True, slots=True)
class Dodged:
    attacker: int  # whose attack passed through a roll's invulnerable frames
    move: int
    riposte: bool = False


Event = Hit | Blocked | Absorbed | Parried | Feinted | Dodged