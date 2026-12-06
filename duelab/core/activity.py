"""What a fighter is doing, read off its fields: one classification for every
reader of the state (the observation encoder, the viewer, analysis).

The fighter's activity is not one field: it follows from `move`,
`move_frame`, `stun`, `blocking`, `parry_stunned` and `exhausted` (docs/ARCHITECTURE.md,
"Стани бійця").
"""

from enum import IntEnum

from duelab.core.moves import Moveset, Phase, RollSpec
from duelab.core.state import Fighter
from duelab.core.step import current_spec


class Activity(IntEnum):
    FREE = 0
    STARTUP = 1
    ACTIVE = 2  # for a parry: its window
    RECOVERY = 3
    GUARD = 4  # holding block, not stunned
    BLOCKSTUN = 5
    HITSTUN = 6
    PARRY_STUN = 7
    EXHAUSTED = 8  # after a move started in stamina debt
    ROLL = 9  # a whole roll; its invulnerable frames are its STARTUP phase


_MOVE_PHASE = {Phase.STARTUP: Activity.STARTUP, Phase.ACTIVE: Activity.ACTIVE, Phase.RECOVERY: Activity.RECOVERY}


def activity_of(fighter: Fighter, moveset: Moveset) -> Activity:
    # The stun kinds come first: their flags outlive the countdown by one
    # frame (the last locked frame has stun == 0 but the flag still set).
    if fighter.parry_stunned:
        return Activity.PARRY_STUN
    if fighter.exhausted:
        return Activity.EXHAUSTED
    if fighter.blocking:
        return Activity.BLOCKSTUN if fighter.stun > 0 else Activity.GUARD
    if fighter.stun > 0:
        return Activity.HITSTUN
    move_spec = current_spec(fighter, moveset)
    if move_spec is None:
        return Activity.FREE
    if isinstance(move_spec, RollSpec):
        return Activity.ROLL
    return _MOVE_PHASE[move_spec.phase(fighter.move_frame)]


def frames_left(fighter: Fighter, moveset: Moveset) -> tuple[int, int]:
    """(frames left in the current phase, frames left until the fighter is
    free), not counting the current frame. Zero when free or guarding."""
    if fighter.stun > 0:
        return fighter.stun, fighter.stun
    move_spec = current_spec(fighter, moveset)
    if move_spec is None:
        return 0, 0
    frame = fighter.move_frame
    phase_end = {
        Phase.STARTUP: move_spec.startup,
        Phase.ACTIVE: move_spec.startup + move_spec.active,
        Phase.RECOVERY: move_spec.total,
    }[move_spec.phase(frame)]
    return phase_end - frame, move_spec.total - frame
