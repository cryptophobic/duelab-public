"""Turns held/pressed buttons into core actions. No pygame here, so it is testable.

Buttons are screen-relative (LEFT/RIGHT); the controller converts them to
FORWARD/BACK by where the opponent stands. Pressing a move while the fighter is
busy is buffered and fires on the first free frame, if that comes within
BUFFER_FRAMES; humans can't hit exact frames otherwise. FEINT is sent at once,
since it only works while busy. Pressing a defence while busy (BLOCK, ROLL,
MOVE_3: the parry or shield strike) also sends FEINT: inside a feint window
it cancels the heavy into that defence, which follows on the next frame (the
move buffered, the block held); outside it FEINT does nothing, so the press
works as before. This is input only: the core still sees FEINT, then the
defence a frame later, as an agent would play it. ROLL rolls forward, or
back while the direction away from the opponent is held; it is buffered
like a move.
"""

from enum import IntEnum

from duelab.core.moves import Moveset, RollSpec
from duelab.core.step import Action, do_move

BUFFER_FRAMES = 6


class Button(IntEnum):
    LEFT = 0
    RIGHT = 1
    BLOCK = 2
    FEINT = 3
    MOVE_1 = 4
    MOVE_2 = 5
    MOVE_3 = 6
    ROLL = 7


MOVE_BUTTONS = (Button.MOVE_1, Button.MOVE_2, Button.MOVE_3)
CANCELS = frozenset({Button.FEINT, Button.BLOCK, Button.ROLL, Button.MOVE_3})  # pressed while busy: FEINT


def rolls(moveset: Moveset) -> tuple[int, int] | None:
    """Indices of the forward and the back roll in `moveset`, if it has both."""
    forward = next((k for k, m in enumerate(moveset) if isinstance(m, RollSpec) and m.direction > 0), None)
    back = next((k for k, m in enumerate(moveset) if isinstance(m, RollSpec) and m.direction < 0), None)
    return None if forward is None or back is None else (forward, back)


class Controller:
    def __init__(self, player: int, moves: int, rolls: tuple[int, int] | None = None) -> None:
        self.player = player
        self.moves = moves  # size of this player's moveset
        self.rolls = rolls  # moveset indices of the forward and the back roll, if it has them
        self._pending: int | None = None  # buffered move action
        self._pending_left = 0

    def action(
        self, held: frozenset[Button], pressed: frozenset[Button], free: bool, direction: int | None = None
    ) -> int:
        """`pressed` are buttons that went down this frame; `free` says whether
        the fighter will act on this frame's action (not in a move or stun);
        `direction` is toward the opponent on screen, +1 (right) or -1."""
        if direction is None:  # toward the opponent; by default as at the start of a round
            direction = 1 if self.player == 0 else -1
        for k, button in enumerate(MOVE_BUTTONS[: self.moves]):
            if button in pressed:
                self._pending, self._pending_left = do_move(k), BUFFER_FRAMES
        if Button.ROLL in pressed and self.rolls is not None:
            away = Button.LEFT if direction > 0 else Button.RIGHT
            roll = self.rolls[1] if away in held else self.rolls[0]
            self._pending, self._pending_left = do_move(roll), BUFFER_FRAMES
        if pressed & CANCELS and not free:
            return Action.FEINT

        if self._pending is not None:
            if free:
                action, self._pending = self._pending, None
                return action
            self._pending_left -= 1
            if self._pending_left <= 0:
                self._pending = None

        if Button.BLOCK in held:
            return Action.BLOCK
        right = Button.RIGHT in held
        left = Button.LEFT in held
        if right == left:
            return Action.IDLE
        screen_dir = 1 if right else -1
        return Action.FORWARD if screen_dir == direction else Action.BACK
