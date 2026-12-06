"""Gamepads (DualSense, Xbox, ...) through SDL's game controller API.

SDL maps every controller it knows onto one standard layout, so a DualSense
and an Xbox pad play the same. A pad gives the same `Button`s as the
keyboard and goes through the same `Controller` (input buffer, priorities),
so nothing downstream knows where a press came from.

Layout (PlayStation names, Xbox in brackets), as in Elden Ring:
  left stick or d-pad left/right   LEFT / RIGHT
  R1        (RB)                   move 1 (jab)
  R2        (RT)                   move 2 (heavy)
  L1        (LB)                   BLOCK
  L2        (LT)                   move 3 (parry, or shield strike)
  ○         (B)                    roll (with the stick held back: back)
  Options   (Menu)                 pause
  ✕ / □     (A / X)                new round / quit, only once the round is over
  Create    (View)                 show / hide the controls
  right stick up/down              zoom in / out (with --static-camera)
A defence (L1, L2, ○) pressed in a heavy's windup feints into it (controls).

Pads are picked up and dropped while the viewer runs. The k-th pad plays for
the k-th human player.
"""

from collections.abc import Callable

import pygame
from pygame._sdl2 import controller

from duelab.viewer.controls import Button

STICK_DEADZONE = 12000  # of 32767: a resting stick never walks
TRIGGER_PRESS = 16000  # of 32767: half a pull presses a trigger

BUTTONS: dict[int, Button] = {
    pygame.CONTROLLER_BUTTON_DPAD_LEFT: Button.LEFT,
    pygame.CONTROLLER_BUTTON_DPAD_RIGHT: Button.RIGHT,
    pygame.CONTROLLER_BUTTON_LEFTSHOULDER: Button.BLOCK,  # L1
    pygame.CONTROLLER_BUTTON_RIGHTSHOULDER: Button.MOVE_1,  # R1: jab
    pygame.CONTROLLER_BUTTON_B: Button.ROLL,  # ○, east
}
TRIGGERS = {  # half a pull presses them
    pygame.CONTROLLER_AXIS_TRIGGERRIGHT: Button.MOVE_2,  # R2: heavy
    pygame.CONTROLLER_AXIS_TRIGGERLEFT: Button.MOVE_3,  # L2: parry / shield strike
}
PAUSE = pygame.CONTROLLER_BUTTON_START
NEW_ROUND = pygame.CONTROLLER_BUTTON_A  # ✕, south
QUIT = pygame.CONTROLLER_BUTTON_X  # □, west
HELP = pygame.CONTROLLER_BUTTON_BACK  # Create
MENU = (PAUSE, NEW_ROUND, QUIT, HELP)  # acted on once per press, not per frame held
# On screen in words: the viewer's font has no ✕ □ ○ glyphs.
HELP_TEXT = ("pad: stick move  R1 jab  R2 heavy  L1 block  L2 parry/strike  circle roll (+back: back)",
        "pad: in a heavy L1/L2/circle feint into it  Options pause  R-stick zoom (static camera)  "
        "round over: cross new, square quit  Create this help")


def held_buttons(button: Callable[[int], bool], axis: Callable[[int], int]) -> frozenset[Button]:
    """The `Button`s a pad holds, from its button and axis readers."""
    held = {b for code, b in BUTTONS.items() if button(code)}
    x = axis(pygame.CONTROLLER_AXIS_LEFTX)
    if x <= -STICK_DEADZONE:
        held.add(Button.LEFT)
    elif x >= STICK_DEADZONE:
        held.add(Button.RIGHT)
    held |= {b for code, b in TRIGGERS.items() if axis(code) >= TRIGGER_PRESS}
    return frozenset(held)


def zoom_axis(axis: Callable[[int], int]) -> float:
    y = axis(pygame.CONTROLLER_AXIS_RIGHTY)
    return 0.0 if abs(y) < STICK_DEADZONE else max(-1.0, y / 32767)


class Gamepads:
    """Connected pads; `poll()` once per display frame."""

    def __init__(self) -> None:
        controller.init()
        self.pads: list[controller.Controller] = []
        self._held: list[frozenset[Button]] = []
        self._menu: list[frozenset[int]] = []
        self.refresh()

    def refresh(self) -> None:
        self.pads = [controller.Controller(i) for i in range(controller.get_count()) if controller.is_controller(i)]
        self._held = [frozenset()] * len(self.pads)
        self._menu = [frozenset()] * len(self.pads)

    def handle(self, event: pygame.event.Event) -> None:
        if event.type in (pygame.CONTROLLERDEVICEADDED, pygame.CONTROLLERDEVICEREMOVED):
            self.refresh()

    def names(self) -> list[str]:
        return [pad.name for pad in self.pads]

    def zoom_stick(self) -> float:
        """The right stick's vertical push, -1 (up) .. +1 (down), 0 inside the
        deadzone; the strongest of all pads."""
        return max((zoom_axis(pad.get_axis) for pad in self.pads), key=abs, default=0.0)

    def poll(self) -> tuple[list[tuple[frozenset[Button], frozenset[Button]]], frozenset[int]]:
        """Per pad (held, pressed since the last poll), and the MENU buttons
        any pad pressed since the last poll."""
        result = []
        menu: set[int] = set()
        for k, pad in enumerate(self.pads):
            held = held_buttons(pad.get_button, pad.get_axis)
            result.append((held, held - self._held[k]))
            self._held[k] = held
            down = frozenset(code for code in MENU if pad.get_button(code))
            menu |= down - self._menu[k]
            self._menu[k] = down
        return result, frozenset(menu)
