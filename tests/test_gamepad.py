import os

import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
pygame = pytest.importorskip("pygame")

from duelab.core.step import Action  # noqa: E402
from duelab.viewer.controls import Button, Controller  # noqa: E402
from duelab.viewer.gamepad import STICK_DEADZONE, TRIGGER_PRESS, Gamepads, held_buttons, zoom_axis  # noqa: E402

AXES = {pygame.CONTROLLER_AXIS_LEFTX: 0, pygame.CONTROLLER_AXIS_TRIGGERLEFT: 0, pygame.CONTROLLER_AXIS_TRIGGERRIGHT: 0}


def held(buttons: set[int] = frozenset(), **axes: int) -> frozenset[Button]:
    values = AXES | {getattr(pygame, f"CONTROLLER_AXIS_{k.upper()}"): v for k, v in axes.items()}
    return held_buttons(lambda b: b in buttons, lambda a: values.get(a, 0))


def test_the_layout_is_elden_rings() -> None:
    assert held({pygame.CONTROLLER_BUTTON_RIGHTSHOULDER}) == {Button.MOVE_1}  # R1: jab
    assert held(triggerright=TRIGGER_PRESS) == {Button.MOVE_2}  # R2: heavy
    assert held({pygame.CONTROLLER_BUTTON_LEFTSHOULDER}) == {Button.BLOCK}  # L1
    assert held(triggerleft=TRIGGER_PRESS) == {Button.MOVE_3}  # L2: parry / shield strike
    assert held({pygame.CONTROLLER_BUTTON_B}) == {Button.ROLL}  # circle
    for free_button in (pygame.CONTROLLER_BUTTON_X, pygame.CONTROLLER_BUTTON_Y, pygame.CONTROLLER_BUTTON_A):
        assert held({free_button}) == frozenset()


def test_dpad_and_stick_walk_past_the_deadzone() -> None:
    assert held({pygame.CONTROLLER_BUTTON_DPAD_LEFT}) == {Button.LEFT}
    assert held(leftx=-STICK_DEADZONE) == {Button.LEFT}
    assert held(leftx=STICK_DEADZONE) == {Button.RIGHT}
    assert held(leftx=STICK_DEADZONE - 1) == frozenset()


def test_the_right_stick_zooms_past_the_deadzone() -> None:
    def stick(y: int) -> float:
        return zoom_axis(lambda a: y if a == pygame.CONTROLLER_AXIS_RIGHTY else 0)

    assert stick(STICK_DEADZONE - 1) == 0.0
    assert stick(-32768) == -1.0 and stick(32767) == 1.0


def test_half_a_pull_presses_a_trigger() -> None:
    assert held(triggerleft=TRIGGER_PRESS - 1, triggerright=TRIGGER_PRESS - 1) == frozenset()


def test_block_pressed_in_a_heavy_is_a_feint() -> None:
    l1 = held({pygame.CONTROLLER_BUTTON_LEFTSHOULDER})
    assert Controller(0, 3).action(l1, l1, free=False) == Action.FEINT
    assert Controller(0, 3).action(l1, l1, free=True) == Action.BLOCK


def test_a_pad_press_goes_through_the_same_controller() -> None:
    # The pad gives Buttons; the controller turns them into the same action as keys.
    c = Controller(0, 3)
    jab = held({pygame.CONTROLLER_BUTTON_RIGHTSHOULDER})
    assert c.action(jab, jab, free=True) == Controller(0, 3).action(frozenset({Button.MOVE_1}),
                                                                    frozenset({Button.MOVE_1}), free=True)


def test_poll_reports_each_connected_pad() -> None:
    # Usually no pads here; with one plugged in, it shows up as a row.
    pygame.init()
    pads = Gamepads()
    rows, _ = pads.poll()
    assert len(rows) == len(pads.names())
    pygame.quit()


def test_help_lists_connected_pads() -> None:
    from duelab.core.state import Config
    from duelab.viewer.app import help_lines

    assert not any(line.startswith("pad:") for line in help_lines(Config(), (None, None)))
    assert any("DualSense" in line for line in help_lines(Config(), (None, None), ["DualSense Wireless Controller"]))


class FakePad:
    def __init__(self) -> None:
        self.name = "fake"
        self.down: set[int] = set()

    def get_button(self, code: int) -> bool:
        return code in self.down

    def get_axis(self, code: int) -> int:
        return 0


def test_menu_buttons_count_once_per_press() -> None:
    from duelab.viewer.gamepad import NEW_ROUND, PAUSE, QUIT

    pygame.init()
    pads, pad = Gamepads(), FakePad()
    pads.pads, pads._held, pads._menu = [pad], [frozenset()], [frozenset()]  # type: ignore[list-item]
    pad.down = {NEW_ROUND, PAUSE}
    assert pads.poll()[1] == {NEW_ROUND, PAUSE}
    assert pads.poll()[1] == frozenset()  # still held: not pressed again
    pad.down = {QUIT}
    assert pads.poll()[1] == {QUIT}
    pygame.quit()
