"""Viewer: controls are tested directly; rendering is a headless smoke test."""

import os
from pathlib import Path

import pytest

from duelab.core.events import Blocked, Event, Feinted, Hit, Parried
from duelab.core.state import Config
from duelab.core.step import MOVE_BASE, Action, do_move
from duelab.viewer.controls import BUFFER_FRAMES, MOVE_BUTTONS, Button, Controller

B = Button
NONE: frozenset[Button] = frozenset()


def press(*buttons: Button) -> frozenset[Button]:
    return frozenset(buttons)


@pytest.mark.parametrize(
    "player, button, action",
    [(0, B.RIGHT, Action.FORWARD), (0, B.LEFT, Action.BACK), (1, B.LEFT, Action.FORWARD), (1, B.RIGHT, Action.BACK)],
)
def test_screen_direction_maps_to_facing(player: int, button: Button, action: Action) -> None:
    assert Controller(player, 3).action(press(button), NONE, free=True) == action


def test_screen_direction_follows_the_opponent_after_changing_places() -> None:
    # player 0 now on the right: the opponent is to its left
    assert Controller(0, 3).action(press(B.LEFT), NONE, free=True, direction=-1) == Action.FORWARD


def test_opposite_directions_cancel_and_block_wins_over_walk() -> None:
    c = Controller(0, 3)
    assert c.action(press(B.LEFT, B.RIGHT), NONE, free=True) == Action.IDLE
    assert c.action(press(B.BLOCK, B.RIGHT), NONE, free=True) == Action.BLOCK


def test_move_press_when_free_fires_at_once() -> None:
    c = Controller(0, 3)
    assert c.action(NONE, press(B.MOVE_2), free=True) == do_move(1)
    assert c.action(NONE, NONE, free=True) == Action.IDLE  # not repeated


def test_move_press_when_busy_is_buffered() -> None:
    c = Controller(0, 3)
    c.action(NONE, press(B.MOVE_1), free=False)
    for _ in range(BUFFER_FRAMES - 2):
        assert c.action(NONE, NONE, free=False) == Action.IDLE
    assert c.action(NONE, NONE, free=True) == do_move(0)


def test_buffer_expires() -> None:
    c = Controller(0, 3)
    c.action(NONE, press(B.MOVE_1), free=False)
    for _ in range(BUFFER_FRAMES):
        c.action(NONE, NONE, free=False)
    assert c.action(NONE, NONE, free=True) == Action.IDLE


def test_feint_only_while_busy() -> None:
    c = Controller(0, 3)
    assert c.action(NONE, press(B.FEINT), free=False) == Action.FEINT
    assert c.action(NONE, press(B.FEINT), free=True) == Action.IDLE


def test_move_buttons_beyond_moveset_are_ignored() -> None:
    c = Controller(0, 2)
    assert c.action(NONE, press(B.MOVE_3), free=True) == Action.IDLE


def test_headless_render_smoke() -> None:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    pygame = pytest.importorskip("pygame")
    from duelab.viewer.app import HEIGHT, WIDTH, Viewer
    from duelab.viewer.players import RandomDummy

    pygame.init()
    try:
        cfg = Config(time_limit=600)
        surf = pygame.Surface((WIDTH, HEIGHT))
        font = pygame.font.Font(None, 22)
        viewer = Viewer(cfg, seed=1, players=(None, RandomDummy(1, len(cfg.movesets[1]))))
        p0 = RandomDummy(2, len(cfg.movesets[0]))
        seen_events = 0
        for _ in range(cfg.time_limit + 10):
            # Drive player 0 through the controller with random button presses.
            a, _ = p0.act(viewer.state)
            pressed = press(MOVE_BUTTONS[a - MOVE_BASE]) if a >= MOVE_BASE else NONE
            if a == Action.FEINT:
                pressed = press(B.FEINT)
            held = {Action.BLOCK: press(B.BLOCK), Action.FORWARD: press(B.RIGHT), Action.BACK: press(B.LEFT)}.get(a, NONE)
            viewer.frame((held, NONE), (pressed, NONE))
            viewer.draw(surf, font, tps=15, paused=False)
            seen_events = max(seen_events, len(viewer.log))
        assert viewer.state.outcome is not None
        assert seen_events > 0
    finally:
        pygame.quit()


@pytest.mark.parametrize(
    "event",
    [Hit(0, 0, 5), Hit(1, 1, 24, crit=True, riposte=True), Hit(0, 0, 5, desperate=True),
     Blocked(1, 0, 1), Blocked(1, 0, 1, debt=3), Parried(0, 1), Feinted(1, 1)],
)
def test_every_event_kind_is_described(event: Event) -> None:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    pytest.importorskip("pygame")
    from duelab.viewer.app import describe

    text = describe(event, Config())
    assert text.startswith(f"P{event.attacker} ")


class _NoWaitClock:
    def tick(self, fps: int = 0) -> int:
        return 0


@pytest.mark.parametrize("static", [False, True])
def test_static_camera_shows_whole_arena(static: bool) -> None:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    pygame = pytest.importorskip("pygame")
    from duelab.viewer.app import HEIGHT, MARGIN, WIDTH, Viewer
    from duelab.viewer.players import IdleDummy

    pygame.init()
    try:
        cfg = Config()
        viewer = Viewer(cfg, seed=0, players=(None, IdleDummy()), static_camera=static)
        viewer.draw(pygame.Surface((WIDTH, HEIGHT)), pygame.font.Font(None, 22), tps=15, paused=False)
        whole = viewer._sx(0) == MARGIN and viewer._sx(cfg.arena_width) == WIDTH - MARGIN
        # Fighters start 6 steps apart: the follow camera zooms in, the static one doesn't.
        assert whole == static
    finally:
        pygame.quit()


@pytest.mark.parametrize("players", [
    ["--p1", "idle"],
    ["--p0", "bots/turtle.json", "--p1", "bots/aggressor.json"],
])
def test_main_loop_runs_headless(monkeypatch: pytest.MonkeyPatch, players: list[str]) -> None:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    pygame = pytest.importorskip("pygame")
    from duelab.viewer import app

    keys = [pygame.K_g, pygame.K_p, pygame.K_n, pygame.K_p, pygame.K_EQUALS, pygame.K_MINUS, pygame.K_r]
    script = [[pygame.event.Event(pygame.KEYDOWN, key=k)] for k in keys] + [[]] * 5
    script.append([pygame.event.Event(pygame.QUIT)])
    calls = iter(script)
    monkeypatch.setattr(pygame.event, "get", lambda: next(calls))
    monkeypatch.setattr(pygame.time, "Clock", _NoWaitClock)
    monkeypatch.chdir(Path(__file__).resolve().parent.parent)
    app.main([*players, "--tps", "15", "--static-camera"])
    assert next(calls, None) is None  # the whole script was consumed


BOTS = Path(__file__).resolve().parent.parent / "bots"


def test_make_players_kinds_and_movesets() -> None:
    from duelab.viewer.players import BotPlayer, IdleDummy, RandomDummy, make_players

    cfg, players = make_players(("human", "random"), seed=0, base=Config())
    assert players[0] is None and isinstance(players[1], RandomDummy)
    cfg, players = make_players((str(BOTS / "turtle.json"), "idle"), seed=0, base=Config(max_hp=50))
    assert isinstance(players[0], BotPlayer) and isinstance(players[1], IdleDummy)
    assert cfg.movesets[0] == players[0].spec.moveset and cfg.max_hp == 50
    with pytest.raises(ValueError, match="expected human"):
        make_players(("human", "robot"), seed=0, base=Config())


def test_help_names_non_human_players() -> None:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    pytest.importorskip("pygame")
    from duelab.viewer.app import help_lines
    from duelab.viewer.players import make_players

    cfg, players = make_players(("human", str(BOTS / "aggressor.json")), seed=0, base=Config())
    lines = help_lines(cfg, players)
    assert lines[0].startswith("P0: A/D move") and lines[1] == "P1: bot aggressor"


def test_bot_vs_bot_in_viewer_matches_the_match_loop() -> None:
    # The viewer must play exactly the round duelab.bot.match plays: same
    # RNG order, same memories, same states frame for frame.
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    pytest.importorskip("pygame")
    from duelab.bot.match import play
    from duelab.bot.spec import load_botspec
    from duelab.viewer.app import Viewer
    from duelab.viewer.players import make_players

    files = (str(BOTS / "counterpuncher.json"), str(BOTS / "aggressor.json"))
    base = Config(time_limit=800)
    cfg, players = make_players(files, seed=4, base=base)
    viewer = Viewer(cfg, seed=4, players=players)
    seen = []
    while viewer.state.outcome is None:
        viewer.frame((NONE, NONE), (NONE, NONE))
        seen.append(viewer.state)
    specs = (load_botspec(Path(files[0])), load_botspec(Path(files[1])))
    assert seen == [frame.state for frame in play(specs, seed=4, base=base)]


def test_viewer_restart_resets_bots() -> None:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    pytest.importorskip("pygame")
    from duelab.viewer.app import Viewer
    from duelab.viewer.players import make_players

    cfg, players = make_players((str(BOTS / "turtle.json"), "random"), seed=2, base=Config())
    viewer = Viewer(cfg, seed=2, players=players)
    first = []
    for _ in range(200):
        viewer.frame((NONE, NONE), (NONE, NONE))
        first.append(viewer.state)
    viewer.restart()
    again = []
    for _ in range(200):
        viewer.frame((NONE, NONE), (NONE, NONE))
        again.append(viewer.state)
    assert again == first


def test_positions_interpolate_between_ticks() -> None:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    pytest.importorskip("pygame")
    from duelab.viewer.app import Viewer
    from duelab.viewer.players import IdleDummy

    viewer = Viewer(Config(), seed=0, players=(None, IdleDummy()))
    x_before = viewer.state.fighters[0].x
    viewer.frame((press(B.RIGHT), NONE), (NONE, NONE))
    x_after = viewer.state.fighters[0].x
    assert x_after > x_before
    viewer.alpha = 0.0
    assert viewer._x(0) == x_before
    viewer.alpha = 0.5
    assert viewer._x(0) == pytest.approx((x_before + x_after) / 2)
    viewer.alpha = 1.0
    assert viewer._x(0) == x_after


class _SlowClock:
    """Each display frame takes 100 ms: at 15 ticks/s that is 1.5 ticks."""

    def tick(self, fps: int = 0) -> int:
        return 100


def test_ticks_follow_wall_time_not_display_frames(monkeypatch: pytest.MonkeyPatch) -> None:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    pygame = pytest.importorskip("pygame")
    from duelab.viewer import app

    ticks = []
    real_frame = app.Viewer.frame

    def counting_frame(self: app.Viewer, held: object, pressed: object) -> None:
        ticks.append(1)
        real_frame(self, held, pressed)  # type: ignore[arg-type]

    calls = iter([[]] * 20 + [[pygame.event.Event(pygame.QUIT)]])
    monkeypatch.setattr(pygame.event, "get", lambda: next(calls))
    monkeypatch.setattr(pygame.time, "Clock", _SlowClock)
    monkeypatch.setattr(app.Viewer, "frame", counting_frame)
    app.main(["--p1", "idle", "--tps", "15"])
    # 21 loop passes (the QUIT pass finishes too); the first has dt = 0, the
    # other 20 x 100 ms = 2 s -> 30 ticks at 15 ticks/s, whatever the FPS
    assert len(ticks) == 30


def test_a_human_can_carry_a_heavy_shield() -> None:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    pytest.importorskip("pygame")
    from duelab.core.moves import HEAVY_SHIELD, LIGHT_SHIELD, LOADOUTS
    from duelab.viewer.players import make_players

    cfg, players = make_players(("human:heavy", str(BOTS / "aggressor_heavy.json")), seed=0, base=Config())
    assert players[0] is None
    assert cfg.shields == (HEAVY_SHIELD, HEAVY_SHIELD) and cfg.movesets[0] == LOADOUTS["heavy"][0]
    cfg, _ = make_players(("human", "idle:light"), seed=0, base=Config())
    assert cfg.shields == (LIGHT_SHIELD, LIGHT_SHIELD)


@pytest.mark.parametrize("button", [B.BLOCK, B.ROLL, B.MOVE_3])
def test_a_defence_pressed_while_busy_feints_then_follows(button: Button) -> None:
    c = Controller(0, 5, rolls=(3, 4))
    held = press(button)
    assert c.action(held, held, free=False) == Action.FEINT
    expected = {B.BLOCK: Action.BLOCK, B.ROLL: do_move(3), B.MOVE_3: do_move(2)}[button]
    assert c.action(held if button == B.BLOCK else NONE, NONE, free=True) == expected


def test_an_attack_pressed_while_busy_is_only_buffered() -> None:
    c = Controller(0, 5, rolls=(3, 4))
    assert c.action(NONE, press(B.MOVE_1), free=False) == Action.IDLE
    assert c.action(NONE, NONE, free=True) == do_move(0)


def test_the_right_stick_zooms_a_static_camera_within_its_limits() -> None:
    from dataclasses import replace

    from duelab.viewer.app import FIT_PAD, MARGIN, WIDTH, Viewer
    from duelab.viewer.players import IdleDummy

    cfg = Config()

    def view(v: Viewer) -> float:
        v._aim_camera()
        return (WIDTH - 2 * MARGIN) / v._px_per_unit

    follow = Viewer(cfg, seed=0, players=(None, IdleDummy()))
    follow.zoom(-1.0, 1.0)
    assert follow.static_view is None  # only the static camera zooms
    v = Viewer(cfg, seed=0, players=(None, IdleDummy()), static_camera=True)
    v.zoom(1.0, 1.0)  # out: no wider than the arena
    assert view(v) == cfg.arena_width
    v.zoom(-1.0, 0.2)
    assert view(v) < cfg.arena_width
    for _ in range(100):  # in: no closer than both fighters fit
        v.zoom(-1.0, 1.0)
    assert view(v) == cfg.start_gap + 2 * FIT_PAD
    # walking apart widens it by itself
    f0, f1 = v.state.fighters
    v.state = v.prev_state = replace(v.state, fighters=(replace(f0, x=500), replace(f1, x=2000)))
    assert view(v) == 1500 + 2 * FIT_PAD


def test_a_knocked_out_fighter_stays_put_after_the_round() -> None:
    # The KO tick pushes the loser back; after it the display must not keep sliding between the last two ticks.
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    pygame = pytest.importorskip("pygame")
    from dataclasses import replace

    from duelab.core.state import Outcome
    from duelab.viewer.app import HEIGHT, WIDTH, Viewer
    from duelab.viewer.players import IdleDummy

    pygame.init()
    try:
        viewer = Viewer(Config(), seed=0, players=(None, IdleDummy()))
        before = viewer.state
        pushed = replace(before.fighters[0], x=before.fighters[0].x - 40, hp=0)
        viewer.prev_state, viewer.state = before, replace(before, fighters=(pushed, before.fighters[1]),
                                                          outcome=Outcome.P1_WINS)
        viewer.frame((NONE, NONE), (NONE, NONE))
        for alpha in (0.0, 0.5, 1.0):
            viewer.alpha = alpha
            assert viewer._x(0) == pushed.x
        viewer.show_help = True
        viewer.draw(pygame.Surface((WIDTH, HEIGHT)), pygame.font.Font(None, 22), tps=15, paused=False)
    finally:
        pygame.quit()


def test_wrap_keeps_lines_within_the_width() -> None:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    pygame = pytest.importorskip("pygame")
    from duelab.viewer.app import wrap

    pygame.init()
    try:
        font = pygame.font.Font(None, 22)
        line = "P0: A/D move  S block  F feint " * 6
        parts = wrap(line, font, 300)
        assert len(parts) > 1 and all(font.size(p)[0] <= 300 for p in parts)
        assert " ".join(parts).split() == line.split()
    finally:
        pygame.quit()
