"""Viewer animation mapping (pure logic) and, if the art is present, sprite loading."""

import os
from dataclasses import replace
from pathlib import Path

import pytest
from helpers import at

from duelab.core.events import Event
from duelab.core.moves import DEFAULT_MOVESET, HEAVY, JAB, PARRY, RIPOSTE
from duelab.core.state import Config, State
from duelab.core.step import Action, do_move, step
from duelab.viewer.animation import MOVE_ANIMS, SHEET_FRAMES, Animator, Pose, pick

A = Action
CFG = Config()
JAB_I = DEFAULT_MOVESET.index(JAB)
HEAVY_I = DEFAULT_MOVESET.index(HEAVY)
PARRY_I = DEFAULT_MOVESET.index(PARRY)
IDLE2 = (A.IDLE, A.IDLE)
ART = Path(__file__).resolve().parent.parent / "assets" / "sprites" / "craftpix"  # gitignored


@pytest.mark.parametrize(
    "n_anim, n_core, expected",
    [
        (4, 1, [3]),  # one core frame: the last
        (4, 2, [0, 3]),  # two: first and last
        (3, 3, [0, 1, 2]),
        (5, 3, [0, 2, 4]),  # fewer core frames: skip evenly
        (2, 4, [0, 0, 1, 1]),  # more core frames: hold evenly
        (1, 5, [0, 0, 0, 0, 0]),
    ],
)
def test_pick_stretch_rule(n_anim: int, n_core: int, expected: list[int]) -> None:
    assert [pick(n_anim, n_core, k) for k in range(n_core)] == expected


@pytest.mark.parametrize("n_anim", range(1, 9))
@pytest.mark.parametrize("n_core", range(2, 30))
def test_pick_keeps_first_and_last_and_never_goes_back(n_anim: int, n_core: int) -> None:
    frames = [pick(n_anim, n_core, k) for k in range(n_core)]
    assert frames[0] == 0 and frames[-1] == n_anim - 1
    assert frames == sorted(frames)


class Run:
    """Steps the core and feeds the animator, like the viewer does."""

    def __init__(self, state: State) -> None:
        self.state = state
        self.animator = Animator(CFG, state)

    def go(self, actions: tuple[int, int], n: int = 1) -> tuple[Event, ...]:
        events: tuple[Event, ...] = ()
        for _ in range(n):
            self.state, events = step(self.state, actions)
            self.animator.observe(self.state, events)
        return events

    def pose(self, i: int) -> Pose | None:
        return self.animator.pose(self.state, i)


def test_every_mapped_sheet_has_a_frame_count_and_valid_indices() -> None:
    for anim in MOVE_ANIMS.values():
        n = SHEET_FRAMES[anim.sheet]
        for seg in (anim.startup, anim.active, anim.recovery):
            assert seg and all(0 <= k < n for k in seg)


def test_jab_phases_map_to_attack_2_segments() -> None:
    r = Run(at(1000, 2000))
    poses = []
    r.go((do_move(JAB_I), A.IDLE))
    poses.append(r.pose(0))
    for _ in range(JAB.total - 1):
        r.go(IDLE2)
        poses.append(r.pose(0))
    # startup 3 -> frame 0, active 1 -> frame 1, recovery 4 -> frame 2
    assert poses == [("Attack_2", k) for k in [0, 0, 0, 1, 2, 2, 2, 2]]


def test_heavy_strike_frame_is_shown_exactly_on_active_frames() -> None:
    r = Run(at(1000, 2000))
    r.go((do_move(HEAVY_I), A.IDLE))
    shown = [r.pose(0)]
    for _ in range(HEAVY.total - 1):
        r.go(IDLE2)
        shown.append(r.pose(0))
    strike = MOVE_ANIMS["heavy"].active[-1]
    active = [k for k, p in enumerate(shown, start=1) if p == ("Power_punch_2", strike)]
    assert active == list(range(HEAVY.startup + 1, HEAVY.startup + HEAVY.active + 1))


def test_hit_plays_hurt_over_hitstun() -> None:
    r = Run(at(1000, 1000 + JAB.range))
    r.go((do_move(JAB_I), A.IDLE), JAB.startup + 1)
    shown = [r.pose(1)]
    for _ in range(JAB.hitstun):
        r.go(IDLE2)
        shown.append(r.pose(1))
    assert [s for s, _ in shown] == ["Hurt"] * (JAB.hitstun + 1)
    assert shown[0][1] == 0 and shown[-1][1] == SHEET_FRAMES["Hurt"] - 1
    r.go(IDLE2)
    assert r.pose(1) is not None and r.pose(1)[0] == "Fighting_Stance"


def test_block_and_parry_stuns_use_their_sheets() -> None:
    r = Run(at(1000, 1000 + JAB.range))
    r.go((do_move(JAB_I), A.BLOCK), JAB.startup + 1)
    assert r.pose(1) == ("Blow_to_shield", 0)
    r = Run(at(1000, 1000 + JAB.range))
    r.go((do_move(JAB_I), do_move(PARRY_I)))
    r.go(IDLE2, JAB.startup)
    assert r.pose(0) == ("Stunned", 0)


def test_riposte_uses_its_own_animation() -> None:
    r = Run(at(1000, 1000 + JAB.range))
    r.go((do_move(JAB_I), do_move(PARRY_I)))
    r.go(IDLE2, JAB.startup)
    r.go((A.IDLE, do_move(JAB_I)))
    assert r.pose(1) is not None and r.pose(1)[0] == MOVE_ANIMS[RIPOSTE.name].sheet


def test_block_walk_and_stance() -> None:
    r = Run(at(1000, 2000))
    r.go((A.BLOCK, A.IDLE))
    assert r.pose(0) == ("Defense", 0)
    assert r.pose(1) is not None and r.pose(1)[0] == "Fighting_Stance"
    r.go((A.FORWARD, A.BACK))
    fwd, back = r.pose(0), r.pose(1)
    assert fwd is not None and back is not None
    assert fwd[0] == back[0] == "Walk"
    assert back[1] == SHEET_FRAMES["Walk"] - 1 - fwd[1]  # walking back plays in reverse


def test_knockout_plays_dead_once() -> None:
    r = Run(at(1000, 1000 + JAB.range, hp=JAB.damage))
    r.go((do_move(JAB_I), A.IDLE), JAB.startup + 1)
    assert r.state.outcome is not None
    assert r.pose(1) == ("Dead", 0)
    for _ in range(100):
        r.animator.tick_after_end()
    assert r.pose(1) == ("Dead", SHEET_FRAMES["Dead"] - 1)


def test_move_without_art_falls_back() -> None:
    odd = replace(JAB, name="kick")
    cfg = Config(movesets=((odd, *DEFAULT_MOVESET[1:]), DEFAULT_MOVESET))
    s, events = step(at(1000, 2000), (do_move(0), A.IDLE), cfg)
    animator = Animator(cfg, s)
    assert animator.pose(s, 0) is None


@pytest.mark.skipif(not ART.is_dir(), reason="sprite art is not in the repo (license)")
def test_sprites_load_and_draw() -> None:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    pygame = pytest.importorskip("pygame")
    from duelab.viewer.app import HEIGHT, WIDTH, Viewer
    from duelab.viewer.players import RandomDummy
    from duelab.viewer.spritesheet import SpriteSet

    pygame.init()
    try:
        sprites = SpriteSet(ART)
        cfg = Config(time_limit=400)
        viewer = Viewer(cfg, 3, (None, RandomDummy(3, 3)), sprites)
        surf = pygame.Surface((WIDTH, HEIGHT))
        font = pygame.font.Font(None, 22)
        empty: frozenset = frozenset()
        for _ in range(cfg.time_limit + 20):
            viewer.frame((empty, empty), (empty, empty))
            viewer.draw(surf, font, 60, False)
    finally:
        pygame.quit()



def test_a_knockback_hit_staggers_and_back_to_the_feet() -> None:
    from duelab.viewer.animation import STAGGER

    r = Run(at(1000, 1000 + HEAVY.range))
    r.go((do_move(HEAVY_I), A.IDLE), HEAVY.startup + 1)
    shown = [r.pose(1)]
    for _ in range(HEAVY.hitstun):
        r.go(IDLE2)
        shown.append(r.pose(1))
    assert {s for s, _ in shown} == {"Falling"}
    assert shown[0][1] == STAGGER[0] and shown[-1][1] == STAGGER[-1]
    r.go(IDLE2)
    assert r.pose(1) is not None and r.pose(1)[0] == "Fighting_Stance"


def test_a_knockout_by_a_knockback_hit_falls_and_lies() -> None:
    r = Run(at(1000, 1000 + HEAVY.range, hp=HEAVY.damage))
    r.go((do_move(HEAVY_I), A.IDLE), HEAVY.startup + 1)
    assert r.state.outcome is not None and r.pose(1) == ("Falling", 0)
    for _ in range(100):
        r.animator.tick_after_end()
    assert r.pose(1) == ("Falling", SHEET_FRAMES["Falling"] - 1)


def test_art_without_the_falling_sheet_shows_hurt_and_dead() -> None:
    from duelab.viewer.spritesheet import OPTIONAL

    assert OPTIONAL["Falling"](2) == ("Hurt", 2)
    assert OPTIONAL["Falling"](SHEET_FRAMES["Falling"] - 1) == ("Dead", SHEET_FRAMES["Dead"] - 1)
