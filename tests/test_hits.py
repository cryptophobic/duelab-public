import pytest
from helpers import at, canonical, mirror, mirror_events, random_play

from duelab.core import pcg
from duelab.core.events import Blocked, Event, Feinted, Hit, Parried
from duelab.core.moves import DEFAULT_MOVESET, HEAVY, JAB
from duelab.core.state import Config, Fighter, State
from duelab.core.step import Action, do_move, step

A = Action
CFG = Config()
JAB_I = DEFAULT_MOVESET.index(JAB)
HEAVY_I = DEFAULT_MOVESET.index(HEAVY)
HP = CFG.max_hp
ST = CFG.max_stamina


def run(state: State, actions: list[tuple[int, int]]) -> tuple[State, list[tuple[Event, ...]]]:
    log = []
    for a in actions:
        state, events = step(state, a)
        log.append(events)
    return state, log


def jab_then_idle(n: int) -> list[tuple[int, int]]:
    return [(do_move(JAB_I), A.IDLE)] + [(A.IDLE, A.IDLE)] * (n - 1)


def test_jab_hits_on_first_active_frame() -> None:
    s, log = run(at(1000, 1000 + JAB.range), jab_then_idle(JAB.startup + 1))
    assert all(events == () for events in log[: JAB.startup])
    assert log[JAB.startup] == (Hit(attacker=0, move=JAB_I, damage=JAB.damage),)
    defender = s.fighters[1]
    assert defender.hp == HP - JAB.damage
    assert defender.stun == JAB.hitstun


@pytest.mark.parametrize("gap, hits", [(JAB.range, True), (JAB.range + 1, False)])
def test_range_boundary(gap: int, hits: bool) -> None:
    s, log = run(at(1000, 1000 + gap), jab_then_idle(JAB.total))
    assert any(log) == hits
    assert s.fighters[1].hp == (HP - JAB.damage if hits else HP)


def test_multi_frame_active_hits_once() -> None:
    assert HEAVY.active > 1
    s, log = run(at(1000, 1000 + HEAVY.range), [(do_move(HEAVY_I), A.IDLE)] + [(A.IDLE, A.IDLE)] * HEAVY.total)
    assert sum(len(events) for events in log) == 1
    assert s.fighters[1].hp == HP - HEAVY.damage


def test_hit_interrupts_defenders_move() -> None:
    # Player 0 jabs a frame earlier: its jab lands during player 1's jab startup.
    actions = [(do_move(JAB_I), A.IDLE), (A.IDLE, do_move(JAB_I))] + [(A.IDLE, A.IDLE)] * (JAB.startup - 1)
    s, log = run(at(1000, 1000 + JAB.range), actions)
    assert log[JAB.startup] == (Hit(0, JAB_I, JAB.damage),)
    defender = s.fighters[1]
    assert defender.move is None and defender.stun == JAB.hitstun
    assert s.fighters[0].hp == HP


def test_a_jab_only_chips_an_armored_heavy_which_lands() -> None:
    # Both start on the same frame; the jab lands in heavy's startup but heavy has armor.
    assert HEAVY.armor and not JAB.armor
    actions = [(do_move(JAB_I), do_move(HEAVY_I))] + [(A.IDLE, A.IDLE)] * HEAVY.startup
    s, log = run(at(1000, 1000 + JAB.range), actions)
    assert log[JAB.startup] == (Hit(0, JAB_I, JAB.damage, armored=True),)
    assert log[HEAVY.startup] == (Hit(1, HEAVY_I, HEAVY.damage),)  # the heavy went on and landed
    assert s.fighters[0].stun == HEAVY.hitstun and s.fighters[1].hp == HP - JAB.damage


def test_a_heavy_started_earlier_interrupts_a_heavy() -> None:
    actions = [(do_move(HEAVY_I), A.IDLE), (A.IDLE, do_move(HEAVY_I))] + [(A.IDLE, A.IDLE)] * (HEAVY.startup - 1)
    s, log = run(at(1000, 1000 + HEAVY.range), actions)
    assert log[HEAVY.startup] == (Hit(0, HEAVY_I, HEAVY.damage),)
    assert s.fighters[1].move is None and s.fighters[1].stun == HEAVY.hitstun


def test_heavy_recovery_has_no_armor() -> None:
    whiffing = Fighter(1000 + JAB.range, HP, ST, move=HEAVY_I, move_frame=HEAVY.startup + HEAVY.active + 1)
    s = State(0, (Fighter(1000, HP, ST, move=JAB_I, move_frame=JAB.startup), whiffing), pcg.seed(0))
    s, events = step(s, (A.IDLE, A.IDLE))
    assert events == (Hit(0, JAB_I, JAB.damage),)
    assert s.fighters[1].move is None and s.fighters[1].stun == JAB.hitstun


def test_simultaneous_hits_trade() -> None:
    s, log = run(at(1000, 1000 + JAB.range), [(do_move(JAB_I), do_move(JAB_I))] + [(A.IDLE, A.IDLE)] * JAB.startup)
    assert log[JAB.startup] == (Hit(0, JAB_I, JAB.damage), Hit(1, JAB_I, JAB.damage))
    for f in s.fighters:
        assert f.hp == HP - JAB.damage
        assert f.move is None and f.stun == JAB.hitstun


def test_hitstun_blocks_actions_for_exactly_hitstun_frames() -> None:
    s, _ = run(at(1000, 1000 + JAB.range), jab_then_idle(JAB.startup + 1))
    x_before = s.fighters[1].x
    for _ in range(JAB.hitstun):
        s, _ = step(s, (A.IDLE, A.FORWARD))
        assert s.fighters[1].x == x_before
    assert s.fighters[1].stun == 0
    s, _ = step(s, (A.IDLE, A.FORWARD))
    assert s.fighters[1].x == x_before - CFG.walk_forward


def test_opponent_walking_into_active_frame_gets_hit() -> None:
    # Out of range at start; the defender walks in during startup.
    gap = JAB.range + JAB.startup * CFG.walk_forward
    s, log = run(at(1000, 1000 + gap), [(do_move(JAB_I), A.FORWARD)] * (JAB.startup + 1))
    assert log[JAB.startup] == (Hit(0, JAB_I, JAB.damage),)


def test_whiff_is_punishable_in_recovery() -> None:
    # Heavy whiffs just out of range; defender steps in and jabs the recovery.
    s, log = run(at(1000, 1000 + HEAVY.range + 1), [(do_move(HEAVY_I), A.IDLE)] + [(A.IDLE, A.IDLE)] * (HEAVY.startup + HEAVY.active))
    assert not any(log)
    s, log = run(s, [(A.IDLE, A.FORWARD)] * 4 + [(A.IDLE, do_move(JAB_I))] + [(A.IDLE, A.IDLE)] * JAB.startup)
    assert log[-1] == (Hit(1, JAB_I, JAB.damage),)
    assert s.fighters[0].stun == JAB.hitstun


def test_hp_floors_at_zero() -> None:
    s, _ = run(at(1000, 1000 + JAB.range, hp=1), jab_then_idle(JAB.startup + 1))
    assert s.fighters[1].hp == 0


@pytest.mark.parametrize("seed", range(5))
def test_mirror_symmetry_of_events(seed: int) -> None:
    for s, (a0, a1) in random_play(seed, frames=500):
        _, events = step(s, (a0, a1))
        _, mirrored = step(mirror(s), (a1, a0))
        assert canonical(mirrored) == mirror_events(events)


def test_random_play_produces_every_outcome() -> None:
    # Sanity check that the property tests actually exercise every outcome.
    # Some seeds never close the distance, so look across several.
    kinds = {type(e) for seed in range(10) for s, a in random_play(seed, 3000) for e in step(s, a)[1]}
    assert kinds == {Hit, Blocked, Parried, Feinted}