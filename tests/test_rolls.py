"""Rolls: invulnerable frames, travel, passing the opponent, stopping in front."""

from dataclasses import replace

import pytest
from helpers import canonical, mirror, mirror_events, random_play, reflected

from duelab.core import pcg
from duelab.core.events import Dodged, Hit
from duelab.core.moves import HEAVY, JAB, LOADOUTS, RIPOSTE, ROLL_BACK, ROLL_FORWARD, RollSpec
from duelab.core.state import Config, Fighter, State, facing
from duelab.core.step import Action, do_move, step

A = Action
MOVES, SHIELD = LOADOUTS["light"]
CFG = Config(movesets=(MOVES, MOVES))
JAB_I, HEAVY_I = 0, 1
FWD_I, BACK_I = MOVES.index(ROLL_FORWARD), MOVES.index(ROLL_BACK)
HP = ST = 100
MOVING = ROLL_FORWARD.startup + ROLL_FORWARD.active


def duel(f0: Fighter, f1: Fighter) -> State:
    return State(0, (f0, f1), pcg.seed(0))


def run(s: State, actions: list[tuple[int, int]]) -> tuple[State, list[tuple[object, ...]]]:
    log = []
    for a in actions:
        s, events = step(s, a, CFG)
        log.append(events)
    return s, log


def roll(s: State, index: int, opponent: int = A.IDLE) -> tuple[State, list[tuple[object, ...]]]:
    """Player 0 rolls; the whole roll and one free frame after it."""
    return run(s, [(do_move(index), opponent)] + [(A.IDLE, opponent)] * ROLL_FORWARD.total)


def test_roll_data_is_checked() -> None:
    with pytest.raises(ValueError, match="direction"):
        RollSpec("r", startup=1, active=1, recovery=0, stamina_cost=1, direction=0, distance=100)
    assert ROLL_FORWARD.travelled(MOVING) == ROLL_FORWARD.distance == ROLL_FORWARD.travelled(ROLL_FORWARD.total)


def test_a_back_roll_travels_its_distance_and_costs_its_stamina() -> None:
    s, _ = roll(duel(Fighter(1000, HP, ST), Fighter(1200, HP, ST)), BACK_I)
    me = s.fighters[0]
    assert me.x == 1000 - ROLL_BACK.distance and me.move is None
    assert me.stamina == ST - ROLL_BACK.stamina_cost + 1  # one free frame of regen after it


def test_a_back_roll_stops_at_the_wall() -> None:
    s, _ = roll(duel(Fighter(100, HP, ST), Fighter(300, HP, ST)), BACK_I)
    assert s.fighters[0].x == 0


def test_a_forward_roll_passes_a_close_opponent_and_both_face_each_other() -> None:
    s, log = roll(duel(Fighter(1000, HP, ST), Fighter(1150, HP, ST)), FWD_I)
    me, opp = s.fighters
    assert me.x == 1000 + ROLL_FORWARD.distance and me.x - opp.x >= CFG.min_gap
    assert not me.turned and not opp.turned  # the opponent was free: it turned at once
    assert facing(me, opp) == -1 and facing(opp, me) == 1
    assert all(events == () for events in log)


def test_a_forward_roll_that_cant_land_behind_stops_in_front() -> None:
    s, _ = roll(duel(Fighter(1000, HP, ST), Fighter(1250, HP, ST)), FWD_I)
    assert s.fighters[0].x < s.fighters[1].x and s.gap() == CFG.min_gap


def test_a_forward_roll_doesnt_pass_an_opponent_at_the_wall() -> None:
    w = CFG.arena_width
    s, _ = roll(duel(Fighter(w - 150, HP, ST), Fighter(w - 50, HP, ST)), FWD_I)
    assert s.fighters[0].x < s.fighters[1].x and s.gap() >= CFG.min_gap


def test_rolling_through_a_heavy_leaves_its_back_to_the_roller() -> None:
    heavy = Fighter(1150, HP, ST, move=HEAVY_I, move_frame=1)
    s, log = roll(duel(Fighter(1000, HP, ST), heavy), FWD_I)
    me, opp = s.fighters
    assert me.x > opp.x and opp.turned and opp.move == HEAVY_I  # still recovering, back turned
    assert not any(isinstance(e, Hit) for events in log for e in events)  # its heavy struck the air
    while s.fighters[1].move is not None:
        s, _ = step(s, (A.IDLE, A.IDLE), CFG)
    s, _ = step(s, (A.IDLE, A.IDLE), CFG)
    assert not s.fighters[1].turned  # free: turned to face the roller


@pytest.mark.parametrize("frame", range(1, ROLL_BACK.total + 1))
def test_an_attack_on_the_first_frames_passes_through_later_it_hits(frame: int) -> None:
    # A heavy lands on the roll's `frame`; it reaches however far the roll has gone by then.
    heavy = Fighter(1150, HP, ST, move=HEAVY_I, move_frame=HEAVY.startup)
    if frame == 1:
        s, action = duel(Fighter(1000, HP, ST), heavy), do_move(BACK_I)
    else:
        s, action = duel(Fighter(1000, HP, ST, move=BACK_I, move_frame=frame - 1, roll_dir=-1), heavy), A.IDLE
    _, events = step(s, (action, A.IDLE), CFG)
    expected = Dodged(1, HEAVY_I) if frame <= ROLL_BACK.startup else Hit(1, HEAVY_I, HEAVY.damage)
    assert events == (expected,)


def test_a_dodged_attack_can_still_land_on_its_later_active_frame() -> None:
    # heavy: 2 active frames; the roll's last invulnerable frame takes the first
    heavy = Fighter(1000 + HEAVY.range, HP, ST, move=HEAVY_I, move_frame=HEAVY.startup)
    rolling = Fighter(1000, HP, ST, move=FWD_I, move_frame=ROLL_FORWARD.startup - 1, roll_dir=0)
    s, log = run(duel(rolling, heavy), [(A.IDLE, A.IDLE)] * 2)
    assert log[0] == (Dodged(1, HEAVY_I),)
    assert log[1] == (Hit(1, HEAVY_I, HEAVY.damage),)
    assert s.fighters[0].move is None and s.fighters[0].roll_dir == 0  # the roll was interrupted


def test_two_rolls_into_each_other_dont_pass() -> None:
    s, _ = run(duel(Fighter(1000, HP, ST), Fighter(1150, HP, ST)),
               [(do_move(FWD_I), do_move(FWD_I))] + [(A.IDLE, A.IDLE)] * ROLL_FORWARD.total)
    assert s.fighters[0].x < s.fighters[1].x and s.gap() >= CFG.min_gap


def test_a_roll_started_in_debt_exhausts() -> None:
    s, _ = roll(duel(Fighter(1000, HP, 10), Fighter(2000, HP, ST)), BACK_I)
    assert s.fighters[0].exhausted


@pytest.mark.parametrize("seed", range(4))
def test_rolls_keep_the_mirror_symmetry(seed: int) -> None:
    crossed = False
    for s, (a0, a1) in random_play(seed, frames=1500, cfg=CFG):
        nxt, events = step(s, (a0, a1), CFG)
        _, mirrored = step(mirror(s, CFG), (a1, a0), CFG)
        assert canonical(mirrored) == mirror_events(events)
        assert mirror(step(mirror(s, CFG), (a1, a0), CFG)[0], CFG) == nxt
        crossed |= (nxt.fighters[0].x > nxt.fighters[1].x) != (s.fighters[0].x > s.fighters[1].x)
    assert crossed or seed > 0  # random play does pass through at least once


@pytest.mark.parametrize("seed", range(3))
def test_rolls_play_the_same_with_the_players_on_swapped_sides(seed: int) -> None:
    def reflect(state: State) -> State:
        return replace(state, fighters=(reflected(state.fighters[0], CFG), reflected(state.fighters[1], CFG)))

    for s, actions in random_play(seed, frames=1500, cfg=CFG):
        nxt, events = step(s, actions, CFG)
        flipped, flipped_events = step(reflect(s), actions, CFG)
        assert flipped == reflect(nxt) and canonical(flipped_events) == canonical(events)


# --- backstab --------------------------------------------------------------------------


def backstab(defender: Fighter, cfg: Config = CFG) -> tuple[State, tuple[object, ...]]:
    """Player 0's jab lands on player 1, who stands to its right with its back turned."""
    jabber = Fighter(1000, HP, ST, move=JAB_I, move_frame=JAB.startup)
    return step(duel(jabber, replace(defender, x=1000 + JAB.range, turned=True)), (A.IDLE, A.IDLE), cfg)


def test_a_hit_in_the_back_is_a_crit() -> None:
    s, events = backstab(Fighter(0, HP, ST, stun=5))
    assert events == (Hit(0, JAB_I, JAB.crit_damage, crit=True, backstab=True),)
    assert s.fighters[1].hp == HP - JAB.crit_damage and s.fighters[1].stun == JAB.hitstun


def test_nothing_guards_the_back() -> None:
    from duelab.core.moves import HEAVY_SHIELD, PARRY, SHIELD_STRIKE
    parrying = Fighter(0, HP, ST, move=MOVES.index(PARRY), move_frame=PARRY.startup + 1)
    blockstun = Fighter(0, HP, ST, stun=3, blocking=True)
    armored = Fighter(0, HP, ST, move=HEAVY_I, move_frame=2)
    heavy_moves = LOADOUTS["heavy"][0]
    striking = Fighter(0, HP, ST, move=heavy_moves.index(SHIELD_STRIKE), move_frame=1)
    with_shield = Config(movesets=(MOVES, heavy_moves), shields=(SHIELD, HEAVY_SHIELD))
    for defender, cfg in ((parrying, CFG), (blockstun, CFG), (armored, CFG), (striking, with_shield)):
        s, events = backstab(defender, cfg)
        assert events == (Hit(0, JAB_I, JAB.crit_damage, crit=True, backstab=True),), defender
        assert s.fighters[1].stun == JAB.hitstun and s.fighters[1].move is None


def test_roll_through_a_heavy_and_stab_it_in_the_back_with_a_riposte() -> None:
    # An attack chosen while the opponent's back is turned is played as its riposte, as on a parried one.
    s, log = roll(duel(Fighter(1000, HP, ST), Fighter(1150, HP, ST, move=HEAVY_I, move_frame=1)), FWD_I)
    assert s.fighters[1].turned
    s, log = run(s, [(do_move(JAB_I), A.IDLE)] + [(A.IDLE, A.IDLE)] * RIPOSTE.startup)
    assert [e for events in log for e in events] == [
        Hit(0, JAB_I, RIPOSTE.crit_damage, crit=True, riposte=True, backstab=True)]


def test_a_hit_turns_its_target_round_so_backstabs_dont_loop() -> None:
    # Roll behind a heavy, then riposte after riposte: only the first is in the back.
    s, _ = roll(duel(Fighter(1000, HP, ST), Fighter(1150, HP, ST, move=HEAVY_I, move_frame=1)), FWD_I)
    hits = []
    for _ in range(60):
        s, events = step(s, (do_move(JAB_I), A.IDLE), CFG)
        hits += [e for e in events if isinstance(e, Hit)]
    assert hits[0].backstab and not s.fighters[1].turned
    assert not any(h.backstab for h in hits[1:]) and len(hits) > 1
