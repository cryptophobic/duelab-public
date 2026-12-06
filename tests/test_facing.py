"""Facing comes from positions, not from the player index: either player may
stand on either side, and a fighter crossed while busy has its back turned."""

from dataclasses import replace

import pytest
from helpers import canonical, random_play, reflected

from duelab.core import pcg
from duelab.core.events import Hit
from duelab.core.moves import JAB
from duelab.core.state import DEFAULT_CONFIG, Fighter, State, facing, toward
from duelab.core.step import Action, do_move, step
from duelab.envs.observation import ObservationEncoder

A = Action
CFG = DEFAULT_CONFIG
HP = ST = 100
JAB_I = 0


def reflect(state: State) -> State:
    """The same players with the arena reflected: player 0 now on the right."""
    return replace(state, fighters=(reflected(state.fighters[0]), reflected(state.fighters[1])))


@pytest.mark.parametrize("seed", range(4))
def test_the_game_is_the_same_with_the_players_on_swapped_sides(seed: int) -> None:
    for s, actions in random_play(seed, frames=600):
        nxt, events = step(s, actions)
        flipped, flipped_events = step(reflect(s), actions)
        assert flipped == reflect(nxt)
        assert canonical(flipped_events) == canonical(events)


def test_the_encoder_reads_the_same_from_either_side() -> None:
    enc = ObservationEncoder()
    for s, _ in random_play(7, frames=300):
        for agent in (0, 1):
            assert (enc.encode(s, agent, CFG) == enc.encode(reflect(s), agent, CFG)).all()


def test_facing_is_toward_the_opponent_unless_turned() -> None:
    left, right = Fighter(1000, HP, ST), Fighter(1500, HP, ST)
    assert toward(left, right) == facing(left, right) == 1
    assert toward(right, left) == facing(right, left) == -1
    assert facing(replace(left, turned=True), right) == -1


def test_forward_walks_toward_the_opponent_whichever_side_it_is_on() -> None:
    s = State(0, (Fighter(2000, HP, ST), Fighter(1000, HP, ST)), pcg.seed(0))  # player 0 on the right
    s, _ = step(s, (A.FORWARD, A.BACK))
    assert s.fighters[0].x == 2000 - CFG.walk_forward and s.fighters[1].x == 1000 - CFG.walk_back


def test_a_turned_attacker_strikes_away_and_never_connects() -> None:
    turned = Fighter(1000, HP, ST, move=JAB_I, move_frame=JAB.startup, turned=True)
    s = State(0, (turned, Fighter(1000 + JAB.range, HP, ST)), pcg.seed(0))
    s, events = step(s, (A.IDLE, A.IDLE))
    assert events == () and s.fighters[1].hp == HP


def test_turned_lasts_through_a_stun_and_ends_when_free() -> None:
    s = State(0, (Fighter(1000, HP, ST, stun=2, turned=True), Fighter(2000, HP, ST)), pcg.seed(0))
    s, _ = step(s, (A.IDLE, A.IDLE))
    s, _ = step(s, (A.IDLE, A.IDLE))
    assert s.fighters[0].turned  # the stun's last frame
    s, _ = step(s, (do_move(JAB_I), A.IDLE))  # free: turns, then acts facing the opponent
    assert not s.fighters[0].turned and s.fighters[0].move == JAB_I


def test_a_turned_fighter_is_hit_from_behind() -> None:
    # a backstab (tests/test_rolls.py)
    jabber = Fighter(1000, HP, ST, move=JAB_I, move_frame=JAB.startup)
    s = State(0, (jabber, Fighter(1000 + JAB.range, HP, ST, stun=5, turned=True)), pcg.seed(0))
    _, events = step(s, (A.IDLE, A.IDLE))
    assert events == (Hit(0, JAB_I, JAB.crit_damage, crit=True, backstab=True),)
