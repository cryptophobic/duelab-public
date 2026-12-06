from dataclasses import replace

import pytest
from helpers import at

from duelab.core import pcg
from duelab.core.events import Blocked, Event, Hit, Parried
from duelab.core.moves import DEFAULT_MOVESET, HEAVY, JAB, PARRY
from duelab.core.state import Config, Fighter, State
from duelab.core.step import Action, do_move, step

A = Action
CFG = Config()
JAB_I = DEFAULT_MOVESET.index(JAB)
HEAVY_I = DEFAULT_MOVESET.index(HEAVY)
PARRY_I = DEFAULT_MOVESET.index(PARRY)
HP = CFG.max_hp
ST = CFG.max_stamina
IDLE2 = (A.IDLE, A.IDLE)


def heavy_lands(state: State, defender_action: int = A.IDLE) -> tuple[State, tuple[Event, ...]]:
    """Player 0's heavy from `state`, run up to its first active frame."""
    s, events = step(state, (do_move(HEAVY_I), defender_action))
    for _ in range(HEAVY.startup):
        s, events = step(s, (A.IDLE, defender_action))
    return s, events


def test_heavy_knockback_is_one_and_a_half_ranges() -> None:
    assert HEAVY.knockback == HEAVY.range * 3 // 2
    assert JAB.knockback == 0


def test_heavy_hit_pushes_target_away() -> None:
    s, events = heavy_lands(at(1000, 1000 + HEAVY.range))
    assert events == (Hit(0, HEAVY_I, HEAVY.damage),)
    assert s.fighters[0].x == 1000
    assert s.fighters[1].x == 1000 + HEAVY.range + HEAVY.knockback


def test_knockback_direction_follows_attacker_facing() -> None:
    # Player 1 hits player 0, who flies to the left.
    s, _ = step(at(1000, 1000 + HEAVY.range), (A.IDLE, do_move(HEAVY_I)))
    for _ in range(HEAVY.startup):
        s, _ = step(s, IDLE2)
    assert s.fighters[0].x == 1000 - HEAVY.knockback


def test_a_block_short_of_stamina_still_does_not_push() -> None:
    # Blocks never break (the shortfall is debt), so a blocked heavy never pushes.
    defender = Fighter(1000 + HEAVY.range, HP, HEAVY.guard_damage - 1, blocking=True, stun=HEAVY.startup + 1)
    s = State(0, (Fighter(1000, HP, ST), defender), pcg.seed(0))
    s, events = heavy_lands(s)
    assert events == (Blocked(0, HEAVY_I, HEAVY.chip, debt=1),)
    assert s.fighters[1].x == 1000 + HEAVY.range


def test_blocked_heavy_does_not_push() -> None:
    s, events = heavy_lands(at(1000, 1000 + HEAVY.range), A.BLOCK)
    assert events == (Blocked(0, HEAVY_I, HEAVY.chip),)
    assert s.fighters[1].x == 1000 + HEAVY.range


def test_parried_heavy_does_not_push() -> None:
    s, events = step(at(1000, 1000 + HEAVY.range), (do_move(HEAVY_I), A.IDLE))
    for k in range(HEAVY.startup):
        # Start the parry so its window covers the heavy's first active frame.
        a1 = do_move(PARRY_I) if k == HEAVY.startup - PARRY.startup - 1 else A.IDLE
        s, events = step(s, (A.IDLE, a1))
    assert events == (Parried(0, HEAVY_I),)
    assert s.fighters[1].x == 1000 + HEAVY.range


def test_knockback_stops_at_the_wall() -> None:
    x1 = CFG.arena_width - 100
    s, _ = heavy_lands(at(x1 - HEAVY.range, x1))
    assert s.fighters[1].x == CFG.arena_width


def test_trade_pushes_both_apart() -> None:
    s, events = step(at(1000, 1000 + HEAVY.range), (do_move(HEAVY_I), do_move(HEAVY_I)))
    for _ in range(HEAVY.startup):
        s, events = step(s, IDLE2)
    assert len(events) == 2
    assert s.fighters[0].x == 1000 - HEAVY.knockback
    assert s.fighters[1].x == 1000 + HEAVY.range + HEAVY.knockback


def test_knockback_validation() -> None:
    with pytest.raises(ValueError):
        replace(JAB, knockback=-1)
