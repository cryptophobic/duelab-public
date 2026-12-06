import pytest
from helpers import at

from duelab.core.events import Event, Hit, Parried
from duelab.core.moves import DEFAULT_MOVESET, HEAVY, JAB, PARRY, ParrySpec
from duelab.core.state import Config, State
from duelab.core.step import Action, do_move, is_busy, step

A = Action
CFG = Config()
JAB_I = DEFAULT_MOVESET.index(JAB)
HEAVY_I = DEFAULT_MOVESET.index(HEAVY)
PARRY_I = DEFAULT_MOVESET.index(PARRY)
HP = CFG.max_hp
IDLE2 = (A.IDLE, A.IDLE)


def run(state: State, actions: list[tuple[int, int]]) -> tuple[State, list[tuple[Event, ...]]]:
    log = []
    for a in actions:
        state, events = step(state, a)
        log.append(events)
    return state, log


def jab_vs_parry(parry_delay: int) -> tuple[State, list[tuple[Event, ...]]]:
    """Player 0 jabs on frame 1; player 1 starts parry `parry_delay` frames later
    (negative = earlier). Runs until the jab's active frame."""
    start = min(0, parry_delay)
    actions = []
    for f in range(start, JAB.startup + 1):
        a0 = do_move(JAB_I) if f == 0 else A.IDLE
        a1 = do_move(PARRY_I) if f == parry_delay else A.IDLE
        actions.append((a0, a1))
    return run(at(1000, 1000 + JAB.range), actions)


def test_default_parry_window_fits_jab_timing() -> None:
    # The scenarios below rely on these placeholder numbers.
    assert PARRY.startup < JAB.startup + 1 <= PARRY.startup + PARRY.active


def test_parry_window_catches_attack() -> None:
    s, log = jab_vs_parry(0)
    assert log[-1] == (Parried(attacker=0, move=JAB_I),)
    attacker, parrier = s.fighters
    assert attacker.hp == HP and parrier.hp == HP
    assert attacker.move is None
    assert attacker.parry_stunned and attacker.stun == PARRY.parry_stun
    assert parrier.move is None  # rest of the parry is skipped


def test_parry_startup_does_not_protect() -> None:
    # Parry starts late: on the jab's active frame it is still in startup.
    late = JAB.startup + 1 - PARRY.startup
    s, log = jab_vs_parry(late)
    assert log[-1] == (Hit(0, JAB_I, JAB.damage),)
    assert s.fighters[1].move is None and s.fighters[1].stun == JAB.hitstun


def test_parry_recovery_does_not_protect() -> None:
    # Parry starts early: its window is over before the jab lands.
    early = JAB.startup + 1 - (PARRY.startup + PARRY.active) - 1
    _, log = jab_vs_parry(early)
    assert log[-1] == (Hit(0, JAB_I, JAB.damage),)


def test_whiffed_parry_plays_out_full_recovery() -> None:
    s, log = run(at(1000, 2000), [(do_move(PARRY_I), A.IDLE)] + [IDLE2] * (PARRY.total - 1))
    assert not any(log)
    assert not is_busy(s.fighters[0], DEFAULT_MOVESET)
    s2, _ = run(at(1000, 2000), [(do_move(PARRY_I), A.IDLE)] + [IDLE2] * (PARRY.total - 2))
    assert is_busy(s2.fighters[0], DEFAULT_MOVESET)


def test_out_of_range_attack_is_not_parried() -> None:
    actions = [(do_move(HEAVY_I), do_move(PARRY_I))] + [IDLE2] * (HEAVY.startup + HEAVY.active)
    _, log = run(at(1000, 1000 + HEAVY.range + 1), actions)
    assert not any(log)


def test_parried_attacker_is_stunned_for_exactly_parry_stun() -> None:
    s, _ = jab_vs_parry(0)
    x = s.fighters[0].x
    for _ in range(PARRY.parry_stun):
        s, _ = step(s, (A.BACK, A.IDLE))
        assert s.fighters[0].x == x and s.fighters[0].parry_stunned
    s, _ = step(s, (A.BACK, A.IDLE))
    assert s.fighters[0].x == x - CFG.walk_back
    assert not s.fighters[0].parry_stunned




def test_parry_spec_validation() -> None:
    with pytest.raises(ValueError):
        ParrySpec("p", startup=2, active=3, recovery=10, stamina_cost=5, parry_stun=0)
    with pytest.raises(ValueError):
        ParrySpec("p", startup=0, active=3, recovery=10, stamina_cost=5, parry_stun=5)
