from dataclasses import replace

import pytest
from helpers import at

from duelab.core.events import Event, Feinted, Hit, Parried
from duelab.core.moves import DEFAULT_MOVESET, HEAVY, JAB, PARRY, RIPOSTE
from duelab.core.state import Config, State
from duelab.core.step import Action, do_move, is_busy, step

A = Action
CFG = Config()
JAB_I = DEFAULT_MOVESET.index(JAB)
HEAVY_I = DEFAULT_MOVESET.index(HEAVY)
PARRY_I = DEFAULT_MOVESET.index(PARRY)
IDLE2 = (A.IDLE, A.IDLE)


def run(state: State, actions: list[tuple[int, int]]) -> tuple[State, list[tuple[Event, ...]]]:
    log = []
    for a in actions:
        state, events = step(state, a)
        log.append(events)
    return state, log


def heavy_then_feint(played: int) -> tuple[State, list[tuple[Event, ...]]]:
    """Heavy, then FEINT pressed once `played` frames of it were played."""
    actions = [(do_move(HEAVY_I), A.IDLE)] + [IDLE2] * (played - 1) + [(A.FEINT, A.IDLE)]
    return run(at(1000, 1000 + HEAVY.range), actions)


def test_default_feint_numbers() -> None:
    assert 0 < HEAVY.feint_until <= HEAVY.startup
    assert JAB.feint_until == 0 and RIPOSTE.feint_until == 0


@pytest.mark.parametrize("played", range(1, HEAVY.feint_until + 1))
def test_feint_inside_window_cancels(played: int) -> None:
    s, log = heavy_then_feint(played)
    assert log[-1] == (Feinted(attacker=0, move=HEAVY_I),)
    assert s.fighters[0].move is None


def test_feint_after_window_is_ignored() -> None:
    s, log = heavy_then_feint(HEAVY.feint_until + 1)
    assert log[-1] == ()
    assert s.fighters[0].move == HEAVY_I
    assert s.fighters[0].move_frame == HEAVY.feint_until + 2


def test_feinter_is_free_next_frame() -> None:
    s, _ = heavy_then_feint(1)
    s, _ = step(s, (A.FORWARD, A.IDLE))
    assert s.fighters[0].x == 1000 + CFG.walk_forward


def test_feinted_heavy_never_hits() -> None:
    s, log = heavy_then_feint(HEAVY.feint_until)
    s, more = run(s, [IDLE2] * HEAVY.total)
    assert not any(log[:-1]) and not any(more)
    assert s.fighters[1].hp == CFG.max_hp


def test_move_without_feint_window_ignores_feint() -> None:
    s, log = run(at(1000, 2000), [(do_move(JAB_I), A.IDLE), (A.FEINT, A.IDLE)])
    assert log[-1] == ()
    assert s.fighters[0].move == JAB_I and s.fighters[0].move_frame == 2


def test_feint_without_move_acts_as_idle() -> None:
    s, log = run(at(1000, 2000), [(A.FEINT, A.FEINT)])
    assert log == [()]
    assert (s.fighters[0].x, s.fighters[1].x) == (1000, 2000)
    assert s.fighters[0].move is None


def test_feint_baits_parry() -> None:
    # The point of a feint: the opponent parries the heavy, the heavy is
    # cancelled, the parry whiffs and its recovery gets punished.
    played = HEAVY.feint_until
    actions = [(do_move(HEAVY_I), A.IDLE)] + [IDLE2] * (played - 1)
    s, _ = run(at(1000, 1000 + JAB.range), actions)
    s, log = run(s, [(A.FEINT, do_move(PARRY_I))])
    assert log[-1] == (Feinted(0, HEAVY_I),)
    # Wait until the parry window is over, then jab its recovery.
    s, log = run(s, [IDLE2] * (PARRY.startup + PARRY.active - 1))
    assert not any(log) and is_busy(s.fighters[1], DEFAULT_MOVESET)
    s, log = run(s, [(do_move(JAB_I), A.IDLE)] + [IDLE2] * JAB.startup)
    assert log[-1] == (Hit(0, JAB_I, JAB.damage),)
    assert Parried not in {type(e) for events in log for e in events}


def test_riposte_variant_uses_its_own_feint_window() -> None:
    # A feintable riposte variant can be feinted even if the base can't.
    feint_riposte = replace(RIPOSTE, feint_until=2)
    moveset = (replace(JAB, riposte=feint_riposte), *DEFAULT_MOVESET[1:])
    cfg = Config(movesets=(moveset, moveset))
    parry = [(do_move(JAB_I), do_move(PARRY_I))] + [IDLE2] * JAB.startup
    s = at(1000, 1000 + JAB.range)
    for a in parry + [(A.IDLE, do_move(JAB_I)), (A.IDLE, A.FEINT)]:
        s, events = step(s, a, cfg)
    assert events == (Feinted(1, JAB_I, riposte=True),)


def test_feint_window_validation() -> None:
    with pytest.raises(ValueError):
        replace(HEAVY, feint_until=HEAVY.startup + 1)
    with pytest.raises(ValueError):
        replace(HEAVY, feint_until=-1)
