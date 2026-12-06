from dataclasses import replace

import pytest
from helpers import at, canonical, mirror, mirror_events

from duelab.core.events import Blocked, Event, Hit, Parried
from duelab.core.moves import DEFAULT_MOVESET, JAB, PARRY, RIPOSTE, AttackSpec
from duelab.core.state import Config, State
from duelab.core.step import Action, current_spec, do_move, is_busy, step

A = Action
CFG = Config()
JAB_I = DEFAULT_MOVESET.index(JAB)
PARRY_I = DEFAULT_MOVESET.index(PARRY)
HP = CFG.max_hp
IDLE2 = (A.IDLE, A.IDLE)


def run(
    state: State, actions: list[tuple[int, int]], cfg: Config = CFG
) -> tuple[State, list[tuple[Event, ...]]]:
    log = []
    for a in actions:
        state, events = step(state, a, cfg)
        log.append(events)
    return state, log


def parried(cfg: Config = CFG) -> State:
    """Player 0's jab gets parried by player 1; returns the state right after."""
    actions = [(do_move(JAB_I), do_move(PARRY_I))] + [IDLE2] * JAB.startup
    s, log = run(at(1000, 1000 + JAB.range), actions, cfg)
    assert log[-1] == (Parried(attacker=0, move=JAB_I),)
    return s


def test_default_numbers_fit_scenarios() -> None:
    assert RIPOSTE.startup + 1 <= PARRY.parry_stun
    assert JAB.range <= RIPOSTE.range


def test_riposte_variant_is_not_directly_selectable() -> None:
    assert RIPOSTE not in DEFAULT_MOVESET


def test_attack_chosen_during_parry_stun_is_promoted() -> None:
    s, _ = step(parried(), (A.IDLE, do_move(JAB_I)))
    f = s.fighters[1]
    assert f.move == JAB_I and f.riposte
    assert current_spec(f, DEFAULT_MOVESET) is RIPOSTE


def test_attack_without_parry_stun_is_not_promoted() -> None:
    s, _ = step(at(1000, 2000), (do_move(JAB_I), A.IDLE))
    assert not s.fighters[0].riposte


def test_parry_is_never_promoted() -> None:
    s, _ = step(parried(), (A.IDLE, do_move(PARRY_I)))
    assert s.fighters[1].move == PARRY_I and not s.fighters[1].riposte


def test_riposte_plays_its_own_frame_data() -> None:
    s, _ = step(parried(), (A.IDLE, do_move(JAB_I)))
    for _ in range(RIPOSTE.total - 1):
        assert is_busy(s.fighters[1], DEFAULT_MOVESET)
        s, _ = step(s, IDLE2)
    assert not is_busy(s.fighters[1], DEFAULT_MOVESET)


def test_timely_riposte_crits() -> None:
    s, log = run(parried(), [(A.IDLE, do_move(JAB_I))] + [IDLE2] * RIPOSTE.startup)
    assert log[-1] == (Hit(1, JAB_I, RIPOSTE.crit_damage, crit=True, riposte=True),)
    assert s.fighters[0].hp == HP - RIPOSTE.crit_damage
    assert not s.fighters[0].parry_stunned  # the hit ends the parry-stun


def _late_riposte(defender_action: int) -> list[tuple[Event, ...]]:
    # Chosen on the last frames of parry-stun: still promoted, but lands
    # one frame after the opponent is free again.
    wait = PARRY.parry_stun - RIPOSTE.startup
    s, _ = run(parried(), [IDLE2] * wait)
    assert s.fighters[0].parry_stunned
    s, _ = run(s, [(A.IDLE, do_move(JAB_I))] + [IDLE2] * (RIPOSTE.startup - 1))
    assert s.fighters[1].riposte and s.fighters[0].stun == 0
    _, log = run(s, [(defender_action, A.IDLE)])
    return log


def test_late_riposte_is_a_normal_hit() -> None:
    assert _late_riposte(A.IDLE)[-1] == (Hit(1, JAB_I, RIPOSTE.damage, crit=False, riposte=True),)


def test_late_riposte_can_be_blocked() -> None:
    # "Failed riposte": the opponent recovered in time and guards.
    assert _late_riposte(A.BLOCK)[-1] == (Blocked(1, JAB_I, RIPOSTE.chip, riposte=True),)


def test_any_hit_on_parry_stunned_target_crits() -> None:
    # Without a riposte variant the jab is not promoted, but still crits.
    plain_jab = replace(JAB, riposte=None)
    moveset = (plain_jab, *DEFAULT_MOVESET[1:])
    cfg = Config(movesets=(moveset, moveset))
    s, log = run(parried(cfg), [(A.IDLE, do_move(JAB_I))] + [IDLE2] * JAB.startup, cfg)
    assert log[-1] == (Hit(1, JAB_I, JAB.crit_damage, crit=True, riposte=False),)


def test_riposte_validation() -> None:
    nested = replace(RIPOSTE, riposte=RIPOSTE)
    with pytest.raises(ValueError):
        replace(JAB, riposte=nested)
    with pytest.raises(ValueError):
        replace(JAB, crit_damage=JAB.damage - 1)
    assert isinstance(JAB.riposte, AttackSpec)


def test_riposte_scenario_is_mirror_symmetric() -> None:
    # Random play rarely reaches a riposte, so check symmetry on a script.
    script = [(do_move(JAB_I), do_move(PARRY_I))] + [IDLE2] * JAB.startup
    script += [(A.IDLE, do_move(JAB_I))] + [IDLE2] * RIPOSTE.total
    s = at(1000, 1000 + JAB.range)
    for a0, a1 in script:
        nxt, events = step(s, (a0, a1))
        m_nxt, m_events = step(mirror(s), (a1, a0))
        assert m_nxt == mirror(nxt)
        assert canonical(m_events) == mirror_events(events)
        s = nxt
