from dataclasses import replace

import pytest
from helpers import at, random_play

from duelab.core import pcg
from duelab.core.events import Blocked, Event, Feinted, Hit, Parried
from duelab.core.moves import DEFAULT_MOVESET, HEAVY, JAB, PARRY, RIPOSTE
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


def run(state: State, actions: list[tuple[int, int]]) -> tuple[State, list[tuple[Event, ...]]]:
    log = []
    for a in actions:
        state, events = step(state, a)
        log.append(events)
    return state, log


def stamina(s: State, i: int) -> int:
    return s.fighters[i].stamina


def test_move_cost_is_paid_on_start_and_no_regen_during_move() -> None:
    s, _ = run(at(1000, 2000), [(do_move(JAB_I), A.IDLE)])
    assert stamina(s, 0) == ST - JAB.stamina_cost
    s, _ = run(s, [IDLE2] * (JAB.total - 1))
    assert stamina(s, 0) == ST - JAB.stamina_cost


def test_regen_when_free_capped_at_max() -> None:
    s, _ = run(at(1000, 2000, stamina=ST - 3), [IDLE2])
    assert stamina(s, 0) == ST - 3 + CFG.regen
    s, _ = run(s, [IDLE2] * 10)
    assert stamina(s, 0) == ST


def test_walking_regenerates() -> None:
    s, _ = run(at(1000, 2000, stamina=50), [(A.FORWARD, A.BACK)])
    assert stamina(s, 0) == stamina(s, 1) == 50 + CFG.regen


def test_blocking_stops_regen() -> None:
    s, _ = run(at(1000, 2000, stamina=50), [(A.BLOCK, A.IDLE)] * 5)
    assert stamina(s, 0) == 50


def test_stun_stops_regen() -> None:
    s = State(0, (Fighter(1000, HP, 50, stun=3), Fighter(2000, HP, 50)), pcg.seed(0))
    s, _ = run(s, [IDLE2] * 3)
    assert stamina(s, 0) == 50


def test_a_move_without_stamina_acts_as_idle_but_block_is_allowed() -> None:
    s, _ = run(at(1000, 2000, stamina=0), [(do_move(JAB_I), A.BLOCK)])
    assert s.fighters[0].move is None
    assert stamina(s, 0) == CFG.regen  # acted as IDLE, so it regenerates
    assert s.fighters[1].blocking


def test_last_move_allowed_with_any_positive_stamina() -> None:
    # Dark Souls style: cost above the remaining stamina still starts.
    assert 0 < 5 < JAB.stamina_cost
    s, _ = run(at(1000, 2000, stamina=5), [(do_move(JAB_I), A.IDLE)])
    assert s.fighters[0].move == JAB_I
    assert stamina(s, 0) == 0


def test_feint_does_not_refund() -> None:
    s, log = run(at(1000, 2000), [(do_move(HEAVY_I), A.IDLE), (A.FEINT, A.IDLE)])
    assert log[-1] == (Feinted(0, HEAVY_I),)
    assert stamina(s, 0) == ST - HEAVY.stamina_cost + CFG.regen  # feint frame is free


def test_riposte_pays_its_variant_cost() -> None:
    assert RIPOSTE.stamina_cost != JAB.stamina_cost
    actions = [(do_move(JAB_I), do_move(PARRY_I))] + [IDLE2] * JAB.startup
    s, log = run(at(1000, 1000 + JAB.range), actions)
    assert log[-1] == (Parried(0, JAB_I),)
    before = stamina(s, 1)
    s, _ = run(s, [(A.IDLE, do_move(JAB_I))])
    assert s.fighters[1].riposte
    assert stamina(s, 1) == before - RIPOSTE.stamina_cost


def jab_into_block(defender_stamina: int) -> tuple[State, list[tuple[Event, ...]]]:
    s = State(
        0,
        (Fighter(1000, HP, ST, move=JAB_I, move_frame=JAB.startup),
         Fighter(1000 + JAB.range, HP, defender_stamina, blocking=True, stun=1)),
        pcg.seed(0),
    )
    return run(s, [IDLE2])


def test_blocked_hit_drains_guard_damage() -> None:
    s, log = jab_into_block(50)
    assert log[-1] == (Blocked(0, JAB_I, JAB.chip),)
    assert stamina(s, 1) == 50 - JAB.guard_damage
    assert s.fighters[1].hp == HP - JAB.chip


def test_block_holds_with_exactly_enough_stamina() -> None:
    s, log = jab_into_block(JAB.guard_damage)
    assert log[-1] == (Blocked(0, JAB_I, JAB.chip),)
    assert stamina(s, 1) == 0


def test_a_block_short_of_stamina_holds_and_owes_the_rest() -> None:
    # No guard break: the block holds, the shortfall is debt, paid with exhaustion.
    s, log = jab_into_block(JAB.guard_damage - 3)
    assert log[-1] == (Blocked(0, JAB_I, JAB.chip, debt=3),)
    d = s.fighters[1]
    assert d.hp == HP - JAB.chip and d.stamina == 0 and d.debt == 3
    assert d.blocking and d.stun == JAB.blockstun
    for _ in range(JAB.blockstun):
        s, _ = step(s, (A.IDLE, A.BLOCK))
    s, _ = step(s, (A.IDLE, A.BLOCK))  # the blockstun is over: exhausted instead of guarding
    assert s.fighters[1].exhausted and not s.fighters[1].blocking


def test_chip_free_attack_is_valid_if_it_drains_stamina() -> None:
    replace(JAB, chip=0, guard_damage=5)  # no error
    with pytest.raises(ValueError):
        replace(JAB, chip=0, guard_damage=0)


@pytest.mark.parametrize("seed", range(5))
def test_stamina_stays_in_range_under_random_play(seed: int) -> None:
    for s, _ in random_play(seed, 3000):
        for f in s.fighters:
            assert 0 <= f.stamina <= CFG.max_stamina
