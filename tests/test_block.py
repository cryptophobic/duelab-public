from helpers import at

from duelab.core import pcg
from duelab.core.events import Blocked, Event, Hit
from duelab.core.moves import DEFAULT_MOVESET, HEAVY, JAB, AttackSpec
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


def test_block_chosen_on_impact_frame_guards() -> None:
    actions = [(do_move(JAB_I), A.IDLE)] * 1 + [(A.IDLE, A.IDLE)] * (JAB.startup - 1) + [(A.IDLE, A.BLOCK)]
    s, log = run(at(1000, 1000 + JAB.range), actions)
    assert log[-1] == (Blocked(attacker=0, move=JAB_I, chip=JAB.chip),)
    d = s.fighters[1]
    assert d.hp == HP - JAB.chip
    assert d.blocking and d.stun == JAB.blockstun
    assert s.fighters[0].move_hit


def test_blocked_multi_frame_move_connects_once() -> None:
    actions = [(do_move(HEAVY_I), A.BLOCK)] + [(A.IDLE, A.BLOCK)] * HEAVY.total
    s, log = run(at(1000, 1000 + HEAVY.range), actions)
    assert [e for events in log for e in events] == [Blocked(0, HEAVY_I, HEAVY.chip)]
    assert s.fighters[1].hp == HP - HEAVY.chip


def test_blockstun_keeps_guarding_without_block_input() -> None:
    attacker = Fighter(1000, HP, ST, move=JAB_I, move_frame=JAB.startup)  # next frame is active
    defender = Fighter(1000 + JAB.range, HP, ST, stun=2, blocking=True)
    s, events = step(State(0, (attacker, defender), pcg.seed(0)), (A.IDLE, A.IDLE))
    assert events == (Blocked(0, JAB_I, JAB.chip),)


def test_blocking_ends_with_blockstun_unless_held() -> None:
    s = State(0, (Fighter(1000, HP, ST), Fighter(2000, HP, ST, stun=1, blocking=True)), pcg.seed(0))
    s, _ = step(s, (A.IDLE, A.IDLE))
    assert s.fighters[1].blocking and s.fighters[1].stun == 0  # last blockstun frame
    held, _ = step(s, (A.IDLE, A.BLOCK))
    released, _ = step(s, (A.IDLE, A.IDLE))
    assert held.fighters[1].blocking
    assert not released.fighters[1].blocking


def test_blocking_fighter_does_not_walk() -> None:
    s, _ = step(at(1000, 2000), (A.BLOCK, A.BLOCK))
    assert (s.fighters[0].x, s.fighters[1].x) == (1000, 2000)


def test_cannot_block_during_own_move() -> None:
    # Defender is in a jab's startup (a frame later) and spams BLOCK; the jab still hits.
    actions = [(do_move(JAB_I), A.IDLE), (A.IDLE, do_move(JAB_I))] + [(A.IDLE, A.BLOCK)] * (JAB.startup - 1)
    _, log = run(at(1000, 1000 + JAB.range), actions)
    assert log[-1] == (Hit(0, JAB_I, JAB.damage),)


def test_cannot_block_during_hitstun() -> None:
    s = State(0, (Fighter(1000, HP, ST, move=JAB_I, move_frame=JAB.startup), Fighter(1000 + JAB.range, HP, ST, stun=3)), pcg.seed(0))
    s, events = step(s, (A.IDLE, A.BLOCK))
    assert events == (Hit(0, JAB_I, JAB.damage),)


def test_block_without_attack_costs_nothing() -> None:
    s, log = run(at(1000, 1000 + JAB.range), [(A.IDLE, A.BLOCK)] * 20)
    assert not any(log)
    assert s.fighters[1].hp == HP


def test_every_default_move_costs_through_block() -> None:
    # MDP lesson: blocking must never be free (DESIGN.md §6).
    attacks = [spec for spec in DEFAULT_MOVESET if isinstance(spec, AttackSpec)]
    assert attacks
    for spec in attacks:
        assert spec.chip + spec.guard_damage >= 1


def test_blocked_heavy_is_punishable() -> None:
    # Heavy is minus on block: the defender's jab lands during heavy's recovery.
    impact = HEAVY.startup + 1
    s, log = run(at(1000, 1000 + JAB.range), [(do_move(HEAVY_I), A.BLOCK)] + [(A.IDLE, A.BLOCK)] * (impact - 1))
    assert log[-1] == (Blocked(0, HEAVY_I, HEAVY.chip),)
    s, _ = run(s, [(A.IDLE, A.IDLE)] * HEAVY.blockstun)  # wait out blockstun
    s, log = run(s, [(A.IDLE, do_move(JAB_I))] + [(A.IDLE, A.IDLE)] * JAB.startup)
    assert log[-1] == (Hit(1, JAB_I, JAB.damage),)