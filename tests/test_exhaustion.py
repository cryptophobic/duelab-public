from dataclasses import replace

import pytest
from helpers import at

from duelab.core.activity import Activity, activity_of
from duelab.core.events import Hit
from duelab.core.moves import DEFAULT_MOVESET, HEAVY, JAB
from duelab.core.state import Config, State
from duelab.core.step import Action, do_move, step
from duelab.envs.vs_bot import action_mask

A = Action
CFG = Config()
JAB_I = DEFAULT_MOVESET.index(JAB)
HEAVY_I = DEFAULT_MOVESET.index(HEAVY)
FAR = 2000  # out of every attack's range


def start(move: int, stamina: int, cfg: Config = CFG) -> State:
    """Player 0 has just started `move` with `stamina` (player 1 stands far away)."""
    s, _ = step(at(1000, 1000 + FAR, stamina=stamina), (do_move(move), A.IDLE), cfg)
    return s


def play_out(s: State, move_total: int, cfg: Config = CFG) -> State:
    for _ in range(move_total - 1):
        s, _ = step(s, (A.IDLE, A.IDLE), cfg)
    return s


def locked_ticks(s: State, cfg: Config = CFG) -> int:
    """Ticks player 0 ignores BLOCK, from now on."""
    n = 0
    while True:
        s, _ = step(s, (A.BLOCK, A.IDLE), cfg)
        if s.fighters[0].blocking:
            return n
        n += 1


def test_a_move_started_in_debt_records_it() -> None:
    s = start(JAB_I, 1)
    assert s.fighters[0].stamina == 0 and s.fighters[0].debt == JAB.stamina_cost - 1


def test_a_paid_move_leaves_no_exhaustion() -> None:
    s = play_out(start(JAB_I, JAB.stamina_cost), JAB.total)
    assert s.fighters[0].debt == 0 and locked_ticks(s) == 0


@pytest.mark.parametrize(("move", "stamina"), [(JAB_I, 1), (JAB_I, 5), (HEAVY_I, 1), (HEAVY_I, 20)])
def test_exhaustion_lasts_one_tick_per_unit_of_debt(move: int, stamina: int) -> None:
    spec = DEFAULT_MOVESET[move]
    s = play_out(start(move, stamina), spec.total)
    assert locked_ticks(s) == spec.stamina_cost - stamina


def test_exhaustion_scales_with_the_config_and_can_be_off() -> None:
    for per_debt in (0, 2):
        cfg = replace(CFG, exhaustion_per_debt=per_debt)
        s = play_out(start(JAB_I, 1, cfg), JAB.total, cfg)
        assert locked_ticks(s, cfg) == per_debt * (JAB.stamina_cost - 1)


def test_exhausted_fighter_only_stands_and_does_not_regenerate() -> None:
    s = play_out(start(JAB_I, 1), JAB.total)
    x = s.fighters[0].x
    for action in (A.FORWARD, A.BACK, A.BLOCK, do_move(JAB_I), A.FEINT):
        s, _ = step(s, (action, A.IDLE))
        f = s.fighters[0]
        assert activity_of(f, DEFAULT_MOVESET) == Activity.EXHAUSTED
        assert f.x == x and f.stamina == 0 and f.move is None and not f.blocking
        assert action_mask(f, DEFAULT_MOVESET).tolist() == [True] + [False] * (len(action_mask(f, DEFAULT_MOVESET)) - 1)


def test_a_feinted_debt_move_still_exhausts_from_the_next_tick() -> None:
    s = start(HEAVY_I, 1)
    s, _ = step(s, (A.FEINT, A.IDLE))
    assert s.fighters[0].exhausted and s.fighters[0].stamina == 0  # no regen on the feint tick
    assert locked_ticks(s) == HEAVY.stamina_cost - 1


def test_a_hit_on_an_exhausted_fighter_crits_and_replaces_the_exhaustion() -> None:
    # Player 1 jabs an exhausted player 0 with plenty of exhaustion left.
    s = play_out(start(HEAVY_I, 1), HEAVY.total)
    s = replace(s, fighters=(s.fighters[0], replace(s.fighters[1], x=s.fighters[0].x + JAB.range)))
    s, _ = step(s, (A.IDLE, do_move(JAB_I)))
    for _ in range(JAB.startup):
        s, events = step(s, (A.IDLE, A.IDLE))
    assert events == (Hit(1, JAB_I, JAB.crit_damage, crit=True),)
    f = s.fighters[0]
    assert not f.exhausted and f.stun == JAB.hitstun


def desperate_heavy(stamina: int, hp: int, cfg: Config = CFG) -> Hit:
    """Player 0 with `hp` starts a heavy with `stamina` on a standing opponent."""
    s = at(1000, 1000 + HEAVY.range, stamina=stamina)
    s = replace(s, fighters=(replace(s.fighters[0], hp=hp), s.fighters[1]))
    s, _ = step(s, (do_move(HEAVY_I), A.IDLE), cfg)
    for _ in range(HEAVY.startup):
        s, events = step(s, (A.IDLE, A.IDLE), cfg)
    (hit,) = events
    assert isinstance(hit, Hit)
    return hit


def test_a_paid_attack_or_a_healthy_attacker_gets_no_desperation() -> None:
    assert desperate_heavy(HEAVY.stamina_cost, 20) == Hit(0, HEAVY_I, HEAVY.damage)
    assert desperate_heavy(1, CFG.max_hp) == Hit(0, HEAVY_I, HEAVY.damage)


def test_desperation_grows_with_the_debt_and_the_hp_lost() -> None:
    # damage * 100% * debt/cost * lost/max_hp, rounded down
    cost, max_hp = HEAVY.stamina_cost, CFG.max_hp
    for stamina, hp in [(1, 20), (1, 60), (13, 20), (24, 99)]:
        bonus = HEAVY.damage * (cost - stamina) * (max_hp - hp) // (cost * max_hp)
        hit = desperate_heavy(stamina, hp)
        assert hit.damage == HEAVY.damage + bonus and hit.desperate == (bonus > 0)
    assert desperate_heavy(1, 20).damage == 21  # the example the rule was agreed on


def test_desperation_can_be_off() -> None:
    cfg = replace(CFG, desperation=0)
    assert desperate_heavy(1, 20, cfg) == Hit(0, HEAVY_I, HEAVY.damage)


def test_an_interrupted_debt_move_still_pays_its_debt_after_the_stun() -> None:
    # Player 1 jabs a frame before player 0's jab in debt: it lands in its startup.
    s = at(1000, 1000 + JAB.range)
    s = replace(s, fighters=(replace(s.fighters[0], stamina=1), s.fighters[1]))
    s, _ = step(s, (A.IDLE, do_move(JAB_I)))
    s, _ = step(s, (do_move(JAB_I), A.IDLE))
    for _ in range(JAB.startup - 1):
        s, events = step(s, (A.IDLE, A.IDLE))
    assert events == (Hit(1, JAB_I, JAB.damage),)
    f = s.fighters[0]
    assert f.debt == JAB.stamina_cost - 2 and not f.exhausted and f.stun == JAB.hitstun  # 1 + a tick of regen
    for _ in range(JAB.hitstun + 1):
        s, _ = step(s, (A.IDLE, A.IDLE))
    assert s.fighters[0].exhausted and s.fighters[0].debt == 0
