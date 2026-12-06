import pytest
from helpers import canonical, mirror, mirror_events, random_play

from duelab.core import pcg
from duelab.core.events import Absorbed, Blocked, Hit
from duelab.core.moves import (
    DEFAULT_MOVESET, HEAVY, HEAVY_SHIELD, HEAVY_SHIELD_MOVESET, JAB, LIGHT_SHIELD, PARRY, SHIELD_STRIKE,
)
from duelab.core.state import Config, Fighter, State
from duelab.core.step import Action, do_move, step

A = Action
JAB_I, HEAVY_I, SPECIAL_I = 0, 1, 2  # the special move: parry or shield strike
assert HEAVY_SHIELD_MOVESET[SPECIAL_I] == SHIELD_STRIKE and DEFAULT_MOVESET[SPECIAL_I] == PARRY
LIGHT_VS_HEAVY = Config(movesets=(DEFAULT_MOVESET, HEAVY_SHIELD_MOVESET), shields=(LIGHT_SHIELD, HEAVY_SHIELD))
BOTH_HEAVY = Config(movesets=(HEAVY_SHIELD_MOVESET,) * 2, shields=(HEAVY_SHIELD,) * 2)
HP = ST = 100


def duel(f0: Fighter, f1: Fighter) -> State:
    return State(0, (f0, f1), pcg.seed(0))


def run(s: State, actions: list[tuple[int, int]], cfg: Config) -> tuple[State, list[tuple[object, ...]]]:
    log = []
    for a in actions:
        s, events = step(s, a, cfg)
        log.append(events)
    return s, log


def test_a_light_shield_parries_and_a_heavy_one_strikes() -> None:
    with pytest.raises(ValueError, match="needs a heavy shield"):
        Config(movesets=(HEAVY_SHIELD_MOVESET, DEFAULT_MOVESET))
    with pytest.raises(ValueError, match="can't parry"):
        Config(shields=(HEAVY_SHIELD, LIGHT_SHIELD))


def test_a_heavy_shield_block_takes_the_whole_hit_for_stamina_by_damage() -> None:
    # Player 0 (light shield) jabs and heavies into player 1's heavy-shield block.
    for move, spec in ((JAB_I, JAB), (HEAVY_I, HEAVY)):
        attacker = Fighter(1000, HP, ST, move=move, move_frame=spec.startup)
        s, events = step(duel(attacker, Fighter(1000 + spec.range, HP, 50, blocking=True)), (A.IDLE, A.BLOCK),
                         LIGHT_VS_HEAVY)
        cost = spec.damage * HEAVY_SHIELD.absorb // 100
        assert events == (Blocked(0, move, chip=0),)
        assert s.fighters[1].hp == HP and s.fighters[1].stamina == 50 - cost


def test_a_heavy_shield_block_short_of_stamina_owes_the_rest() -> None:
    attacker = Fighter(1000, HP, ST, move=HEAVY_I, move_frame=HEAVY.startup)
    s, events = step(duel(attacker, Fighter(1000 + HEAVY.range, HP, 10, blocking=True)), (A.IDLE, A.BLOCK),
                     LIGHT_VS_HEAVY)
    assert events == (Blocked(0, HEAVY_I, chip=0, debt=20),)
    assert s.fighters[1].stamina == 0 and s.fighters[1].debt == 20


def strike_into_jab(striker_stamina: int = ST) -> tuple[State, list[tuple[object, ...]]]:
    """Player 1 starts a shield strike as player 0's jab is about to land."""
    jabber = Fighter(1000, HP, ST, move=JAB_I, move_frame=JAB.startup - 1)
    s = duel(jabber, Fighter(1000 + SHIELD_STRIKE.range, HP, striker_stamina))
    return run(s, [(A.IDLE, do_move(SPECIAL_I))] + [(A.IDLE, A.IDLE)] * SHIELD_STRIKE.startup, LIGHT_VS_HEAVY)


def test_the_shield_absorbs_a_jab_stuns_the_attacker_and_the_strike_lands() -> None:
    s, log = strike_into_jab()
    absorb = JAB.damage * HEAVY_SHIELD.absorb // 100
    assert log[1] == (Absorbed(0, JAB_I),)  # the jab lands on the shield, on the strike's 2nd frame
    landed = [e for events in log for e in events if isinstance(e, Hit)]
    assert landed == [Hit(1, SPECIAL_I, SHIELD_STRIKE.damage)]
    j, striker = s.fighters
    assert striker.hp == HP and striker.stamina == ST - SHIELD_STRIKE.stamina_cost - absorb
    assert j.hp == HP - SHIELD_STRIKE.damage and j.stun == SHIELD_STRIKE.hitstun
    assert j.x == 1000 - SHIELD_STRIKE.knockback  # pushed away like a heavy


def test_absorbing_short_of_stamina_is_debt_that_exhausts_but_is_no_desperation() -> None:
    cost = SHIELD_STRIKE.stamina_cost
    s, log = strike_into_jab(striker_stamina=cost)  # the strike is paid, nothing left for the jab
    assert log[1] == (Absorbed(0, JAB_I, debt=JAB.damage * HEAVY_SHIELD.absorb // 100),)
    assert [e for events in log for e in events if isinstance(e, Hit)] == [Hit(1, SPECIAL_I, SHIELD_STRIKE.damage)]
    striker = s.fighters[1]
    assert striker.stake == 0 and striker.debt > 0
    for _ in range(SHIELD_STRIKE.total - SHIELD_STRIKE.startup):
        s, _ = step(s, (A.IDLE, A.IDLE), LIGHT_VS_HEAVY)
    assert s.fighters[1].exhausted


def test_a_shield_strike_cannot_be_parried() -> None:
    striker = Fighter(1000, HP, ST, move=SPECIAL_I, move_frame=SHIELD_STRIKE.startup)
    parrier = Fighter(1000 + SHIELD_STRIKE.range, HP, ST, move=SPECIAL_I, move_frame=PARRY.startup + 1)
    cfg = Config(movesets=(HEAVY_SHIELD_MOVESET, DEFAULT_MOVESET), shields=(HEAVY_SHIELD, LIGHT_SHIELD))
    _, events = step(duel(striker, parrier), (A.IDLE, A.IDLE), cfg)
    assert events == (Hit(0, SPECIAL_I, SHIELD_STRIKE.damage),)


def test_a_blocked_shield_strike_does_not_push_drains_stamina_and_is_punishable() -> None:
    striker = Fighter(1000, HP, ST, move=SPECIAL_I, move_frame=SHIELD_STRIKE.startup)
    cfg = Config(movesets=(HEAVY_SHIELD_MOVESET, DEFAULT_MOVESET), shields=(HEAVY_SHIELD, LIGHT_SHIELD))
    s, events = step(duel(striker, Fighter(1000 + SHIELD_STRIKE.range, HP, 50, blocking=True)),
                     (A.IDLE, A.BLOCK), cfg)
    assert events == (Blocked(0, SPECIAL_I, chip=0),)
    blocker = s.fighters[1]
    assert blocker.x == 1000 + SHIELD_STRIKE.range and blocker.stamina == 50 - SHIELD_STRIKE.guard_damage
    # the blocker is free well before the striker's recovery ends
    striker_left = SHIELD_STRIKE.total - (SHIELD_STRIKE.startup + 1)
    assert striker_left - SHIELD_STRIKE.blockstun >= 5


def test_the_strike_recovery_has_no_shield() -> None:
    jabber = Fighter(1000, HP, ST, move=JAB_I, move_frame=JAB.startup)
    recovering = Fighter(1000 + JAB.range, HP, ST, move=SPECIAL_I, move_frame=SHIELD_STRIKE.startup + 2)
    s, events = step(duel(jabber, recovering), (A.IDLE, A.IDLE), LIGHT_VS_HEAVY)
    assert events == (Hit(0, JAB_I, JAB.damage),)
    assert s.fighters[1].move is None and s.fighters[1].stun == JAB.hitstun


def test_two_strikes_absorb_each_other_and_nobody_is_stunned() -> None:
    f0 = Fighter(1000, HP, ST, move=SPECIAL_I, move_frame=SHIELD_STRIKE.startup)
    f1 = Fighter(1000 + SHIELD_STRIKE.range, HP, ST, move=SPECIAL_I, move_frame=SHIELD_STRIKE.startup)
    s, events = step(duel(f0, f1), (A.IDLE, A.IDLE), BOTH_HEAVY)
    assert sorted(events, key=lambda e: e.attacker) == [Absorbed(0, SPECIAL_I), Absorbed(1, SPECIAL_I)]
    assert all(f.move == SPECIAL_I and f.stun == 0 and f.hp == HP for f in s.fighters)


@pytest.mark.parametrize("seed", range(4))
def test_heavy_shields_keep_the_mirror_symmetry(seed: int) -> None:
    for s, (a0, a1) in random_play(seed, frames=500, cfg=BOTH_HEAVY):
        _, events = step(s, (a0, a1), BOTH_HEAVY)
        _, mirrored = step(mirror(s, BOTH_HEAVY), (a1, a0), BOTH_HEAVY)
        assert canonical(mirrored) == mirror_events(events)


def test_random_play_with_heavy_shields_absorbs_and_strikes() -> None:
    kinds = {type(e) for seed in range(6) for s, a in random_play(seed, 3000, BOTH_HEAVY)
             for e in step(s, a, BOTH_HEAVY)[1]}
    assert {Hit, Blocked, Absorbed} <= kinds


def test_a_shield_strike_shoves_an_armored_heavy_away() -> None:
    # The heavy's armor keeps it going, but the strike still pushes it out of range.
    striker = Fighter(1000, HP, ST, move=SPECIAL_I, move_frame=SHIELD_STRIKE.startup)
    heavy = Fighter(1000 + SHIELD_STRIKE.range, HP, ST, move=HEAVY_I, move_frame=2)
    cfg = Config(movesets=(HEAVY_SHIELD_MOVESET, DEFAULT_MOVESET), shields=(HEAVY_SHIELD, LIGHT_SHIELD))
    s, events = step(duel(striker, heavy), (A.IDLE, A.IDLE), cfg)
    assert events == (Hit(0, SPECIAL_I, SHIELD_STRIKE.damage, armored=True),)
    h = s.fighters[1]
    assert h.move == HEAVY_I and h.x == 1000 + SHIELD_STRIKE.range + SHIELD_STRIKE.knockback
    assert h.x - s.fighters[0].x > HEAVY.range  # its heavy now lands on nothing
