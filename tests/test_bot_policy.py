from collections.abc import Callable, Sequence
from dataclasses import replace

import pytest
from helpers import at

from duelab.bot.policy import parametric_policy
from duelab.bot.runtime import bot_act, bot_start, with_rng
from duelab.bot.spec import BotSpec, PolicyParams
from duelab.core import pcg
from duelab.core.events import Blocked, Event, Feinted, Hit, Parried
from duelab.core.moves import DEFAULT_MOVESET, HEAVY, JAB, PARRY
from duelab.core.state import Config, State
from duelab.core.step import Action, do_move, step

A = Action
CFG = Config()
JAB_I = DEFAULT_MOVESET.index(JAB)
HEAVY_I = DEFAULT_MOVESET.index(HEAVY)
PARRY_I = DEFAULT_MOVESET.index(PARRY)

# Everything off: the bot only does what a test switches on.
QUIET = PolicyParams(p_approach=0, p_attack=0)


def bot(**params: object) -> BotSpec:
    return BotSpec("t", DEFAULT_MOVESET, replace(QUIET, **params))  # type: ignore[arg-type]


Script = Callable[[int], int]  # frame -> player 1's action


def script(actions: Sequence[int]) -> Script:
    return lambda t: actions[t] if t < len(actions) else A.IDLE


def duel(
    spec: BotSpec, opponent: Script, gap: int, frames: int, seed: int = 0, start: State | None = None
) -> list[tuple[State, tuple[Event, ...]]]:
    """Bot as player 0 against a scripted player 1 (from `start` if given)."""
    s = replace(start or at(1000, 1000 + gap), rng=pcg.seed(seed))
    memory = bot_start(spec, 0, s)
    log = []
    for t in range(frames):
        action, rng, memory = bot_act(spec, 0, s, memory, parametric_policy, CFG)
        s, events = step(with_rng(s, rng), (action, opponent(t)), CFG)
        log.append((s, events))
        if s.outcome is not None:
            break
    return log


def events(log: list[tuple[State, tuple[Event, ...]]]) -> list[Event]:
    return [e for _, evs in log for e in evs]


JAB_AT_START = script([do_move(JAB_I)])


def test_quiet_bot_does_nothing() -> None:
    log = duel(bot(), JAB_AT_START, JAB.range, 20)
    assert events(log) == [Hit(1, JAB_I, JAB.damage)]
    assert log[-1][0].fighters[0].x == 1000


def test_block_when_certain() -> None:
    assert events(duel(bot(p_block=1000), JAB_AT_START, JAB.range, 20)) == [Blocked(1, JAB_I, JAB.chip)]


def test_block_chance_is_per_attack_not_per_frame() -> None:
    # 400 independent jabs: with a per-frame roll p_block=300 would block
    # almost every one; once per attack it blocks about 30%.
    blocked = 0
    for seed in range(400):
        evs = events(duel(bot(p_block=300), JAB_AT_START, JAB.range, 12, seed))
        blocked += isinstance(evs[0], Blocked)
    assert 90 <= blocked <= 150


def test_parry_in_time_with_quick_reactions() -> None:
    assert Parried(1, JAB_I) in events(duel(bot(p_parry=1000), JAB_AT_START, JAB.range, 12))


def test_reaction_delay_makes_the_parry_late() -> None:
    evs = events(duel(bot(p_parry=1000, react_delay=3), JAB_AT_START, JAB.range, 12))
    assert evs[0] == Hit(1, JAB_I, JAB.damage)


def test_parry_then_riposte() -> None:
    evs = events(duel(bot(p_parry=1000, p_riposte=1000), JAB_AT_START, JAB.range, 30))
    assert evs[0] == Parried(1, JAB_I)
    hit = evs[1]
    assert isinstance(hit, Hit) and hit.attacker == 0 and hit.crit and hit.riposte


@pytest.mark.parametrize("p_riposte", [0, 1000])
def test_parry_stun_belongs_to_p_riposte(p_riposte: int) -> None:
    # p_attack is maxed, yet only p_riposte decides on a parried opponent.
    stunned = replace(at(1000, 1000 + JAB.range).fighters[1], stun=PARRY.parry_stun, parry_stunned=True)
    start = replace(at(1000, 1000 + JAB.range), fighters=(at(1000, 0).fighters[0], stunned))
    log = duel(bot(p_riposte=p_riposte, p_attack=1000), script([]), JAB.range, PARRY.parry_stun - 2, start=start)
    evs = events(log)
    if p_riposte:
        assert len(evs) == 1 and isinstance(evs[0], Hit) and evs[0].crit and evs[0].riposte
    else:
        assert evs == [] and all(s.fighters[0].move is None for s, _ in log)


@pytest.mark.parametrize("p_punish_exhausted", [0, 1000])
def test_an_exhausted_opponent_belongs_to_p_punish_exhausted(p_punish_exhausted: int) -> None:
    # p_attack is off: only the punish rule can attack the exhausted opponent.
    tired = replace(at(1000, 1000 + JAB.range).fighters[1], stun=20, exhausted=True)
    start = replace(at(1000, 1000 + JAB.range), fighters=(at(1000, 0).fighters[0], tired))
    evs = events(duel(bot(p_punish_exhausted=p_punish_exhausted, p_attack=0), script([]), JAB.range, 15, start=start))
    if p_punish_exhausted:
        assert evs and isinstance(evs[0], Hit) and evs[0].attacker == 0 and evs[0].crit
    else:
        assert evs == []


def test_a_slow_bot_punishes_a_debt_jab_by_reading_the_debt() -> None:
    # The opponent jabs with 1 stamina (a whiff, out of range of nothing: the bot
    # stands right there but blocks nothing). With react_delay 6 the bot can't wait
    # to see the 9-frame exhaustion; it reads the debt during the recovery and its
    # jab lands inside the exhaustion: a crit.
    tired = replace(at(1000, 1000 + JAB.range).fighters[1], stamina=1)
    start = replace(at(1000, 1000 + JAB.range), fighters=(at(1000, 0).fighters[0], tired))
    spec = bot(p_punish_exhausted=1000, p_attack=0, p_block=0, react_delay=6, attack_weights=(("jab", 1),))
    evs = events(duel(spec, script([do_move(JAB_I)]), JAB.range, 30, start=start))
    assert any(isinstance(e, Hit) and e.attacker == 0 and e.crit for e in evs)


@pytest.mark.parametrize("react_delay", [0, 3, 6])
@pytest.mark.parametrize("weights", [(("jab", 1),), (("heavy", 1),), ()])
def test_a_punish_is_only_tried_when_it_lands_inside_the_exhaustion(
    react_delay: int, weights: tuple[tuple[str, int], ...]
) -> None:
    # The opponent jabs in debt from various distances; whatever the bot does
    # about it lands as a crit, or it doesn't attack at all.
    for gap in range(150, 600, 50):
        for stamina in (1, 5, 9):
            tired = replace(at(1000, 1000 + gap).fighters[1], stamina=stamina)
            start = replace(at(1000, 1000 + gap), fighters=(at(1000, 0).fighters[0], tired))
            spec = bot(p_punish_exhausted=1000, react_delay=react_delay, attack_weights=weights)
            hits = [e for e in events(duel(spec, JAB_AT_START, gap, 40, start=start))
                    if isinstance(e, Hit) and e.attacker == 0]
            assert all(h.crit for h in hits), (gap, stamina)


def test_a_blocker_in_debt_is_punished_as_its_blockstun_ends() -> None:
    # The opponent is in blockstun owing 9 stamina: exhausted for 9 frames after it.
    # With react_delay 6, waiting to see the exhaustion would be too late.
    owing = replace(at(1000, 1000 + JAB.range).fighters[1], stamina=0, debt=9, blocking=True, stun=2)
    start = replace(at(1000, 1000 + JAB.range), fighters=(at(1000, 0).fighters[0], owing))
    evs = events(duel(bot(p_punish_exhausted=1000, react_delay=6), script([]), JAB.range, 20, start=start))
    assert any(isinstance(e, Hit) and e.attacker == 0 and e.crit for e in evs)


def test_a_far_away_bot_does_not_chase_a_punish_it_cannot_make() -> None:
    # 450 away, a 9-frame exhaustion: no attack walks in and lands in time.
    tired = replace(at(1000, 1450).fighters[1], stamina=1)
    start = replace(at(1000, 1450), fighters=(at(1000, 0).fighters[0], tired))
    log = duel(bot(p_punish_exhausted=1000, react_delay=4), JAB_AT_START, 450, 30, start=start)
    assert all(s.fighters[0].move is None and s.fighters[0].x == 1000 for s, _ in log)


def test_whiff_punish_walks_in_and_hits_the_recovery() -> None:
    whiff = script([do_move(HEAVY_I)])  # out of range: heavy whiffs
    gap = HEAVY.range + 1
    evs = events(duel(bot(p_whiff_punish=1000), whiff, gap, HEAVY.total))
    assert evs and evs[0].attacker == 0 and isinstance(evs[0], Hit)


def test_attack_weights_pick_the_move() -> None:
    log = duel(bot(p_attack=1000, attack_weights=(("heavy", 1),)), script([]), JAB.range, 2)
    assert log[0][0].fighters[0].move == HEAVY_I


def test_stamina_reserve_stops_attacks() -> None:
    spec = bot(p_attack=1000, stamina_reserve=CFG.max_stamina + 1)
    log = duel(spec, script([]), JAB.range, 30)
    assert all(s.fighters[0].move is None for s, _ in log)


@pytest.mark.parametrize("p_feint, feints", [(1000, 1), (0, 0)])
def test_feint_planned_at_the_start_of_the_attack(p_feint: int, feints: int) -> None:
    spec = bot(p_attack=1000, p_feint=p_feint, attack_weights=(("heavy", 1),))
    evs = events(duel(spec, script([A.BACK] * 40), HEAVY.range, 12))
    assert sum(isinstance(e, Feinted) for e in evs) == feints


@pytest.mark.parametrize("gap", [1000, 150])
def test_spacing_settles_near_preferred_gap(gap: int) -> None:
    spec = bot(p_approach=1000, preferred_gap=400)
    final = duel(spec, script([]), gap, 200)[-1][0]
    assert abs(final.gap() - 400) <= 50


def test_policy_is_deterministic() -> None:
    spec = bot(p_attack=300, p_approach=700, p_block=500, p_parry=300, p_riposte=800, p_whiff_punish=500)
    rnd = script([do_move(JAB_I), A.FORWARD, A.FORWARD, do_move(HEAVY_I)] * 50)
    assert duel(spec, rnd, 600, 300, seed=9) == duel(spec, rnd, 600, 300, seed=9)

JAB_SPAM = lambda t: do_move(JAB_I)  # noqa: E731 — the "jab lock" from M2.3 (EXPERIMENTS.md)


@pytest.mark.parametrize("p_wakeup_guard", [0, 1000])
def test_wakeup_guard_breaks_the_jab_lock(p_wakeup_guard: int) -> None:
    # A slow bot (react_delay 4) can't see a new jab in time: between two
    # jabs it has exactly one free frame. Coming out of hitstun already
    # blocking is the only way out.
    spec = bot(react_delay=4, p_block=1000, p_wakeup_guard=p_wakeup_guard)
    evs = events(duel(spec, JAB_SPAM, JAB.range, 60))
    hits = sum(isinstance(e, Hit) for e in evs)
    blocks = sum(isinstance(e, Blocked) for e in evs)
    if p_wakeup_guard:
        assert hits == 1 and blocks >= 3  # hit once, then guarded every jab
    else:
        assert hits >= 5 and blocks == 0  # locked


def test_wakeup_guard_is_held_only_until_the_view_catches_up() -> None:
    # After one hit and no more attacks, the bot blocks for react_delay + 1
    # frames from the frame its hitstun ends, then is free again.
    delay = 3
    spec = bot(react_delay=delay, p_wakeup_guard=1000)
    log = duel(spec, script([do_move(JAB_I)]), JAB.range, 30)
    hit_frame = next(s.frame for s, evs in log if evs)
    free_from = hit_frame + JAB.hitstun
    guarded = [s.frame for s, _ in log if s.fighters[0].blocking and s.fighters[0].stun == 0]
    assert guarded == list(range(free_from + 1, free_from + delay + 2))
