"""Bots that roll: dodging at the last moment (p_dodge) and stabbing a turned back (p_backstab)."""

from dataclasses import replace

import pytest
from helpers import at

from duelab.bot.policy import parametric_policy
from duelab.bot.runtime import bot_act, bot_start, with_rng
from duelab.bot.spec import BotSpec, PolicyParams
from duelab.core import pcg
from duelab.core.events import Event, Hit
from duelab.core.moves import HEAVY, JAB, LOADOUTS, RIPOSTE, ROLL_BACK, ROLL_FORWARD
from duelab.core.state import Config, State
from duelab.core.step import Action, do_move, step

A = Action
MOVES, _ = LOADOUTS["light"]
CFG = Config(movesets=(MOVES, MOVES))
JAB_I, HEAVY_I = MOVES.index(JAB), MOVES.index(HEAVY)
FWD_I, BACK_I = MOVES.index(ROLL_FORWARD), MOVES.index(ROLL_BACK)
QUIET = PolicyParams(p_approach=0, p_attack=0)


def bot(**params: object) -> BotSpec:
    return BotSpec("t", MOVES, replace(QUIET, **params))  # type: ignore[arg-type]


def duel(spec: BotSpec, first: int, gap: int, frames: int = 40) -> tuple[list[int], list[Event], State]:
    """Bot as player 0; player 1 starts move `first` on frame 0, then idles.
    Returns the bot's actions, the events and the last state."""
    s = replace(at(1000, 1000 + gap), rng=pcg.seed(0))
    memory = bot_start(spec, 0, s)
    actions, log = [], []
    for t in range(frames):
        action, rng, memory = bot_act(spec, 0, s, memory, parametric_policy, CFG)
        s, events = step(with_rng(s, rng), (action, do_move(first) if t == 0 else A.IDLE), CFG)
        actions.append(action)
        log.extend(events)
    return actions, log, s


@pytest.mark.parametrize("react_delay", range(0, 7))
def test_a_dodging_bot_rolls_into_the_hit_at_the_last_moment(react_delay: int) -> None:
    actions, log, _ = duel(bot(p_dodge=1000, react_delay=react_delay), HEAVY_I, gap=HEAVY.range)
    rolled = [t for t, a in enumerate(actions) if a in (do_move(FWD_I), do_move(BACK_I))]
    assert len(rolled) == 1
    # the heavy lands on frame `startup` (0-based): the roll's invulnerable frames cover it
    assert rolled[0] <= HEAVY.startup < rolled[0] + ROLL_BACK.startup
    assert not any(isinstance(e, Hit) and e.attacker == 1 for e in log)  # rolled out of reach, or through


def test_too_late_to_dodge_it_doesnt_roll() -> None:
    # a jab lands 3 frames in; seen 6 frames late, it has already landed
    actions, log, _ = duel(bot(p_dodge=1000, react_delay=6), JAB_I, gap=JAB.range)
    assert do_move(FWD_I) not in actions and do_move(BACK_I) not in actions
    assert Hit(1, JAB_I, JAB.damage) in log


@pytest.mark.parametrize("gap, roll", [(150, FWD_I), (ROLL_FORWARD.distance - Config().min_gap, FWD_I),
                                       (HEAVY.range, BACK_I)])
def test_it_rolls_through_when_it_can_pass_else_back(gap: int, roll: int) -> None:
    actions, _, s = duel(bot(p_dodge=1000), HEAVY_I, gap=gap)
    assert do_move(roll) in actions
    passed = s.fighters[0].x > s.fighters[1].x
    assert passed == (roll == FWD_I)


@pytest.mark.parametrize("react_delay", [0, 3, 6])
def test_roll_through_a_heavy_and_stab_its_back(react_delay: int) -> None:
    spec = bot(p_dodge=1000, p_backstab=1000, react_delay=react_delay, attack_weights=(("jab", 1),))
    _, log, _ = duel(spec, HEAVY_I, gap=150)
    assert Hit(0, JAB_I, RIPOSTE.crit_damage, crit=True, riposte=True, backstab=True) in log


def test_no_backstab_without_the_rule() -> None:
    _, log, _ = duel(bot(p_dodge=1000, p_attack=0), HEAVY_I, gap=150)
    assert not any(isinstance(e, Hit) and e.attacker == 0 for e in log)
