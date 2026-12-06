"""Trace analysis: per-round counts of what an agent and a bot do."""

from collections import Counter

import numpy as np

from duelab.agents.evaluate import NOOP_BOT, evaluate
from duelab.analysis.traces import count_events, trace
from duelab.core.events import Blocked, Dodged, Hit
from duelab.core.moves import JAB, LOADOUTS
from duelab.core.state import Config
from duelab.core.step import MOVE_BASE, Action

MOVES, SHIELD = LOADOUTS["light"]
CFG = Config(movesets=(MOVES, MOVES))
JAB_I = MOVES.index(JAB)


def jabber(obs: np.ndarray, mask: np.ndarray) -> int:
    """Jab whenever it can, else walk in."""
    if mask[MOVE_BASE + JAB_I]:
        return MOVE_BASE + JAB_I
    return int(Action.FORWARD) if mask[Action.FORWARD] else int(Action.IDLE)


def test_events_are_counted_by_side_and_tagged() -> None:
    counts: Counter[str] = Counter()
    count_events(counts, (Hit(0, JAB_I, 25, crit=True, riposte=True, backstab=True),
                          Hit(1, JAB_I, 5, armored=True), Blocked(1, JAB_I, chip=1), Dodged(0, JAB_I)), 0, CFG)
    assert counts == Counter({"Ahit_jab_back": 1, "Admg": 25, "Bhit_jab_arm": 1, "Bdmg": 5,
                              "Bblocked": 1, "Adodged": 1})
    counts.clear()
    count_events(counts, (Hit(0, JAB_I, 10, crit=True),), 1, CFG)  # the agent is player 1 now
    assert counts == Counter({"Bhit_jab_crit": 1, "Bdmg": 10})


def test_a_trace_plays_the_evaluation_rounds() -> None:
    t = trace(jabber, NOOP_BOT, rounds=4)
    assert t.wins == evaluate(jabber, NOOP_BOT, 4, react_delay=None).wins == 4
    # a do-nothing bot: every hit is the agent's jab, and its damage is all the bot lost
    assert set(t.counts) == {"Ahit_jab", "Admg"}
    assert t.counts["Admg"] == 4 * 100 and t.counts["Ahit_jab"] == 4 * 100 // JAB.damage
    assert t.block_share == 0 and 0 < t.mean_frames < 900
    assert "win=4/4" in t.line("x")
