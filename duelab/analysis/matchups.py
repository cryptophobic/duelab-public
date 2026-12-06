"""Who beats whom: every pair of simple plans played out by the real core.

    .venv/bin/python -m duelab.analysis.matchups [--out docs/matchups.html]

A plan is what one fighter does from its start tick on: stand, jab, heavy,
heavy cancelled by a feint, hold block, parry (and riposte if it worked).
For each distance, stamina level and start offset (the opponent starts that
many ticks later) both plans run through `step` and the page shows what
happened, tick by tick. Nothing on the page is written by hand, so it can't
drift from the rules: regenerate it after changing the core or the moves.
The page is one HTML file without dependencies.
"""

import argparse
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from duelab.analysis.common import describe_event, render_page, tick_activity
from duelab.core.activity import Activity
from duelab.core.moves import LOADOUTS, ROLL_FORWARD as ROLL_SPEC, AttackSpec, Moveset, Phase, RollSpec
from duelab.core.state import DEFAULT_CONFIG, Config, Fighter, State, initial_state
from duelab.core.step import MOVE_BASE, Action, current_spec, step

JAB, HEAVY, PARRY, ROLL_FORWARD, ROLL_BACK = (MOVE_BASE + i for i in range(5))
SHIELD_STRIKE = PARRY  # the same button: a heavy shield strikes where a light one parries
LEAD_IN = 3  # idle ticks before the earlier plan starts
TAIL = 45  # ticks played after the later plan starts
FEINT_AT = 3  # the feint plan cancels its heavy this many ticks after starting it
OFFSETS = range(-8, 9)
GAPS = {"close": 150, "mid": 220}
STAMINA = {"full": 100, "low": 6}
ACTIVITY_CHAR = {
    Activity.FREE: "F", Activity.STARTUP: "S", Activity.ACTIVE: "A", Activity.RECOVERY: "R",
    Activity.GUARD: "G", Activity.BLOCKSTUN: "B", Activity.HITSTUN: "H", Activity.PARRY_STUN: "P",
    Activity.EXHAUSTED: "X", Activity.ROLL: "D",
}
INVULNERABLE = "I"  # a roll's invulnerable frames, told apart from the rest of the roll

# plan(tick since its start, me, opponent) -> action; ticks before the start are idle.
Plan = Callable[[int, Fighter, Fighter], int]


def _once(action: int) -> Plan:
    return lambda t, me, opp: action if t == 0 else Action.IDLE


def _feint(t: int, me: Fighter, opp: Fighter) -> int:
    return HEAVY if t == 0 else Action.FEINT if t == FEINT_AT else Action.IDLE


def _parry_riposte(t: int, me: Fighter, opp: Fighter) -> int:
    if t == 0:
        return PARRY
    return JAB if opp.parry_stunned else Action.IDLE


def _roll_jab(t: int, me: Fighter, opp: Fighter) -> int:
    """Roll forward, then jab on the first tick the roll is over."""
    return ROLL_FORWARD if t == 0 else JAB if t == ROLL_SPEC.total else Action.IDLE


PLANS: dict[str, Plan] = {
    "idle": lambda t, me, opp: Action.IDLE,
    "jab": _once(JAB),
    "heavy": _once(HEAVY),
    "feint": _feint,
    "block": lambda t, me, opp: Action.BLOCK,
    "parry": _parry_riposte,
    "hblock": lambda t, me, opp: Action.BLOCK,
    "bash": _once(SHIELD_STRIKE),
    "roll": _roll_jab,
    "rollback": _once(ROLL_BACK),
}
# Plans played with a heavy shield; the rest carry a light one.
PLAN_SHIELD = {"hblock": "heavy", "bash": "heavy"}


@dataclass(frozen=True, slots=True)
class Matchup:
    timelines: tuple[str, str]  # one ACTIVITY_CHAR per tick, from the earlier start
    events: tuple[tuple[int, str], ...]  # (tick, description)
    hp: tuple[int, int]  # HP lost by player 0 and player 1
    advantage: int  # ticks player 0 is free before player 1 at the end (negative: after)


def _whiffed(before: Fighter, after: Fighter, moveset: Moveset) -> bool:
    """The move's active part ended without connecting (it went on to recovery); a roll never whiffs."""
    spec_before, spec_after = current_spec(before, moveset), current_spec(after, moveset)
    return (spec_before is not None and not isinstance(spec_before, RollSpec) and spec_after is not None and after.move == before.move
            and spec_before.phase(before.move_frame) == Phase.ACTIVE
            and spec_after.phase(after.move_frame) == Phase.RECOVERY and not after.move_hit)


def _char(before: Fighter, after: Fighter, moveset: Moveset) -> str:
    activity = tick_activity(before, after, moveset)
    spec = current_spec(after, moveset)
    if activity == Activity.ROLL and spec is not None and spec.phase(after.move_frame) == Phase.STARTUP:
        return INVULNERABLE
    return ACTIVITY_CHAR[activity]


def _free_at(timeline: str) -> int:
    """The tick from which the fighter stays free (or guarding) to the end."""
    end = len(timeline)
    while end > 0 and timeline[end - 1] in "FG":
        end -= 1
    return end


def play(plan0: str, plan1: str, gap: int, stamina: int, offset: int, cfg: Config = DEFAULT_CONFIG) -> Matchup:
    """Player 0 runs plan0 and player 1 plan1 `offset` ticks later (earlier if
    negative), `gap` apart, both with `stamina` when the earlier plan starts
    (the later one may regenerate while it waits)."""
    left = (cfg.arena_width - gap) // 2
    start = initial_state(0, cfg)
    state = replace(start, fighters=(replace(start.fighters[0], x=left), replace(start.fighters[1], x=left + gap)))
    starts = (LEAD_IN + max(0, -offset), LEAD_IN + max(0, offset))
    plans = (PLANS[plan0], PLANS[plan1])
    loadouts = (LOADOUTS[PLAN_SHIELD.get(plan0, "light")], LOADOUTS[PLAN_SHIELD.get(plan1, "light")])
    cfg = replace(cfg, movesets=(loadouts[0][0], loadouts[1][0]), shields=(loadouts[0][1], loadouts[1][1]))
    names = (tuple(m.name for m in cfg.movesets[0]), tuple(m.name for m in cfg.movesets[1]))
    chars: tuple[list[str], list[str]] = ([], [])
    events: list[tuple[int, str]] = []
    hp0 = (state.fighters[0].hp, state.fighters[1].hp)
    first = min(starts)
    for tick in range(max(starts) + TAIL):
        if tick == first:  # the lead-in regenerates, so stamina is set when play begins
            f0, f1 = state.fighters
            state = replace(state, fighters=(replace(f0, stamina=stamina), replace(f1, stamina=stamina)))
        actions = [Action.IDLE, Action.IDLE]
        for i in (0, 1):
            if tick >= starts[i]:
                actions[i] = plans[i](tick - starts[i], state.fighters[i], state.fighters[1 - i])
        before = state
        state, frame_events = step(state, (actions[0], actions[1]), cfg)
        if tick >= first:
            for i in (0, 1):
                was, now, moveset = before.fighters[i], state.fighters[i], cfg.movesets[i]
                chars[i].append(_char(was, now, moveset))
                if _whiffed(was, now, moveset):
                    assert now.move is not None
                    events.append((tick - first, f"✋ {('ти', 'суперник')[i]}: {names[i][now.move]} у порожнечу"))
            events += [(tick - first, describe_event(e, names)[0]) for e in frame_events]
        if state.outcome is not None:
            break
    timelines = ("".join(chars[0]), "".join(chars[1]))
    lost = (hp0[0] - state.fighters[0].hp, hp0[1] - state.fighters[1].hp)
    return Matchup(timelines, tuple(events), lost, _free_at(timelines[1]) - _free_at(timelines[0]))


def build_data(cfg: Config = DEFAULT_CONFIG) -> dict[str, Any]:
    cells: dict[str, list[Any]] = {}
    for gap_name, gap in GAPS.items():
        for stamina_name, stamina in STAMINA.items():
            for offset in OFFSETS:
                for plan0 in PLANS:
                    for plan1 in PLANS:
                        m = play(plan0, plan1, gap, stamina, offset, cfg)
                        key = f"{gap_name}|{stamina_name}|{offset}|{plan0}|{plan1}"
                        cells[key] = [m.timelines[0], m.timelines[1], m.events, m.hp[0], m.hp[1], m.advantage]
    moves = {}
    for spec in dict.fromkeys(m for moveset, _ in LOADOUTS.values() for m in moveset):
        moves[spec.name] = {"startup": spec.startup, "active": spec.active, "recovery": spec.recovery,
                            "cost": spec.stamina_cost}
        if isinstance(spec, AttackSpec):
            moves[spec.name] |= {"range": spec.range, "damage": spec.damage}
    return {"plans": list(PLANS), "gaps": GAPS, "stamina": STAMINA, "offsets": list(OFFSETS),
            "feint_at": FEINT_AT, "moves": moves, "cells": cells}


def render(data: dict[str, Any]) -> str:
    return render_page("matchups_template.html", data)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Generate the who-beats-whom page from the core.")
    p.add_argument("--out", type=Path, default=Path("docs/matchups.html"))
    args = p.parse_args(argv)
    args.out.write_text(render(build_data()), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
