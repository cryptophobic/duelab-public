"""Stamina economy: what moves and blocks really cost, played out by the core.

    .venv/bin/python -m duelab.analysis.stamina [--out docs/stamina.html]

You repeat one plan for 15 s against an opponent's plan (both walk in when
out of range), and the page charts both fighters' stamina and HP tick by
tick, marking every move start and whether it was paid in full or started
in debt (stamina below the cost; the fighter is exhausted after such a
move). "Spam" plans attack whenever the core lets them (stamina > 0);
"paid" plans wait until the full cost is there.
Nothing is written by hand: regenerate after changing the core or the moves.
"""

import argparse
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from duelab.analysis.common import describe_event, render_page, tick_activity
from duelab.analysis.matchups import ACTIVITY_CHAR
from duelab.core.moves import LOADOUTS, AttackSpec, Moveset
from duelab.core.state import DEFAULT_CONFIG, Config, Fighter, State, initial_state
from duelab.core.step import MOVE_BASE, Action, current_spec, is_busy, step

TICKS = 225  # 15 s
GAP = 150  # start distance: every attack reaches
STAMINA = {"full": 100, "part": 30}
JAB, HEAVY = 0, 1  # move indices in the default moveset

# plan(me, opponent, gap, moveset) -> action
Plan = Callable[[Fighter, Fighter, int, Moveset], int]


def _attack(move: int, paid: bool) -> Plan:
    def plan(me: Fighter, opp: Fighter, gap: int, moveset: Moveset) -> int:
        spec = moveset[move]
        assert isinstance(spec, AttackSpec)
        if gap > spec.range:
            return Action.FORWARD
        if paid and me.stamina < spec.stamina_cost:
            return Action.IDLE
        return MOVE_BASE + move
    return plan


MINE: dict[str, Plan] = {
    "jab_spam": _attack(JAB, paid=False),
    "jab_paid": _attack(JAB, paid=True),
    "heavy_spam": _attack(HEAVY, paid=False),
    "heavy_paid": _attack(HEAVY, paid=True),
}
THEIRS: dict[str, Plan] = {
    "idle": lambda me, opp, gap, moveset: Action.IDLE,
    "block": lambda me, opp, gap, moveset: Action.BLOCK,
    "hblock": lambda me, opp, gap, moveset: Action.BLOCK,
    "jab_spam": _attack(JAB, paid=False),
}
THEIR_SHIELD = {"hblock": "heavy"}  # the opponent's shield by plan; light otherwise


def play(mine: str, theirs: str, stamina: int, cfg: Config = DEFAULT_CONFIG) -> dict[str, Any]:
    moveset, shield = LOADOUTS[THEIR_SHIELD.get(theirs, "light")]
    cfg = replace(cfg, movesets=(cfg.movesets[0], moveset), shields=(cfg.shields[0], shield))
    start = initial_state(0, cfg)
    left = (cfg.arena_width - GAP) // 2
    state: State = replace(start, fighters=(replace(start.fighters[0], x=left, stamina=stamina),
                                            replace(start.fighters[1], x=left + GAP, stamina=stamina)))
    plans = (MINE[mine], THEIRS[theirs])
    names = (tuple(m.name for m in cfg.movesets[0]), tuple(m.name for m in cfg.movesets[1]))
    series: dict[str, list[Any]] = {k: [] for k in ("st0", "st1", "hp0", "hp1", "act0", "act1")}
    starts: list[list[Any]] = []  # [tick, player, move, stamina before, cost]
    events: list[list[Any]] = []  # [tick, text]
    waited = [0, 0]  # ticks a fighter asked for a move and the core said no (no stamina)
    for tick in range(TICKS):
        f0, f1 = state.fighters
        actions = (plans[0](f0, f1, state.gap(), cfg.movesets[0]), plans[1](f1, f0, state.gap(), cfg.movesets[1]))
        before = state
        state, frame_events = step(state, actions, cfg)
        for i in (0, 1):
            was, now, moveset = before.fighters[i], state.fighters[i], cfg.movesets[i]
            series[f"st{i}"].append(now.stamina)
            series[f"hp{i}"].append(now.hp)
            series[f"act{i}"].append(ACTIVITY_CHAR[tick_activity(was, now, moveset)])
            spec = current_spec(now, moveset)
            if spec is not None and now.move_frame == 1:
                starts.append([tick, i, spec.name, was.stamina, spec.stamina_cost])
            elif actions[i] >= MOVE_BASE and was.stun == 0 and not is_busy(was, moveset) and now.move is None:
                waited[i] += 1  # free to act, asked for a move, didn't get it: no stamina
        events += [[tick, describe_event(e, names)[0]] for e in frame_events]
        if state.outcome is not None:
            break
    return {**{k: "".join(v) if k.startswith("act") else v for k, v in series.items()},
            "starts": starts, "events": events, "waited": waited}


def build_data(cfg: Config = DEFAULT_CONFIG) -> dict[str, Any]:
    runs = {f"{mine}|{theirs}|{name}": play(mine, theirs, value, cfg)
            for mine in MINE for theirs in THEIRS for name, value in STAMINA.items()}
    specs = list(cfg.movesets[0])
    specs += list(dict.fromkeys(s.riposte for s in cfg.movesets[0] if isinstance(s, AttackSpec) and s.riposte))
    moves = []
    for spec in specs:
        row: dict[str, Any] = {"name": spec.name, "cost": spec.stamina_cost, "total": spec.total}
        if isinstance(spec, AttackSpec):
            row |= {"guard_damage": spec.guard_damage, "chip": spec.chip, "damage": spec.damage}
        moves.append(row)
    return {"runs": runs, "mine": list(MINE), "theirs": list(THEIRS), "stamina": STAMINA, "ticks": TICKS,
            "tps": 15, "regen": cfg.regen, "exhaustion_per_debt": cfg.exhaustion_per_debt,
            "desperation": cfg.desperation, "heavy_absorb": LOADOUTS["heavy"][1].absorb, "max_stamina": cfg.max_stamina, "max_hp": cfg.max_hp, "moves": moves}


def render(data: dict[str, Any]) -> str:
    return render_page("stamina_template.html", data)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Generate the stamina economy page from the core.")
    p.add_argument("--out", type=Path, default=Path("docs/stamina.html"))
    args = p.parse_args(argv)
    args.out.write_text(render(build_data()), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
