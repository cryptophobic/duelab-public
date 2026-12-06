"""The fighter's state graph, read off the real core.

    .venv/bin/python -m duelab.analysis.states [--out docs/states.html]

Many short random duels (random HP, stamina, distance and sticky random
actions) run through `step`. On every tick each fighter's activity is read
the way the matchup timelines read it, and every change is recorded with its
cause: a choice, time running out, a hit, a block, a parry, a feint, a KO.
The graph on the page has exactly the transitions the core produced, and the
numbers on them come from the frame data, so it can't drift from the rules.
The moves listed on an edge are those it was seen with: a very rare pairing
(a late riposte catching a fighter in recovery) may be missing.

When control comes back (a move, stun or blockstun ends) the transition goes
through FREE, even if the fighter acts on that same tick: FREE is the point
of choice, which keeps the graph readable.
"""

import argparse
import random
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from duelab.analysis.common import render_page, tick_activity
from duelab.core.events import Absorbed, Blocked, Dodged, Event, Feinted, Hit, Parried
from duelab.core.moves import LOADOUTS, AttackSpec, Moveset, ParrySpec, Phase, RollSpec
from duelab.core.state import DEFAULT_CONFIG, Config, State, initial_state
from duelab.core.step import MOVE_BASE, Action, current_spec, step

DUELS = 5000  # enough for every transition; a few very rare move combinations may still be missed
TICKS = 60
STICKY = 0.7  # chance to repeat the last action, so blocks are held and walks close in
PATIENCE = 24  # a fighter attacks a stunned opponent once at most 0..PATIENCE stun ticks are left
#               (drawn per duel), so early, late and traded ripostes and combos all happen
GAPS = (100, 320)  # start distance range
LOW_HP = 6  # half the fighters start this low, so KOs (chip ones too) happen
KO = "KO"

# Where each state sits on the page (SVG units); a new state needs a place here.
LAYOUT: dict[str, tuple[int, int]] = {
    "FREE": (110, 170), "STARTUP": (335, 170), "ACTIVE": (560, 170), "RECOVERY": (785, 170),
    "GUARD": (110, 420), "BLOCKSTUN": (335, 500), "HITSTUN": (560, 390), "PARRY_STUN": (785, 320),
    "EXHAUSTED": (335, 320), "ROLL": (222, 75),
    KO: (785, 500),
}
LOCKED = {"STARTUP", "ACTIVE", "RECOVERY", "BLOCKSTUN", "HITSTUN", "PARRY_STUN", "EXHAUSTED", "ROLL"}
_PHASE = {Phase.STARTUP: "STARTUP", Phase.ACTIVE: "ACTIVE", Phase.RECOVERY: "RECOVERY"}

# For a "time" edge: which frame-data field says how long the state lasts.
_DURATION = {"STARTUP": "startup", "ACTIVE": "active", "RECOVERY": "recovery", "ROLL": "total",
             "HITSTUN": "hitstun", "BLOCKSTUN": "blockstun", "PARRY_STUN": "parry_stun"}

Edge = tuple[str, str, str]  # (from, to, cause)


@dataclass
class _Track:
    """What the explorer remembers about one fighter between ticks."""
    label: str = "FREE"
    stun_by: str | None = None  # the move whose stun the fighter is in


@dataclass
class Graph:
    edges: dict[Edge, set[str]] = field(default_factory=dict)  # edge -> moves involved

    def add(self, src: str, dst: str, cause: str, moves: Iterable[str | None]) -> None:
        self.edges.setdefault((src, dst, cause), set()).update(m for m in moves if m)


def _spec_name(moveset: Moveset, move: int, riposte: bool) -> str:
    spec = moveset[move]
    if riposte:
        assert isinstance(spec, AttackSpec) and spec.riposte is not None
        return spec.riposte.name
    return spec.name


def _record(graph: Graph, player: int, before: State, after: State, events: tuple[Event, ...],
            track: _Track, cfg: Config) -> None:
    was, now = before.fighters[player], after.fighters[player]
    moveset, theirs = cfg.movesets[player], cfg.movesets[1 - player]
    spec = current_spec(was, moveset)
    about = spec.name if spec is not None else track.stun_by  # what the previous state is about
    prev = track.label

    # Where the fighter's own advance (step 1) takes it this tick, before any hit.
    if was.stun > 0:
        src = prev
    elif spec is not None and was.move_frame < spec.total:
        if any(isinstance(e, Feinted) and e.attacker == player for e in events):
            src = "EXHAUSTED" if now.exhausted else "FREE"  # a feinted debt move still exhausts
            graph.add(prev, src, "feint", [about])
            track.stun_by = about
        else:
            src = "ROLL" if isinstance(spec, RollSpec) else _PHASE[spec.phase(was.move_frame + 1)]
            if src != prev:
                graph.add(prev, src, "time", [about])
    elif not was.exhausted and (now.exhausted or (was.debt > 0 and now.debt == 0 and cfg.exhaustion_per_debt > 0)):
        # the debt is paid: exhausted, even if a hit on this very tick already replaced it
        src = "EXHAUSTED"
        graph.add(prev, src, "debt", [about])
        track.stun_by = about
    else:  # control is back: through FREE, then the choice
        base = prev
        if prev in LOCKED:
            graph.add(prev, "FREE", "time", [about])
            base = "FREE"
        if now.move is not None and now.move_frame == 1:
            src = "ROLL" if isinstance(moveset[now.move], RollSpec) else "STARTUP"
            graph.add(base, src, "start", [_spec_name(moveset, now.move, now.riposte)])
        elif now.blocking:
            src = "GUARD"
            if base != "GUARD":
                graph.add(base, src, "block", [])
        else:
            src = "FREE"
            if base == "GUARD":
                graph.add(base, src, "release", [])

    # Changing places: the roller passes, a busy opponent is left with its back to it.
    if (before.fighters[0].x < before.fighters[1].x) != (after.fighters[0].x < after.fighters[1].x):
        if src == "ROLL" and was.roll_dir and not now.roll_dir and now.move == was.move:  # this roll went through
            graph.add(src, src, "passed", [about])
        elif now.turned and not was.turned:
            roll = current_spec(after.fighters[1 - player], theirs)
            graph.add(src, src, "turned", [roll.name if roll else None])

    # Hits, blocks and parries, applied on top.
    dst = src
    hit_on_me = any(isinstance(e, Hit) and e.attacker != player and not e.armored for e in events)
    for e in events:
        if isinstance(e, Absorbed) and e.attacker == player and not hit_on_me and now.stun > 0:
            mine = _spec_name(moveset, e.move, e.riposte)
            strike = current_spec(before.fighters[1 - player], theirs)
            graph.add(src, "HITSTUN", "bounced", [mine, strike.name if strike else None])
            dst, track.stun_by = "HITSTUN", None
        elif isinstance(e, Absorbed) and e.attacker != player:  # my shield took it, the strike goes on
            mine = current_spec(now, moveset)
            graph.add(src, src, "absorbed", [_spec_name(theirs, e.move, e.riposte), mine.name if mine else None])
        if isinstance(e, Dodged) and e.attacker != player:  # through my invulnerable frames
            mine = current_spec(now, moveset)
            graph.add(src, src, "dodged", [_spec_name(theirs, e.move, e.riposte), mine.name if mine else None])
        if isinstance(e, Parried) and e.attacker == player:
            parry = current_spec(before.fighters[1 - player], theirs)
            assert parry is not None
            graph.add(src, "PARRY_STUN", "parried", [_spec_name(moveset, e.move, e.riposte), parry.name])
            dst, track.stun_by = "PARRY_STUN", parry.name
        elif isinstance(e, Parried):
            graph.add(src, "FREE", "parry_ok", [about, _spec_name(theirs, e.move, e.riposte)])
            dst = "FREE"
        elif isinstance(e, Hit) and e.attacker != player and e.armored:  # damage only, the move goes on
            mine = current_spec(now, moveset)
            graph.add(src, src, "armored", [_spec_name(theirs, e.move, e.riposte), mine.name if mine else None])
        elif isinstance(e, Hit) and e.attacker != player:
            cause = "backstab" if e.backstab else "crit" if e.crit else "hit"
            name = _spec_name(theirs, e.move, e.riposte)
            graph.add(src, "HITSTUN", cause, [name])
            dst, track.stun_by = "HITSTUN", name
        elif isinstance(e, Blocked) and e.attacker != player:
            name = _spec_name(theirs, e.move, e.riposte)
            graph.add(src, "BLOCKSTUN", "blocked", [name])
            dst, track.stun_by = "BLOCKSTUN", name

    seen = tick_activity(was, now, moveset).name
    assert dst == seen, f"explorer lost track: {prev} -> {dst}, the core says {seen}"
    if after.outcome is not None and now.hp == 0:
        graph.add(dst, KO, "ko", [])
    track.label = dst


def _random_start(rng: random.Random, cfg: Config) -> State:
    state = initial_state(rng.randrange(1 << 30), cfg)
    gap = rng.randint(*GAPS)
    left = (cfg.arena_width - gap) // 2
    fighters = tuple(
        replace(f, x=left + i * gap, hp=rng.randint(1, LOW_HP if rng.random() < 0.5 else cfg.max_hp),
                stamina=rng.randint(0, cfg.max_stamina))
        for i, f in enumerate(state.fighters))
    return replace(state, fighters=(fighters[0], fighters[1]))


def explore(cfg: Config = DEFAULT_CONFIG, duels: int = DUELS, seed: int = 0) -> Graph:
    rng = random.Random(seed)
    graph = Graph()
    loadouts = list(LOADOUTS.values())
    base = cfg
    for _ in range(duels):
        # each fighter carries a random shield (and its moveset)
        picks = (rng.choice(loadouts), rng.choice(loadouts))
        cfg = replace(base, movesets=(picks[0][0], picks[1][0]), shields=(picks[0][1], picks[1][1]))
        n_actions = [MOVE_BASE + len(m) for m in cfg.movesets]
        state = _random_start(rng, cfg)
        tracks = (_Track(), _Track())
        last = [int(Action.IDLE), int(Action.IDLE)]
        patience = [rng.randint(0, PATIENCE), rng.randint(0, PATIENCE)]
        for _ in range(TICKS):
            for i in (0, 1):
                if 0 < state.fighters[1 - i].stun <= patience[i]:
                    last[i] = rng.randrange(MOVE_BASE, n_actions[i])
                elif rng.random() >= STICKY:
                    last[i] = rng.randrange(n_actions[i])
            before = state
            state, events = step(state, (last[0], last[1]), cfg)
            for i in (0, 1):
                _record(graph, i, before, state, events, tracks[i], cfg)
            if state.outcome is not None:
                break
    return graph


def _frames(moves: Iterable[str], attr: str, specs: dict[str, AttackSpec | ParrySpec]) -> dict[str, int]:
    return {m: getattr(specs[m], attr) for m in sorted(moves) if hasattr(specs[m], attr)}


def build_data(cfg: Config = DEFAULT_CONFIG, graph: Graph | None = None) -> dict[str, Any]:
    graph = graph or explore(cfg)
    specs: dict[str, AttackSpec | ParrySpec] = {}
    for moveset in (*cfg.movesets, *(m for m, _ in LOADOUTS.values())):
        for spec in moveset:
            specs[spec.name] = spec
            if isinstance(spec, AttackSpec) and spec.riposte is not None:
                specs[spec.riposte.name] = spec.riposte
    nodes = sorted({n for (src, dst, _) in graph.edges for n in (src, dst)}, key=list(LAYOUT).index)
    missing = [n for n in nodes if n not in LAYOUT]
    assert not missing, f"no place on the page for states {missing}: add them to LAYOUT"
    edges = []
    for (src, dst, cause), moves in sorted(graph.edges.items(), key=lambda kv: (nodes.index(kv[0][0]),
                                                                                  nodes.index(kv[0][1]), kv[0][2])):
        numbers: dict[str, dict[str, int]] = {}
        if cause == "time":
            if src in _DURATION:  # exhaustion lasts by the debt, not by frame data
                numbers["duration"] = _frames(moves, _DURATION[src], specs)
        elif cause in ("start", "debt"):
            numbers["cost"] = _frames(moves, "stamina_cost", specs)
        elif cause == "feint":
            numbers["feint_until"] = _frames(moves, "feint_until", specs)
        elif cause == "armored":
            numbers["damage"] = _frames(moves, "damage", specs)
        elif cause == "bounced":
            numbers["guard_stun"] = _frames(moves, "guard_stun", specs)
        elif cause in ("hit", "crit", "backstab"):
            numbers["damage"] = _frames(moves, "damage" if cause == "hit" else "crit_damage", specs)
            numbers["hitstun"] = _frames(moves, "hitstun", specs)
        elif cause == "blocked":
            numbers["chip"] = _frames(moves, "chip", specs)
            numbers["guard_damage"] = _frames(moves, "guard_damage", specs)
            numbers["blockstun"] = _frames(moves, "blockstun", specs)
        elif cause == "parried":
            numbers["parry_stun"] = _frames(moves, "parry_stun", specs)
        edges.append({"from": src, "to": dst, "cause": cause, "moves": sorted(moves), "numbers": numbers})
    return {"nodes": [{"id": n, "x": LAYOUT[n][0], "y": LAYOUT[n][1]} for n in nodes], "edges": edges,
            "moves": sorted(specs), "regen": cfg.regen, "exhaustion_per_debt": cfg.exhaustion_per_debt}


def render(data: dict[str, Any]) -> str:
    return render_page("states_template.html", data)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Generate the fighter state graph page from the core.")
    p.add_argument("--out", type=Path, default=Path("docs/states.html"))
    args = p.parse_args(argv)
    args.out.write_text(render(build_data()), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
