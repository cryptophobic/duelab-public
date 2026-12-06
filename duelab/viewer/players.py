"""Non-human players for the viewer: stand-in dummies, real bots and trained
agents (duelab.viewer.agent_player, loaded only when asked for: it needs the
`ml` extra).

All share one protocol: `reset(state)` at the start of a round and
`act(state) -> (action, state)` once per frame. The returned state matters
for bots: they advance the match RNG inside it. Dummies return it as is and
draw from their own PCG stream, so they never disturb a bot's randomness.
"""

import json
from dataclasses import replace
from pathlib import Path
from typing import Protocol

from duelab.bot.policy import parametric_policy
from duelab.bot.runtime import BotMemory, bot_act, bot_start, with_rng
from duelab.bot.spec import BotSpec, load_botspec
from duelab.core import pcg
from duelab.core.moves import LOADOUTS, Moveset, ShieldSpec
from duelab.core.state import Config, State
from duelab.core.step import MOVE_BASE, Action

HUMAN = "human"


class Player(Protocol):
    name: str

    def reset(self, state: State) -> None: ...

    def act(self, state: State) -> tuple[int, State]: ...


class IdleDummy:
    name = "idle"

    def reset(self, state: State) -> None:
        pass

    def act(self, state: State) -> tuple[int, State]:
        return Action.IDLE, state


class RandomDummy:
    """Holds a random action for 1..8 frames, like the tests' random play."""

    name = "random"

    def __init__(self, seed: int, moves: int) -> None:
        self._seed = seed
        self._choices = MOVE_BASE + moves
        self.reset(None)

    def reset(self, state: State | None) -> None:
        self._rng = pcg.seed(self._seed, 7)
        self._action = 0
        self._hold = 0

    def act(self, state: State) -> tuple[int, State]:
        if self._hold == 0:
            self._action, self._rng = pcg.below(self._rng, self._choices)
            self._hold, self._rng = pcg.below(self._rng, 8)
        else:
            self._hold -= 1
        return self._action, state


class BotPlayer:
    """A BotSpec driven by the parametric policy, as in `duelab.bot.match`."""

    def __init__(self, spec: BotSpec, player: int, cfg: Config) -> None:
        self.spec = spec
        self.name = f"bot {spec.name}"
        self._player = player
        self._cfg = cfg
        self._memory: BotMemory | None = None

    def reset(self, state: State) -> None:
        self._memory = bot_start(self.spec, self._player, state)

    def act(self, state: State) -> tuple[int, State]:
        assert self._memory is not None, "reset() before act()"
        action, rng, self._memory = bot_act(
            self.spec, self._player, state, self._memory, parametric_policy, self._cfg
        )
        return action, with_rng(state, rng)


def _bot_spec(kind: str) -> BotSpec | None:
    return load_botspec(Path(kind).expanduser()) if kind.endswith(".json") else None


def _is_run(kind: str) -> bool:
    return (Path(kind).expanduser() / "model.zip").is_file()


def _loadout(kind: str, spec: BotSpec | None) -> tuple[Moveset, ShieldSpec]:
    """A bot brings its own moveset and shield; a run carries the shield it
    was trained with; `human`, `idle` and `random` take a light one, or the
    shield named after a colon (`human:heavy`)."""
    if spec is not None:
        return spec.moveset, spec.shield
    if _is_run(kind):
        config = json.loads((Path(kind).expanduser() / "config.json").read_text(encoding="utf-8"))
        return LOADOUTS[config.get("shield", "light")]
    _, _, shield = kind.partition(":")
    if shield and shield not in LOADOUTS:
        raise ValueError(f"{kind!r}: unknown shield, expected one of {sorted(LOADOUTS)}")
    return LOADOUTS[shield or "light"]


def make_players(
    kinds: tuple[str, str], seed: int, base: Config
) -> tuple[Config, tuple[Player | None, Player | None]]:
    """The match config and the two players for `human`, `idle`, `random`
    (each with an optional `:light` / `:heavy` shield), a path to a bot file
    or a trained run directory (runs/<name>/). None stands for a human at the
    keyboard."""
    specs = (_bot_spec(kinds[0]), _bot_spec(kinds[1]))
    loadouts = (_loadout(kinds[0], specs[0]), _loadout(kinds[1], specs[1]))
    cfg = replace(base, movesets=(loadouts[0][0], loadouts[1][0]), shields=(loadouts[0][1], loadouts[1][1]))
    players: list[Player | None] = []
    for player, (spec, kind) in enumerate(zip(specs, (k.partition(":")[0] for k in kinds))):
        if spec is not None:
            players.append(BotPlayer(spec, player, cfg))
        elif _is_run(kind):
            from duelab.viewer.agent_player import load_agent

            players.append(load_agent(Path(kind).expanduser(), player, specs[1 - player], cfg))
        elif kind == HUMAN:
            players.append(None)
        elif kind == "idle":
            players.append(IdleDummy())
        elif kind == "random":
            players.append(RandomDummy(seed + player, len(cfg.movesets[player])))
        else:
            raise ValueError(f"player {player}: expected human, idle, random, a .json bot or a run directory, got {kind!r}")
    return cfg, (players[0], players[1])