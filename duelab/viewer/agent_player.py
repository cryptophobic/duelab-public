"""A trained agent as a viewer player (needs the `ml` extra)."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from duelab.agents.train import load_run
from duelab.bot.runtime import delayed_view, first_sight, remember
from duelab.bot.spec import BotSpec, load_botspec
from duelab.core.state import Config, Fighter, State
from duelab.envs.observation import ObservationEncoder
from duelab.envs.vs_bot import action_mask


class AgentPlayer:
    """A trained policy that sees the match as in VsBotEnv: its own fighter
    exactly, the opponent `react_delay` frames late, the same encoder and
    action mask."""

    def __init__(self, name: str, act: Callable[[np.ndarray, np.ndarray], int],
                 player: int, react_delay: int, cfg: Config) -> None:
        self.name = f"agent {name} (delay {react_delay})"
        self._act = act
        self._player = player
        self._delay = react_delay
        self._cfg = cfg
        self._encoder = ObservationEncoder()
        self._seen: tuple[Fighter, ...] = ()
        self._prev_action: int | None = None

    def reset(self, state: State) -> None:
        self._seen = first_sight(state.fighters[1 - self._player], self._delay)
        self._prev_action = None

    def act(self, state: State) -> tuple[int, State]:
        if state.frame > 0:  # the env remembers the opponent after every step
            self._seen = remember(self._seen, state.fighters[1 - self._player])
        view = delayed_view(self._player, state, self._seen[0])
        obs = self._encoder.encode(view, self._player, self._cfg, self._prev_action)
        mask = action_mask(state.fighters[self._player], self._cfg.movesets[self._player])
        self._prev_action = self._act(obs, mask)
        return self._prev_action, state


def _agent_delay(config: dict[str, Any], opponent: BotSpec | None) -> int:
    """The run's react_delay; "bot" means the opponent bot's, as in training,
    or, against a non-bot, that of the first bot the agent trained against."""
    delay = config["react_delay"]
    if delay != "bot":
        return int(delay)
    spec = opponent or load_botspec(Path(config["bots"][0]))
    return spec.policy.react_delay


def load_agent(run: Path, player: int, opponent: BotSpec | None, cfg: Config) -> AgentPlayer:
    """The agent of a trained run (runs/<name>/) playing as `player`."""
    act, config = load_run(run)
    return AgentPlayer(run.name, act, player, _agent_delay(config, opponent), cfg)
