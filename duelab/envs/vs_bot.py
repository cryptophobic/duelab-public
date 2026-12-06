"""VsBotEnv: one agent against a bot, as a gymnasium environment.

Each episode is one round. On reset the env picks a bot from its pool and
the agent's side (left or right), both from the episode seed; the round's
own randomness (the bot's rolls) comes from a PCG seed drawn from it too, so
`reset(seed=s)` replays the same episode for the same agent actions.

One `step` is one agent decision: `decision_interval` core frames with the
same action. RNG order per frame follows `duelab.bot.match`: the bot draws,
then the core steps. The round ending (KO or time limit) terminates the
episode; the time limit is a game rule, so nothing is truncated.

Reaction delay (`react_delay`): the agent sees the opponent as it was that
many frames ago, with the same perception the bots use
(`duelab.bot.runtime`). None = the episode's bot's own react_delay, the
baseline since M2.4b (DESIGN §2: the agent should win by decisions, not by
speed). Its own fighter it sees exactly.

`action_masks()` (for sb3-contrib's MaskablePPO) marks actions that would do
nothing: FEINT with nothing to cancel, a move without stamina, and anything
but IDLE / FEINT while the agent is busy (the core ignores those).
"""

from collections.abc import Sequence
from dataclasses import replace
from typing import Any, Protocol

import gymnasium as gym
import numpy as np

from duelab.bot.policy import parametric_policy
from duelab.bot.runtime import BotMemory, bot_act, bot_start, delayed_view, first_sight, remember, with_rng
from duelab.bot.spec import BotSpec
from duelab.core.events import Event
from duelab.core.moves import DEFAULT_MOVESET, LIGHT_SHIELD, AttackSpec, Moveset, ShieldSpec
from duelab.core.state import DEFAULT_CONFIG, Config, Fighter, State, initial_state
from duelab.core.step import MOVE_BASE, Action, current_spec, is_busy, step
from duelab.envs.rewards import RewardFn, outcome_reward

SEED_BOUND = 2**31  # game seeds are drawn below this


class Encoder(Protocol):
    """Turns the (perceived) state into the agent's observation; the one
    real encoder is duelab.envs.observation.ObservationEncoder."""

    size: int

    def encode(self, state: State, agent: int, cfg: Config, prev_action: int | None = None) -> np.ndarray: ...


def action_mask(me: Fighter, moveset: Moveset) -> np.ndarray:
    """True for the actions of fighter `me` that would do something now."""
    mask = np.zeros(MOVE_BASE + len(moveset), dtype=bool)
    mask[Action.IDLE] = True
    if me.stun > 0:
        return mask
    if is_busy(me, moveset):
        move_spec = current_spec(me, moveset)
        mask[Action.FEINT] = isinstance(move_spec, AttackSpec) and me.move_frame <= move_spec.feint_until
        return mask
    mask[Action.FORWARD] = mask[Action.BACK] = mask[Action.BLOCK] = True
    mask[MOVE_BASE:] = me.stamina > 0
    return mask


class VsBotEnv(gym.Env[np.ndarray, int]):
    metadata = {"render_modes": []}

    def __init__(
        self,
        bots: Sequence[BotSpec],
        encoder: Encoder,
        reward: RewardFn = outcome_reward,
        agent_moveset: Moveset = DEFAULT_MOVESET,
        base: Config = DEFAULT_CONFIG,
        agent_shield: ShieldSpec = LIGHT_SHIELD,
        decision_interval: int = 1,
        random_side: bool = True,
        react_delay: int | None = 0,
    ) -> None:
        if not bots:
            raise ValueError("need at least one bot")
        if decision_interval < 1:
            raise ValueError("decision_interval must be >= 1")
        if react_delay is not None and react_delay < 0:
            raise ValueError("react_delay must be >= 0 (or None: as the bot)")
        self.bots = tuple(bots)
        self.encoder = encoder
        self.reward_fn = reward
        self.agent_moveset = agent_moveset
        self.agent_shield = agent_shield
        self.base = base
        self.decision_interval = decision_interval
        self.random_side = random_side
        self.react_delay = react_delay
        self.action_space = gym.spaces.Discrete(MOVE_BASE + len(agent_moveset))
        self.observation_space = gym.spaces.Box(-1.0, 1.0, shape=(encoder.size,), dtype=np.float32)
        # set by reset()
        self.state: State
        self.cfg: Config
        self.agent = 0
        self.bot: BotSpec
        self._memory: BotMemory
        self._seen: tuple[Fighter, ...]  # the opponent as the agent saw it, oldest first
        self._prev_action: int | None = None
        self.delay = 0  # the agent's react_delay this episode

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self.bot = self.bots[int(self.np_random.integers(len(self.bots)))]
        self.agent = int(self.np_random.integers(2)) if self.random_side else 0
        movesets = [self.agent_moveset, self.agent_moveset]
        movesets[1 - self.agent] = self.bot.moveset
        shields = [self.agent_shield, self.agent_shield]
        shields[1 - self.agent] = self.bot.shield
        self.cfg = replace(self.base, movesets=(movesets[0], movesets[1]), shields=(shields[0], shields[1]))
        self.state = initial_state(int(self.np_random.integers(SEED_BOUND)), self.cfg)
        self._memory = bot_start(self.bot, 1 - self.agent, self.state)
        self.delay = self.bot.policy.react_delay if self.react_delay is None else self.react_delay
        self._seen = first_sight(self.state.fighters[1 - self.agent], self.delay)
        self._prev_action = None
        return self._observe(), self._info(())

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self.state.outcome is not None:
            raise RuntimeError("the round is over: call reset()")
        if not self.action_space.contains(action):
            raise ValueError(f"invalid action {action!r}")
        before = self.state
        events: list[Event] = []
        for _ in range(self.decision_interval):
            bot_action, rng, self._memory = bot_act(
                self.bot, 1 - self.agent, self.state, self._memory, parametric_policy, self.cfg
            )
            actions = [0, 0]
            actions[self.agent] = int(action)
            actions[1 - self.agent] = bot_action
            self.state, frame_events = step(with_rng(self.state, rng), (actions[0], actions[1]), self.cfg)
            self._seen = remember(self._seen, self.state.fighters[1 - self.agent])
            events.extend(frame_events)
            if self.state.outcome is not None:
                break
        self._prev_action = int(action)
        reward = self.reward_fn(before, self.state, tuple(events), self.agent, self.cfg)
        terminated = self.state.outcome is not None
        return self._observe(), reward, terminated, False, self._info(tuple(events))

    def action_masks(self) -> np.ndarray:
        """True for actions that would do something now (MaskablePPO)."""
        return action_mask(self.state.fighters[self.agent], self.cfg.movesets[self.agent])

    def _observe(self) -> np.ndarray:
        view = delayed_view(self.agent, self.state, self._seen[0])
        return self.encoder.encode(view, self.agent, self.cfg, self._prev_action)

    def _info(self, events: tuple[Event, ...]) -> dict[str, Any]:
        return {
            "bot": self.bot.name,
            "agent": self.agent,
            "frame": self.state.frame,
            "outcome": self.state.outcome,
            "react_delay": self.delay,
            "events": events,
        }
