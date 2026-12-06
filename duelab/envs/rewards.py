"""Reward presets. One function per research goal; the env takes any of them.

A reward function sees the frame before and after the agent's decision (for
decision_interval > 1, the frames in between are summed into `events`) and
returns a float for the agent (player `agent`).
"""

from collections.abc import Callable

from duelab.core.events import Event
from duelab.core.state import Config, Outcome, State

RewardFn = Callable[[State, State, tuple[Event, ...], int, Config], float]


def outcome_reward(before: State, after: State, events: tuple[Event, ...], agent: int, cfg: Config) -> float:
    """+1 for a win, -1 for a loss, 0 otherwise (draws included)."""
    if after.outcome is None or after.outcome == Outcome.DRAW:
        return 0.0
    won = after.outcome == (Outcome.P0_WINS if agent == 0 else Outcome.P1_WINS)
    return 1.0 if won else -1.0


def damage_reward(before: State, after: State, events: tuple[Event, ...], agent: int, cfg: Config) -> float:
    """M2 (finding weaknesses): HP the agent took off the opponent minus HP it
    lost, as a share of max_hp, every step; plus the outcome at the end.
    Chip through a block counts too: HP is HP."""
    opponent = 1 - agent
    dealt = before.fighters[opponent].hp - after.fighters[opponent].hp
    taken = before.fighters[agent].hp - after.fighters[agent].hp
    return (dealt - taken) / cfg.max_hp + outcome_reward(before, after, events, agent, cfg)


def no_draw_reward(before: State, after: State, events: tuple[Event, ...], agent: int, cfg: Config) -> float:
    """damage_reward, but a draw scores as a loss: not playing is no safe harbour
    (M2.6b: punished early attacks drove agents into a no-hit stand-off)."""
    if after.outcome == Outcome.DRAW and before.outcome is None:
        return damage_reward(before, after, events, agent, cfg) - 1.0
    return damage_reward(before, after, events, agent, cfg)


PRESETS: dict[str, RewardFn] = {"outcome": outcome_reward, "damage": damage_reward, "no_draw": no_draw_reward}
