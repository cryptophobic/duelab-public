"""Bot-vs-bot matches: the one loop that runs two BotSpecs through the core.

Shared by tests, the viewer and later the training env, so the order of RNG
draws (player 0's bot first) and the memory handling live in one place.
"""

from collections.abc import Iterator
from dataclasses import dataclass, replace

from duelab.bot.policy import parametric_policy
from duelab.bot.runtime import BotMemory, bot_act, bot_start, with_rng
from duelab.bot.spec import BotSpec
from duelab.core.events import Event
from duelab.core.state import DEFAULT_CONFIG, Config, State, initial_state
from duelab.core.step import step


def match_config(specs: tuple[BotSpec, BotSpec], base: Config = DEFAULT_CONFIG) -> Config:
    """`base` with each player's moveset and shield taken from its bot."""
    return replace(base, movesets=(specs[0].moveset, specs[1].moveset), shields=(specs[0].shield, specs[1].shield))


@dataclass(frozen=True, slots=True)
class Frame:
    actions: tuple[int, int]
    state: State  # after the step
    events: tuple[Event, ...]


def play(
    specs: tuple[BotSpec, BotSpec], seed: int, base: Config = DEFAULT_CONFIG, max_frames: int | None = None
) -> Iterator[Frame]:
    """One round between two bots, frame by frame, until it ends (or
    max_frames). The same seed replays the same round."""
    cfg = match_config(specs, base)
    state = initial_state(seed, cfg)
    memories: list[BotMemory] = [bot_start(specs[p], p, state) for p in range(2)]
    frames = 0
    while state.outcome is None and (max_frames is None or frames < max_frames):
        actions = [0, 0]
        for player in range(2):
            actions[player], rng, memories[player] = bot_act(
                specs[player], player, state, memories[player], parametric_policy, cfg
            )
            state = with_rng(state, rng)
        pair = (actions[0], actions[1])
        state, events = step(state, pair, cfg)
        frames += 1
        yield Frame(pair, state, events)