from dataclasses import replace

import pytest
from helpers import at

from duelab.bot.runtime import BotMemory, bot_act, bot_start, delayed_view, with_rng
from duelab.bot.spec import BotSpec, PolicyParams
from duelab.core import pcg
from duelab.core.events import Event
from duelab.core.moves import DEFAULT_MOVESET
from duelab.core.state import Config, State, initial_state
from duelab.core.step import MOVE_BASE, Action, step

A = Action
CFG = Config()


def spec(react_delay: int = 0) -> BotSpec:
    return BotSpec("test", DEFAULT_MOVESET, PolicyParams(react_delay=react_delay))


def random_policy(
    spec: BotSpec, player: int, view: State, rng: pcg.Rng, memory: BotMemory, cfg: Config
) -> tuple[int, pcg.Rng, BotMemory]:
    action, rng = pcg.below(rng, MOVE_BASE + len(spec.moveset))
    return action, rng, memory


class Recorder:
    """A policy that walks forward and remembers what it saw."""

    def __init__(self) -> None:
        self.views: list[State] = []

    def __call__(
        self, spec: BotSpec, player: int, view: State, rng: pcg.Rng, memory: BotMemory, cfg: Config
    ) -> tuple[int, pcg.Rng, BotMemory]:
        self.views.append(view)
        return Action.FORWARD, rng, memory


def walk_opponent(delay: int, frames: int) -> tuple[list[State], list[State]]:
    """Player 0 is a bot; player 1 walks back every frame. Returns the real
    states the bot acted on and what it saw."""
    bot, recorder = spec(delay), Recorder()
    s = at(1000, 1500)
    memory = bot_start(bot, 0, s)
    real = []
    for _ in range(frames):
        real.append(s)
        action, rng, memory = bot_act(bot, 0, s, memory, recorder, CFG)
        s, _ = step(with_rng(s, rng), (action, A.BACK))
    return real, recorder.views


@pytest.mark.parametrize("delay", [0, 1, 4, 10])
def test_bot_sees_opponent_react_delay_frames_late(delay: int) -> None:
    real, views = walk_opponent(delay, 30)
    for t, view in enumerate(views):
        assert view.fighters[1] == real[max(0, t - delay)].fighters[1]


@pytest.mark.parametrize("delay", [0, 4])
def test_bot_knows_its_own_fighter_and_the_clock_exactly(delay: int) -> None:
    real, views = walk_opponent(delay, 20)
    for state, view in zip(real, views):
        assert view.fighters[0] == state.fighters[0]
        assert view.frame == state.frame and view.rng == state.rng


def test_view_for_player_one_delays_player_zero() -> None:
    s = at(1000, 1500)
    old = replace(s.fighters[0], x=900)
    view = delayed_view(1, s, old)
    assert view.fighters == (old, s.fighters[1])


def test_memory_length_is_delay_plus_one() -> None:
    for delay in (0, 3):
        assert len(bot_start(spec(delay), 0, at(1000, 1500)).opponent_seen) == delay + 1


def test_bot_act_is_pure() -> None:
    bot, s = spec(2), at(1000, 1500)
    memory = bot_start(bot, 1, s)
    assert bot_act(bot, 1, s, memory, random_policy, CFG) == bot_act(bot, 1, s, memory, random_policy, CFG)


def test_bot_rng_advances_the_match_rng() -> None:
    bot, s = spec(), at(1000, 1500)
    _, rng, _ = bot_act(bot, 0, s, bot_start(bot, 0, s), random_policy, CFG)
    assert rng != s.rng
    assert with_rng(s, rng).rng == rng


def bot_vs_bot(seed: int, frames: int) -> list[tuple[State, tuple[Event, ...]]]:
    """Two random-policy bots; both draw from the match RNG, player 0 first."""
    bots = (spec(1), spec(3))
    s = initial_state(seed, CFG)
    memories = [bot_start(bots[p], p, s) for p in range(2)]
    log = []
    for _ in range(frames):
        actions = []
        for p in range(2):
            action, rng, memories[p] = bot_act(bots[p], p, s, memories[p], random_policy, CFG)
            s = with_rng(s, rng)
            actions.append(action)
        s, events = step(s, (actions[0], actions[1]), CFG)
        log.append((s, events))
        if s.outcome is not None:
            break
    return log


def test_bot_match_replays_from_its_seed() -> None:
    assert bot_vs_bot(5, 1500) == bot_vs_bot(5, 1500)


def test_different_seeds_give_different_matches() -> None:
    assert bot_vs_bot(5, 300) != bot_vs_bot(6, 300)


def test_invalid_policy_action_is_rejected() -> None:
    bot, s = spec(), at(1000, 1500)

    def broken(
        spec: BotSpec, player: int, view: State, rng: pcg.Rng, memory: BotMemory, cfg: Config
    ) -> tuple[int, pcg.Rng, BotMemory]:
        return MOVE_BASE + len(spec.moveset), rng, memory

    with pytest.raises(ValueError, match="invalid action"):
        bot_act(bot, 0, s, bot_start(bot, 0, s), broken, CFG)

def test_moveset_mismatch_with_config_is_rejected() -> None:
    bot, s = spec(), at(1000, 1500)
    other = Config(movesets=(DEFAULT_MOVESET[:2], DEFAULT_MOVESET))
    with pytest.raises(ValueError, match="another moveset"):
        bot_act(bot, 0, s, bot_start(bot, 0, s), random_policy, other)
