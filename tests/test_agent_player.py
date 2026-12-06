"""The viewer's agent sees and acts exactly as in the training env."""

from pathlib import Path

import numpy as np
import pytest

from duelab.bot.spec import load_botspec
from duelab.core.step import step
from duelab.envs.observation import ObservationEncoder
from duelab.envs.rewards import damage_reward
from duelab.envs.vs_bot import VsBotEnv
from duelab.viewer.agent_player import AgentPlayer, _agent_delay
from duelab.viewer.players import BotPlayer, Player

BOTS = Path(__file__).resolve().parent.parent / "bots"
AGGRESSOR = load_botspec(BOTS / "aggressor.json")


def scripted(obs: np.ndarray, mask: np.ndarray) -> int:
    """Deterministic, observation-dependent choice among the allowed actions."""
    allowed = np.flatnonzero(mask)
    return int(allowed[int(obs.sum() * 1000) % len(allowed)])


@pytest.mark.parametrize("seed, delay", [(0, 0), (1, 3), (2, None), (3, 6)])
def test_viewer_agent_matches_the_env(seed: int, delay: int | None) -> None:
    env = VsBotEnv([AGGRESSOR], ObservationEncoder(), reward=damage_reward, react_delay=delay)
    obs, _ = env.reset(seed=seed)
    start, cfg, agent = env.state, env.cfg, env.agent
    env_seen: list[tuple[np.ndarray, np.ndarray]] = []
    terminated = False
    while not terminated:
        mask = env.action_masks()
        env_seen.append((obs, mask))
        obs, _, terminated, _, _ = env.step(scripted(obs, mask))

    viewer_seen: list[tuple[np.ndarray, np.ndarray]] = []

    def recording(obs: np.ndarray, mask: np.ndarray) -> int:
        viewer_seen.append((obs, mask))
        return scripted(obs, mask)

    me = AgentPlayer("test", recording, agent, env.delay, cfg)
    bot = BotPlayer(AGGRESSOR, 1 - agent, cfg)
    players: list[Player] = [me, bot] if agent == 0 else [bot, me]
    state = start
    for p in players:
        p.reset(state)
    while state.outcome is None:  # the viewer's frame loop
        actions = [0, 0]
        for i, p in enumerate(players):
            actions[i], state = p.act(state)
        state, _ = step(state, (actions[0], actions[1]), cfg)

    assert state == env.state
    assert len(viewer_seen) == len(env_seen)
    for (v_obs, v_mask), (e_obs, e_mask) in zip(viewer_seen, env_seen):
        assert np.array_equal(v_obs, e_obs) and np.array_equal(v_mask, e_mask)


def test_bot_delay_follows_the_opponent_or_the_training_bot() -> None:
    config = {"react_delay": "bot", "bots": [str(BOTS / "turtle.json")]}
    assert _agent_delay(config, AGGRESSOR) == AGGRESSOR.policy.react_delay
    assert _agent_delay(config, None) == load_botspec(BOTS / "turtle.json").policy.react_delay
    assert _agent_delay({"react_delay": "0", "bots": []}, AGGRESSOR) == 0
