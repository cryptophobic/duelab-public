from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from duelab.bot.spec import BotSpec, PolicyParams, load_botspec
from duelab.core.moves import DEFAULT_MOVESET
from duelab.core.state import Config, Outcome, State
from duelab.core.step import MOVE_BASE, Action, do_move
from duelab.envs.rewards import outcome_reward
from duelab.envs.vs_bot import VsBotEnv

BOTS = Path(__file__).resolve().parent.parent / "bots"
ARCHETYPES = [load_botspec(BOTS / f"{n}.json") for n in ("aggressor", "counterpuncher", "turtle")]
IDLE_BOT = BotSpec("idle", DEFAULT_MOVESET, PolicyParams(p_approach=0, p_attack=0))


class StubEncoder:
    """Test-only: the real encoder arrives in M2 iteration 2."""

    size = 4

    def encode(self, state: State, agent: int, cfg: Config, prev_action: int | None = None) -> np.ndarray:
        me, opp = state.fighters[agent], state.fighters[1 - agent]
        return np.array(
            [me.x / cfg.arena_width, opp.x / cfg.arena_width, me.hp / cfg.max_hp, opp.hp / cfg.max_hp],
            dtype=np.float32,
        )


def make_env(bots: list[BotSpec] = ARCHETYPES, **kwargs: object) -> VsBotEnv:
    return VsBotEnv(bots, StubEncoder(), **kwargs)  # type: ignore[arg-type]


def run(env: VsBotEnv, actions: list[int]) -> list[tuple[np.ndarray, float, bool, dict[str, object]]]:
    out = []
    for a in actions:
        obs, reward, terminated, truncated, info = env.step(a)
        assert not truncated
        out.append((obs, reward, terminated, info))
        if terminated:
            break
    return out


def test_passes_gymnasium_env_checker() -> None:
    check_env(make_env(), skip_render_check=True)


def test_spaces() -> None:
    env = make_env()
    assert env.action_space.n == MOVE_BASE + len(DEFAULT_MOVESET)
    assert env.observation_space.shape == (StubEncoder.size,)


def test_same_seed_replays_the_episode() -> None:
    actions = [Action.FORWARD] * 30 + [do_move(0)] * 200
    first, second = make_env(), make_env()
    obs1, info1 = first.reset(seed=11)
    obs2, info2 = second.reset(seed=11)
    assert np.array_equal(obs1, obs2) and info1["bot"] == info2["bot"] and info1["agent"] == info2["agent"]
    r1, r2 = run(first, actions), run(second, actions)
    assert len(r1) == len(r2)
    for (o1, rw1, t1, _), (o2, rw2, t2, _) in zip(r1, r2):
        assert np.array_equal(o1, o2) and rw1 == rw2 and t1 == t2


def test_seeds_cover_every_bot_and_both_sides() -> None:
    env = make_env()
    seen = set()
    for seed in range(60):
        _, info = env.reset(seed=seed)
        seen.add((info["bot"], info["agent"]))
    assert seen == {(b.name, side) for b in ARCHETYPES for side in (0, 1)}


def test_fixed_side_when_not_random() -> None:
    env = make_env(random_side=False)
    for seed in range(10):
        assert env.reset(seed=seed)[1]["agent"] == 0


@pytest.mark.parametrize("seed", range(4))
def test_agent_controls_its_own_fighter_on_either_side(seed: int) -> None:
    env = make_env([IDLE_BOT])
    _, info = env.reset(seed=seed)
    agent = info["agent"]
    x0 = env.state.fighters[agent].x
    env.step(Action.FORWARD)
    toward = 1 if agent == 0 else -1
    assert env.state.fighters[agent].x == x0 + toward * env.cfg.walk_forward


def test_bot_moveset_goes_to_the_bot_side() -> None:
    short = BotSpec("short", DEFAULT_MOVESET[:2], PolicyParams())
    env = make_env([short])
    for seed in range(6):
        _, info = env.reset(seed=seed)
        assert env.cfg.movesets[1 - info["agent"]] == DEFAULT_MOVESET[:2]
        assert env.cfg.movesets[info["agent"]] == DEFAULT_MOVESET


@pytest.mark.parametrize("interval", [1, 3])
def test_decision_interval_frames_per_step(interval: int) -> None:
    env = make_env([IDLE_BOT], decision_interval=interval)
    env.reset(seed=0)
    env.step(Action.IDLE)
    env.step(Action.IDLE)
    assert env.state.frame == 2 * interval


def test_round_end_terminates_with_outcome_reward() -> None:
    env = make_env([IDLE_BOT], base=Config(time_limit=10, max_hp=5))
    env.reset(seed=0)
    steps = run(env, [do_move(0)] * 50)  # jab an idle bot until KO or the limit
    *_, (obs, reward, terminated, info) = steps
    assert terminated and info["outcome"] is not None
    assert reward == outcome_reward(env.state, env.state, (), env.agent, env.cfg)
    assert all(r == 0.0 for _, r, _, _ in steps[:-1])
    with pytest.raises(RuntimeError):
        env.step(Action.IDLE)


def test_win_loss_draw_rewards() -> None:
    win = State(1, (), None, Outcome.P0_WINS)  # type: ignore[arg-type]
    assert outcome_reward(win, win, (), 0, Config()) == 1.0
    assert outcome_reward(win, win, (), 1, Config()) == -1.0
    draw = State(1, (), None, Outcome.DRAW)  # type: ignore[arg-type]
    assert outcome_reward(draw, draw, (), 0, Config()) == 0.0


def test_invalid_action_rejected() -> None:
    env = make_env()
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step(MOVE_BASE + len(DEFAULT_MOVESET))


def test_events_reported_in_info() -> None:
    env = make_env([IDLE_BOT], random_side=False)
    env.reset(seed=0)
    for _ in range(40):  # walk in, then jab
        _, _, _, _, info = env.step(Action.FORWARD)
    hits = []
    for _ in range(10):
        _, _, _, _, info = env.step(do_move(0))
        hits += info["events"]
    assert any(e.attacker == env.agent for e in hits)


def test_stable_baselines_ppo_runs_on_the_env() -> None:
    # Integration smoke test only: a few hundred steps, no learning expected.
    from stable_baselines3 import PPO

    env = make_env(base=Config(time_limit=200))
    model = PPO("MlpPolicy", env, n_steps=128, batch_size=64, n_epochs=1, seed=0, device="cpu", verbose=0)
    model.learn(total_timesteps=256)
    obs, _ = env.reset(seed=1)
    action, _ = model.predict(obs, deterministic=True)
    assert env.action_space.contains(int(action))


def test_damage_reward_counts_hp_both_ways_and_the_outcome() -> None:
    from dataclasses import replace

    from duelab.core import pcg
    from duelab.core.state import Fighter
    from duelab.envs.rewards import damage_reward

    cfg = Config()
    before = State(5, (Fighter(1000, 100, 100), Fighter(1500, 100, 100)), pcg.seed(0))
    after = replace(before, fighters=(Fighter(1000, 95, 100), Fighter(1500, 88, 100)))
    assert damage_reward(before, after, (), 0, cfg) == pytest.approx((12 - 5) / 100)
    assert damage_reward(before, after, (), 1, cfg) == pytest.approx((5 - 12) / 100)
    ko = replace(after, fighters=(Fighter(1000, 95, 100), Fighter(1500, 0, 100)), outcome=Outcome.P0_WINS)
    assert damage_reward(before, ko, (), 0, cfg) == pytest.approx((100 - 5) / 100 + 1.0)



def test_no_draw_reward_scores_a_draw_as_a_loss() -> None:
    from dataclasses import replace

    from duelab.core import pcg
    from duelab.core.state import Fighter
    from duelab.envs.rewards import damage_reward, no_draw_reward

    cfg = Config()
    before = State(5, (Fighter(1000, 100, 100), Fighter(1500, 100, 100)), pcg.seed(0))
    after = replace(before, fighters=(Fighter(1000, 95, 100), Fighter(1500, 95, 100)))
    assert no_draw_reward(before, after, (), 0, cfg) == damage_reward(before, after, (), 0, cfg)
    draw = replace(after, outcome=Outcome.DRAW)
    assert no_draw_reward(before, draw, (), 0, cfg) == no_draw_reward(before, draw, (), 1, cfg) == -1.0
    won = replace(after, fighters=(Fighter(1000, 95, 100), Fighter(1500, 0, 100)), outcome=Outcome.P0_WINS)
    assert no_draw_reward(before, won, (), 0, cfg) == damage_reward(before, won, (), 0, cfg)


# --- M2.4b: reaction delay and action masks -----------------------------------------


def real_env(bots: list[BotSpec], **kwargs: object) -> VsBotEnv:
    from duelab.envs.observation import ObservationEncoder

    return VsBotEnv(bots, ObservationEncoder(), **kwargs)  # type: ignore[arg-type]


WALKER = BotSpec("walker", DEFAULT_MOVESET, PolicyParams(preferred_gap=0, p_approach=1000, p_attack=0))


@pytest.mark.parametrize("delay", [0, 3])
def test_agent_sees_the_opponent_react_delay_late(delay: int) -> None:
    from duelab.envs.observation import FEATURE_NAMES

    env = real_env([WALKER], react_delay=delay, random_side=False)
    env.reset(seed=0)
    gap = FEATURE_NAMES.index("gap")
    seen, true = [], []
    for _ in range(8):
        obs, *_ = env.step(Action.IDLE)
        seen.append(round(float(obs[gap]) * env.cfg.arena_width))
        true.append(env.state.gap())
    # what the agent sees now is the true gap `delay` frames ago (the walker
    # comes 25 units closer every frame; the agent stands still)
    start = env.cfg.start_gap
    history = [start] * delay + [start] + true
    assert seen == history[1 : 1 + len(seen)]


def test_react_delay_none_follows_the_bot() -> None:
    env = real_env(ARCHETYPES, react_delay=None)
    for seed in range(10):
        _, info = env.reset(seed=seed)
        bot = next(b for b in ARCHETYPES if b.name == info["bot"])
        assert info["react_delay"] == bot.policy.react_delay


def test_masks_when_free() -> None:
    env = real_env([IDLE_BOT], random_side=False)
    env.reset(seed=0)
    mask = env.action_masks()
    assert mask[Action.IDLE] and mask[Action.FORWARD] and mask[Action.BACK] and mask[Action.BLOCK]
    assert not mask[Action.FEINT]  # nothing to cancel
    assert mask[MOVE_BASE:].all()


def test_masks_while_busy_and_without_stamina() -> None:
    from duelab.core.moves import HEAVY

    env = real_env([IDLE_BOT], random_side=False)
    env.reset(seed=0)
    env.step(do_move(DEFAULT_MOVESET.index(HEAVY)))
    mask = env.action_masks()
    assert mask[Action.IDLE] and mask[Action.FEINT]  # heavy can still be feinted
    assert mask.sum() == 2
    env.state = replace(env.state, fighters=(replace(env.state.fighters[0], stamina=0, move=None, move_frame=0),
                                             env.state.fighters[1]))
    assert not env.action_masks()[MOVE_BASE:].any()


def test_previous_action_is_in_the_observation() -> None:
    from duelab.envs.observation import FEATURE_NAMES

    env = real_env([IDLE_BOT], random_side=False)
    obs, _ = env.reset(seed=0)
    kinds = [n for n in FEATURE_NAMES if n.startswith("me.prev_action.")]
    assert not any(obs[FEATURE_NAMES.index(k)] for k in kinds)  # nothing yet
    obs, *_ = env.step(Action.BACK)
    assert obs[FEATURE_NAMES.index("me.prev_action.back")] == 1.0
    obs, *_ = env.step(do_move(DEFAULT_MOVESET.index(next(m for m in DEFAULT_MOVESET if m.name == "parry"))))
    assert obs[FEATURE_NAMES.index("me.prev_action.parry")] == 1.0
