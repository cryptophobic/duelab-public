import json
from pathlib import Path

import numpy as np
import pytest

from duelab.agents import train as train_module
from duelab.agents.evaluate import evaluate, evaluate_all
from duelab.bot.spec import BotSpec, PolicyParams, load_botspec
from duelab.core.moves import DEFAULT_MOVESET, JAB, LOADOUTS
from duelab.core.state import DEFAULT_CONFIG
from duelab.core.step import MOVE_BASE, Action, do_move
from duelab.envs.observation import FEATURE_NAMES

BOTS = Path(__file__).resolve().parent.parent / "bots"
AGGRESSOR = load_botspec(BOTS / "aggressor.json")
IDLE_BOT = BotSpec("idle", DEFAULT_MOVESET, PolicyParams(p_approach=0, p_attack=0))
GAP = FEATURE_NAMES.index("gap")


def idle(obs: np.ndarray, mask: np.ndarray) -> int:
    return Action.IDLE


def test_standing_still_loses_to_the_aggressor() -> None:
    result = evaluate(idle, AGGRESSOR, episodes=6)
    assert result.episodes == result.wins + result.losses + result.draws == 6
    assert result.losses == 6 and result.win_rate == 0.0
    assert result.hp_margin < 0


def test_evaluation_is_repeatable() -> None:
    assert evaluate(idle, AGGRESSOR, episodes=4, seed=3) == evaluate(idle, AGGRESSOR, episodes=4, seed=3)


def test_walking_in_and_jabbing_beats_an_idle_bot() -> None:
    def walk_and_jab(obs: np.ndarray, mask: np.ndarray) -> int:
        gap = obs[GAP] * DEFAULT_CONFIG.arena_width
        return do_move(DEFAULT_MOVESET.index(JAB)) if gap <= JAB.range else Action.FORWARD

    result = evaluate(walk_and_jab, IDLE_BOT, episodes=4)
    assert result.wins == 4 and result.hp_margin > 0


def test_evaluate_all_keys_by_bot_name() -> None:
    results = evaluate_all(idle, [AGGRESSOR, IDLE_BOT], episodes=2)
    assert set(results) == {"aggressor", "idle"}


def test_train_writes_a_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train_module, "RUNS", tmp_path)
    args = train_module.parse_args([
        "--bots", str(BOTS / "aggressor.json"), "--name", "tiny", "--steps", "2048",
        "--envs", "2", "--n-steps", "512", "--batch-size", "128", "--eval-every", "1024", "--eval-episodes", "2",
    ])
    out = train_module.train(args)
    assert {p.name for p in out.iterdir()} == {"config.json", "model.zip", "progress.csv"}
    config = json.loads((out / "config.json").read_text())
    assert config["reward"] == "damage" and "commit" in config
    header = (out / "progress.csv").read_text().splitlines()[0]
    assert "eval/aggressor/win_rate" in header
    assert "eval/noop/win_rate" in header  # the initiative test rides along
    assert "actions/attack" in header and "events/hit" in header
    assert config["algo"] == "maskable" and config["react_delay"] == "bot"
    with pytest.raises(FileExistsError):  # never overwrite a run
        train_module.train(args)
    act, loaded = train_module.load_run(out)
    assert loaded == config
    actions = MOVE_BASE + len(LOADOUTS["light"][0])
    assert 0 <= act(np.zeros(len(FEATURE_NAMES), dtype=np.float32), np.ones(actions, dtype=bool)) < actions


def test_plain_ppo_still_trains(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train_module, "RUNS", tmp_path)
    args = train_module.parse_args([
        "--bots", str(BOTS / "turtle.json"), "--name", "ppo", "--steps", "1024", "--algo", "ppo",
        "--react-delay", "0", "--envs", "2", "--n-steps", "256", "--batch-size", "128",
        "--eval-every", "1024", "--eval-episodes", "1",
    ])
    assert (train_module.train(args) / "model.zip").exists()


def test_bad_react_delay_is_rejected_early() -> None:
    with pytest.raises(ValueError):
        train_module.parse_args(["--bots", "x.json", "--name", "n", "--react-delay", "soon"])
