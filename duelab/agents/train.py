"""Train an agent against bots.

    .venv/bin/python -m duelab.agents.train --bots bots/aggressor.json \\
        --steps 1000000 --name vs_aggressor

Writes runs/<name>/: model.zip, config.json (arguments + git commit),
progress.csv (SB3 training log plus):

- eval/<bot>/win_rate, hp_margin — every --eval-every steps the deterministic
  policy plays --eval-episodes rounds against each bot and the no-op bot
  (FootsiesGym's initiative test) on fixed seeds, so curves compare like
  with like;
- actions/<kind> — share of each action kind in the last rollout, and
  events/<kind> — agent hits, crits, ripostes, blocks, parries, feints per
  1000 steps: a lock or a spam shows in the curves (literature review).

Defaults since M2.4b: MaskablePPO (sb3-contrib) and the agent's reaction
delay equal to the bot's (`--react-delay bot`).
"""

import argparse
import json
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

from sb3_contrib import MaskablePPO
from stable_baselines3 import PPO
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure

from duelab.agents.evaluate import NOOP_BOT, evaluate_all
from duelab.bot.spec import BotSpec, load_botspec
from duelab.core.events import Blocked, Feinted, Hit, Parried
from duelab.core.moves import DEFAULT_MOVESET, LOADOUTS, Moveset
from duelab.core.state import DEFAULT_CONFIG
from duelab.envs.observation import PREV_ACTION_KINDS, ObservationEncoder, action_kind
from duelab.envs.rewards import PRESETS
from duelab.envs.vs_bot import VsBotEnv

RUNS = Path("runs")
ALGOS: dict[str, type[BaseAlgorithm]] = {"maskable": MaskablePPO, "ppo": PPO}


def policy_act(model: BaseAlgorithm) -> Any:
    """The deterministic policy as an evaluate() ActFn; masks only for MaskablePPO."""
    if isinstance(model, MaskablePPO):
        return lambda obs, mask: int(model.predict(obs, action_masks=mask, deterministic=True)[0])
    return lambda obs, mask: int(model.predict(obs, deterministic=True)[0])


def load_run(run: Path) -> tuple[Any, dict[str, Any]]:
    """A trained run (runs/<name>/) as an ActFn plus its config.json."""
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    model = ALGOS[config["algo"]].load(run / "model.zip", device="cpu")
    shape = model.observation_space.shape
    if shape != (ObservationEncoder.size,):
        raise ValueError(f"{run}: trained on {shape[0] if shape else '?'} observation features, the encoder "
                         f"now has {ObservationEncoder.size} (rules or features changed since): retrain it")
    return policy_act(model), config


class EvalCallback(BaseCallback):
    """Logs eval/<bot>/win_rate and hp_margin every `every` steps."""

    def __init__(self, bots: list[BotSpec], every: int, episodes: int, react_delay: int | None,
                 shield: str = "light") -> None:
        super().__init__()
        self.shield = shield
        self.bots = [*bots, NOOP_BOT]
        self.every = every
        self.episodes = episodes
        self.react_delay = react_delay
        self._next = every

    def _on_step(self) -> bool:
        if self.num_timesteps >= self._next:
            self._next += self.every
            self.run_eval()
        return True

    def run_eval(self) -> None:
        results = evaluate_all(policy_act(self.model), self.bots, self.episodes, react_delay=self.react_delay,
                               shield=self.shield)
        for name, result in results.items():
            self.logger.record(f"eval/{name}/win_rate", result.win_rate)
            self.logger.record(f"eval/{name}/hp_margin", result.hp_margin)
        self.logger.dump(self.num_timesteps)


class ActionStatsCallback(BaseCallback):
    """Per rollout: share of each action kind, and agent events per 1000 steps."""

    def __init__(self, moveset: Moveset = DEFAULT_MOVESET) -> None:
        super().__init__()
        self._moveset = moveset
        self._actions: Counter[str] = Counter()
        self._events: Counter[str] = Counter()
        self._steps = 0

    def _on_step(self) -> bool:
        for action, info in zip(self.locals["actions"], self.locals["infos"]):
            self._actions[action_kind(int(action), self._moveset)] += 1
            self._steps += 1
            for e in info["events"]:
                if e.attacker != info["agent"]:
                    continue
                self._events[type(e).__name__.lower()] += 1
                if isinstance(e, Hit) and e.crit:
                    self._events["crit"] += 1
                if isinstance(e, (Hit, Blocked, Parried, Feinted)) and e.riposte:
                    self._events["riposte"] += 1
        return True

    def _on_rollout_end(self) -> None:
        total = max(1, self._steps)
        for kind in PREV_ACTION_KINDS:
            self.logger.record(f"actions/{kind}", self._actions[kind] / total)
        for kind in ("hit", "crit", "riposte", "blocked", "parried", "feinted"):
            self.logger.record(f"events/{kind}", 1000 * self._events[kind] / total)
        self._actions.clear()
        self._events.clear()
        self._steps = 0


def _git_commit() -> str:
    """HEAD's short hash, with "-dirty" if the code or bot files differ from it
    (new files included): a run is only reproducible from the code it ran."""
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True)
        status = subprocess.run(
            ["git", "status", "--porcelain", "--", "duelab", "bots"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return head.stdout.strip() + ("-dirty" if status.stdout.strip() else "")


def _react_delay(value: str) -> int | None:
    return None if value == "bot" else int(value)


def train(args: argparse.Namespace) -> Path:
    bots = [load_botspec(Path(p)) for p in args.bots]
    out = RUNS / args.name
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(
        json.dumps(vars(args) | {"commit": _git_commit()}, indent=2, default=str) + "\n", encoding="utf-8"
    )
    reward = PRESETS[args.reward]
    react_delay = _react_delay(args.react_delay)
    moveset, shield = LOADOUTS[args.shield]
    venv = make_vec_env(
        lambda: VsBotEnv(bots, ObservationEncoder(), reward=reward, agent_moveset=moveset, base=DEFAULT_CONFIG,
                         agent_shield=shield, decision_interval=args.decision_interval, react_delay=react_delay),
        n_envs=args.envs,
        seed=args.seed,
    )
    model = ALGOS[args.algo](
        "MlpPolicy",
        venv,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        gamma=args.gamma,
        ent_coef=args.ent_coef,
        learning_rate=args.lr,
        seed=args.seed,
        device="cpu",
        verbose=0,
    )
    model.set_logger(configure(str(out), ["csv"]))
    evaluation = EvalCallback(bots, args.eval_every, args.eval_episodes, react_delay, args.shield)
    model.learn(total_timesteps=args.steps, callback=CallbackList([ActionStatsCallback(moveset), evaluation]))
    evaluation.run_eval()  # final point of the curve
    model.save(out / "model.zip")
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train an agent against bots.")
    p.add_argument("--bots", nargs="+", required=True, help="bot files the agent trains against")
    p.add_argument("--name", required=True, help="run name: results go to runs/<name>/")
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--algo", choices=sorted(ALGOS), default="maskable")
    p.add_argument("--reward", choices=sorted(PRESETS), default="damage")
    p.add_argument("--react-delay", default="bot", help="agent's reaction delay in ticks, or 'bot' (as the opponent)")
    p.add_argument("--shield", choices=sorted(LOADOUTS), default="light",
                   help="the agent's shield: light (block + parry) or heavy (block + shield strike)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--envs", type=int, default=8)
    p.add_argument("--decision-interval", type=int, default=1)
    p.add_argument("--n-steps", type=int, default=1024, help="rollout length per env")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--eval-every", type=int, default=100_000)
    p.add_argument("--eval-episodes", type=int, default=40)
    args = p.parse_args(argv)
    _react_delay(args.react_delay)  # fail early on a bad value
    return args


def main(argv: list[str] | None = None) -> None:
    out = train(parse_args(argv))
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
