"""Evaluate a policy against bots: deterministic play on fixed episode seeds.

The same seeds give the same episodes (bot, side, round seed), so two models
are compared on identical fights. NOOP_BOT, a bot that does nothing, is the
literature's "no-op" test (FootsiesGym): an agent that only reacts can't
beat it — winning against it shows initiative.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from duelab.bot.spec import BotSpec, PolicyParams
from duelab.core.moves import DEFAULT_MOVESET, LOADOUTS
from duelab.core.state import DEFAULT_CONFIG, Config, Outcome
from duelab.envs.observation import ObservationEncoder
from duelab.envs.rewards import outcome_reward
from duelab.envs.vs_bot import VsBotEnv

# (observation, action mask) -> action. For an SB3 model:
# lambda obs, mask: int(model.predict(obs, action_masks=mask, deterministic=True)[0])
ActFn = Callable[[np.ndarray, np.ndarray], int]

NOOP_BOT = BotSpec("noop", DEFAULT_MOVESET, PolicyParams(p_approach=0, p_attack=0))


@dataclass(frozen=True, slots=True)
class EvalResult:
    episodes: int
    wins: int
    losses: int
    draws: int
    hp_margin: float  # mean (agent HP - opponent HP) / max_hp at the end
    frames: float  # mean round length

    @property
    def win_rate(self) -> float:
        return self.wins / self.episodes


def evaluate(
    act: ActFn, bot: BotSpec, episodes: int, seed: int = 10_000,
    base: Config = DEFAULT_CONFIG, react_delay: int | None = 0, shield: str = "light",
) -> EvalResult:
    """Play `episodes` rounds against `bot`, sides drawn from the seeds; the
    agent carries `shield` (a key of LOADOUTS), as it was trained."""
    moveset, agent_shield = LOADOUTS[shield]
    env = VsBotEnv([bot], ObservationEncoder(), reward=outcome_reward, agent_moveset=moveset, base=base,
                   agent_shield=agent_shield, react_delay=react_delay)
    wins = losses = draws = 0
    margin = frames = 0.0
    for episode in range(episodes):
        obs, info = env.reset(seed=seed + episode)
        terminated = False
        while not terminated:
            obs, _, terminated, _, info = env.step(act(obs, env.action_masks()))
        outcome, agent = info["outcome"], info["agent"]
        if outcome == Outcome.DRAW:
            draws += 1
        elif outcome == (Outcome.P0_WINS if agent == 0 else Outcome.P1_WINS):
            wins += 1
        else:
            losses += 1
        me, opp = env.state.fighters[agent], env.state.fighters[1 - agent]
        margin += (me.hp - opp.hp) / env.cfg.max_hp
        frames += env.state.frame
    return EvalResult(episodes, wins, losses, draws, margin / episodes, frames / episodes)


def evaluate_all(
    act: ActFn, bots: Sequence[BotSpec], episodes: int, seed: int = 10_000,
    base: Config = DEFAULT_CONFIG, react_delay: int | None = 0, shield: str = "light",
) -> dict[str, EvalResult]:
    return {bot.name: evaluate(act, bot, episodes, seed, base, react_delay, shield) for bot in bots}


def _evaluate_run(job: tuple[str, list[str], int]) -> tuple[str, dict[str, EvalResult]]:
    from pathlib import Path

    from duelab.agents.train import _react_delay, load_run  # train imports this module
    from duelab.bot.spec import load_botspec

    run, bot_files, episodes = job
    act, config = load_run(Path(run))
    bots = [load_botspec(Path(f)) for f in bot_files]
    return run, evaluate_all(act, bots, episodes, react_delay=_react_delay(config["react_delay"]),
                             shield=config["shield"])


def table(results: dict[str, dict[str, EvalResult]]) -> str:
    """Markdown: a row per run, a column per bot, win rate and HP margin."""
    bots = list(next(iter(results.values())))
    lines = ["| run | " + " | ".join(bots) + " |", "|---|" + "---|" * len(bots)]
    for run, row in results.items():
        cells = (f"{row[b].win_rate:.0%} ({row[b].hp_margin:+.2f})" for b in bots)
        lines.append(f"| {run} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    """Trained runs against bots they may never have met (generalization):
    each run plays at its own reaction delay and with its own shield."""
    import argparse
    from concurrent.futures import ProcessPoolExecutor

    p = argparse.ArgumentParser(description="Evaluate trained runs against bots; prints a markdown table.")
    p.add_argument("--runs", nargs="+", required=True, help="run directories (runs/<series>/<run>)")
    p.add_argument("--bots", nargs="+", required=True, help="bot files")
    p.add_argument("--episodes", type=int, default=40)
    p.add_argument("--jobs", type=int, default=4, help="runs evaluated at the same time")
    args = p.parse_args(argv)
    jobs = [(run, args.bots, args.episodes) for run in args.runs]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        results = dict(pool.map(_evaluate_run, jobs))
    print(table(results))


if __name__ == "__main__":
    main()
