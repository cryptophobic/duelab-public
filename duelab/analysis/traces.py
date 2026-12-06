"""What a trained agent does to win: replay rounds and count, per round, the
moves and events of both sides.

    .venv/bin/python -m duelab.analysis.traces runs/m2_7_light/mix_s2 [more runs] \\
        [--bots bots/heldout/dodger.json ...] [--rounds 20] [--delay bot|N]

Each run plays `--rounds` rounds against every bot it trained against (or
the `--bots` given), on the evaluation's episode seeds, with its own shield
and, unless `--delay` says otherwise, its own reaction delay. `--delay bot`
replays an agent trained with delay 0 at the bot's delay: a strategy that
only works without delay is the agent's reflexes, not the bot's weakness.

One line per run and bot: wins, share of ticks the agent held block, mean
round length, then per-round counts. `A` is the agent, `B` the bot:
`Ahit_heavy_crit` = crits of the agent's heavy; tags `_back` (in the back),
`_crit`, `_arm` (into armor); `roll_*` rolls started; `dodged` attacks that
went through the other side's roll; `absorbed`, `blocked`, `parried`,
`feint` by whose attack it was.
"""

import argparse
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from duelab.agents.evaluate import ActFn
from duelab.bot.spec import BotSpec, load_botspec
from duelab.core.events import Absorbed, Blocked, Dodged, Event, Feinted, Hit, Parried
from duelab.core.moves import LOADOUTS, RollSpec
from duelab.core.state import Config, Fighter, Outcome
from duelab.envs.observation import ObservationEncoder
from duelab.envs.rewards import outcome_reward
from duelab.envs.vs_bot import VsBotEnv

EPISODE_SEED = 10_000  # as duelab.agents.evaluate: the same rounds as the evaluation

EVENT_NAMES: dict[type, str] = {
    Blocked: "blocked", Absorbed: "absorbed", Parried: "parried", Dodged: "dodged", Feinted: "feint",
}


@dataclass(frozen=True, slots=True)
class Trace:
    bot: str
    rounds: int
    wins: int
    block_share: float  # of the agent's ticks
    mean_frames: float
    counts: Counter[str]  # totals over all rounds

    def per_round(self) -> dict[str, float]:
        return {key: self.counts[key] / self.rounds for key in sorted(self.counts)}

    def line(self, run: str) -> str:
        per = " ".join(f"{key}={value:.1f}" for key, value in self.per_round().items())
        return (f"{run:24s} {self.bot:20s} win={self.wins}/{self.rounds} "
                f"block%={100 * self.block_share:.0f} len={self.mean_frames:.0f} | {per}")


def count_events(counts: Counter[str], events: Sequence[Event], agent: int, cfg: Config) -> None:
    """Add a tick's events to `counts`, from the agent's side (A) or the bot's (B)."""
    for e in events:
        who = "A" if e.attacker == agent else "B"
        if isinstance(e, Hit):
            name = cfg.movesets[e.attacker][e.move].name
            tag = "_back" if e.backstab else "_crit" if e.crit else ""
            counts[f"{who}hit_{name}{tag}{'_arm' if e.armored else ''}"] += 1
            counts[f"{who}dmg"] += e.damage
        else:
            counts[f"{who}{EVENT_NAMES[type(e)]}"] += 1


def count_rolls(counts: Counter[str], fighters: tuple[Fighter, Fighter], agent: int, cfg: Config) -> None:
    """Count a roll on the tick it starts."""
    for player, f in enumerate(fighters):
        if f.move is not None and f.move_frame == 1 and isinstance(cfg.movesets[player][f.move], RollSpec):
            counts[f"{'A' if player == agent else 'B'}{cfg.movesets[player][f.move].name}"] += 1


def trace(act: ActFn, bot: BotSpec, rounds: int, shield: str = "light", react_delay: int | None = None) -> Trace:
    """Play `rounds` rounds against `bot` (`react_delay` None: the bot's) and count."""
    moveset, agent_shield = LOADOUTS[shield]
    env = VsBotEnv([bot], ObservationEncoder(), reward=outcome_reward, agent_moveset=moveset,
                   agent_shield=agent_shield, react_delay=react_delay)
    counts: Counter[str] = Counter()
    wins = ticks = blocking = 0
    for episode in range(rounds):
        obs, info = env.reset(seed=EPISODE_SEED + episode)
        done = False
        while not done:
            obs, _, done, _, info = env.step(act(obs, env.action_masks()))
            ticks += 1
            blocking += env.state.fighters[env.agent].blocking
            count_rolls(counts, env.state.fighters, env.agent, env.cfg)
            count_events(counts, info["events"], env.agent, env.cfg)
        wins += info["outcome"] == (Outcome.P0_WINS if env.agent == 0 else Outcome.P1_WINS)
    return Trace(bot.name, rounds, wins, blocking / max(ticks, 1), ticks / rounds, counts)


def trace_run(run: Path, bot_files: Sequence[str] = (), rounds: int = 20, delay: str | None = None) -> list[Trace]:
    """A trained run against its own bots (or `bot_files`). `delay`: None keeps
    the run's own; "bot" or a number of ticks overrides it."""
    from duelab.agents.train import _react_delay, load_run  # train imports evaluate, which this imports

    act, config = load_run(run)
    react_delay = _react_delay(config["react_delay"] if delay is None else delay)
    files = bot_files or config["bots"]
    return [trace(act, load_botspec(Path(f)), rounds, config["shield"], react_delay) for f in files]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Count what trained agents do, per round, against bots.")
    p.add_argument("runs", nargs="+", type=Path, help="run directories (runs/<series>/<run>)")
    p.add_argument("--bots", nargs="+", default=(), help="bot files (default: the bots each run trained against)")
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--delay", default=None, help="override the agent's reaction delay: 'bot' or ticks")
    args = p.parse_args(argv)
    for run in args.runs:
        for t in trace_run(run, args.bots, args.rounds, args.delay):
            print(t.line(f"{run.parent.name}/{run.name}"), flush=True)


if __name__ == "__main__":
    main()
