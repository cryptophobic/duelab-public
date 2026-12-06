"""Train one configuration against several bots on several seeds, then
summarize across seeds.

    .venv/bin/python -m duelab.agents.series --name m2_4c_base \\
        --bots bots/aggressor.json bots/turtle.json --seeds 0 1 2 3 4 \\
        --steps 3000000 --jobs 10 [--mix] [any duelab.agents.train option, e.g. --react-delay 0]

--steps is required here: the training budget is part of the experiment and
train's default is easy to miss (a d0 series once ran 1M steps instead of 3M).

Each (bot, seed) is a separate `duelab.agents.train` process (one CPU core
each) writing runs/<name>/<bot>_s<seed>/; its stdout/stderr go to
logs/<name>/<bot>_s<seed>.log. With --mix, each seed is one run against all the
bots at once (a random one per episode), runs/<name>/mix_s<seed>/. Runs that already have model.zip are skipped,
so an interrupted series resumes by running the same command again. A run
directory without model.zip (a crash) is reported and left alone: delete it
to train it again.

At the end (or with --summary only) the final evaluation of every run is
collected into runs/<name>/summary.md: per bot (for a mix, per bot of
the mix) the win rate on each seed,
mean and 95% confidence interval across seeds (Student's t), HP margin,
the no-op initiative test and the step at which the win rate first reached
100%.
"""

import argparse
import csv
import math
import os
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from duelab.agents import train as train_module
from duelab.bot.spec import load_botspec

# The directory duelab is imported from, so the train processes find it even
# when the package is not installed (they may run in another cwd).
PACKAGE_ROOT = Path(__file__).resolve().parents[2]

# Two-sided 95% quantiles of Student's t by degrees of freedom; above 30 the
# normal 1.96 is close enough.
T95 = (
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
    2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
    2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
)


@dataclass(frozen=True, slots=True)
class Run:
    group: str  # the bot's name, or MIX for a run against all of them
    bot_files: tuple[str, ...]
    bots: tuple[str, ...]  # the bots' names (as in their files and in eval/<bot>/... columns)
    seed: int

    @property
    def name(self) -> str:
        return f"{self.group}_s{self.seed}"


MIX = "mix"


@dataclass(frozen=True, slots=True)
class RunResult:
    win_rate: float
    hp_margin: float
    noop_win_rate: float
    first_full_win: int | None  # training step of the first 100% evaluation


def mean_ci(values: list[float]) -> tuple[float, float]:
    """Mean and the half-width of its 95% confidence interval (nan for n=1)."""
    mean = statistics.fmean(values)
    if len(values) < 2:
        return mean, math.nan
    df = len(values) - 1
    t = T95[df - 1] if df <= len(T95) else 1.96
    return mean, t * statistics.stdev(values) / math.sqrt(len(values))


def plan(bot_files: list[str], seeds: list[int], mix: bool = False) -> list[Run]:
    names = [load_botspec(Path(f)).name for f in bot_files]
    if mix:
        return [Run(MIX, tuple(bot_files), tuple(names), seed) for seed in seeds]
    return [Run(name, (f,), (name,), seed) for name, f in zip(names, bot_files) for seed in seeds]


def train_command(series: str, run: Run, train_args: list[str]) -> list[str]:
    return [
        sys.executable, "-m", "duelab.agents.train",
        "--bots", *run.bot_files, "--name", f"{series}/{run.name}", "--seed", str(run.seed),
        *train_args,
    ]


def run_series(series: str, runs: list[Run], train_args: list[str], jobs: int, root: Path) -> list[str]:
    """Train the runs that are missing; returns problems to report."""
    out, logs = root / "runs" / series, root / "logs" / series
    logs.mkdir(parents=True, exist_ok=True)
    todo: list[Run] = []
    problems: list[str] = []
    for run in runs:
        run_dir = out / run.name
        if (run_dir / "model.zip").exists():
            continue
        if run_dir.exists():
            problems.append(f"{run.name}: unfinished run in {run_dir}, delete it to train again")
        else:
            todo.append(run)
    print(f"{series}: {len(runs) - len(todo) - len(problems)} done, {len(todo)} to train, {jobs} at a time")

    env = os.environ | {"PYTHONPATH": os.pathsep.join(filter(None, [str(PACKAGE_ROOT), os.environ.get("PYTHONPATH")]))}

    def train_one(run: Run) -> str | None:
        log = logs / f"{run.name}.log"
        with log.open("w", encoding="utf-8") as f:
            code = subprocess.run(train_command(series, run, train_args), cwd=root, env=env,
                                  stdout=f, stderr=subprocess.STDOUT).returncode
        print(f"  {run.name}: {'ok' if code == 0 else f'FAILED ({code}), see {log}'}", flush=True)
        return None if code == 0 else f"{run.name}: exit code {code}, see {log}"

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        problems += [p for p in pool.map(train_one, todo) if p is not None]
    return problems


def read_result(run_dir: Path, bot: str) -> RunResult:
    """The final evaluation of a finished run from its progress.csv."""
    step = 0
    first_full: int | None = None
    last: dict[str, str] | None = None
    with (run_dir / "progress.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("time/total_timesteps"):
                step = int(float(row["time/total_timesteps"]))
            if not row.get(f"eval/{bot}/win_rate"):
                continue
            last = row
            if first_full is None and float(row[f"eval/{bot}/win_rate"]) >= 1.0:
                first_full = step
    if last is None:
        raise ValueError(f"{run_dir}: no evaluation in progress.csv")
    return RunResult(
        float(last[f"eval/{bot}/win_rate"]), float(last[f"eval/{bot}/hp_margin"]),
        float(last["eval/noop/win_rate"]), first_full,
    )


def _fmt_ci(values: list[float], pct: bool) -> str:
    mean, half = mean_ci(values)
    scale, unit = (100, "%") if pct else (1, "")
    if math.isnan(half):
        return f"{mean * scale:.0f}{unit}" if pct else f"{mean:+.2f}"
    if pct:
        return f"{mean * scale:.0f}% ± {half * scale:.0f}%"
    return f"{mean:+.2f} ± {half:.2f}"


def summarize(series: str, runs: list[Run], root: Path) -> str:
    """A markdown table per bot across the seeds that finished."""
    out = root / "runs" / series
    lines = [f"# {series}", ""]
    for group, bot in dict.fromkeys((run.group, bot) for run in runs for bot in run.bots):
        results: list[tuple[int, RunResult]] = []
        for run in runs:
            if run.group == group and bot in run.bots and (out / run.name / "model.zip").exists():
                results.append((run.seed, read_result(out / run.name, bot)))
        lines += [f"## {bot}" if group == bot else f"## {bot} ({group})", ""]
        if not results:
            lines += ["(no finished runs)", ""]
            continue
        lines += [
            "| seed | win rate | HP margin | vs no-op | 100% first at step |",
            "|---|---|---|---|---|",
        ]
        for seed, r in results:
            first = f"{r.first_full_win:,}" if r.first_full_win is not None else "—"
            lines.append(f"| {seed} | {r.win_rate:.0%} | {r.hp_margin:+.2f} | {r.noop_win_rate:.0%} | {first} |")
        wins = [r.win_rate for _, r in results]
        lines.append(
            f"| **mean ± 95% CI (n={len(results)})** | {_fmt_ci(wins, True)} "
            f"| {_fmt_ci([r.hp_margin for _, r in results], False)} "
            f"| {_fmt_ci([r.noop_win_rate for _, r in results], True)} "
            f"| {sum(r.first_full_win is not None for _, r in results)} of {len(results)} reached 100% |"
        )
        lines.append("")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    p = argparse.ArgumentParser(
        description="Train against several bots on several seeds; summarize across seeds. "
                    "Unknown options are passed on to duelab.agents.train.")
    p.add_argument("--name", required=True, help="series name: runs/<name>/<bot>_s<seed>/")
    p.add_argument("--bots", nargs="+", required=True, help="bot files, one run per bot and seed")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--mix", action="store_true", help="one run per seed against all the bots (a random one per episode)")
    p.add_argument("--jobs", type=int, default=4, help="runs trained at the same time (about one CPU core each)")
    p.add_argument("--summary", action="store_true", help="only summarize finished runs, train nothing")
    args, train_args = p.parse_known_args(argv)
    if not any(a == "--steps" or a.startswith("--steps=") for a in train_args):
        p.error("--steps is required for a series (the training budget belongs in the command)")
    # Fail before starting any process if train would reject the options.
    try:
        train_module.parse_args(["--bots", args.bots[0], "--name", "check", *train_args])
    except ValueError as err:
        p.error(f"train option: {err}")
    if args.jobs < 1:
        p.error("--jobs must be >= 1")
    return args, train_args


def main(argv: list[str] | None = None, root: Path = Path(".")) -> None:
    args, train_args = parse_args(argv)
    runs = plan(args.bots, args.seeds, args.mix)
    problems: list[str] = []
    if not args.summary:
        problems = run_series(args.name, runs, train_args, args.jobs, root)
    summary = summarize(args.name, runs, root)
    (root / "runs" / args.name).mkdir(parents=True, exist_ok=True)
    (root / "runs" / args.name / "summary.md").write_text(summary + "\n", encoding="utf-8")
    print(summary)
    for problem in problems:
        print(f"PROBLEM {problem}", file=sys.stderr)
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
