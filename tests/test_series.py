import math
from pathlib import Path

import pytest

from duelab.agents import series
from duelab.agents.series import Run, mean_ci, plan, read_result, summarize

BOTS = Path(__file__).resolve().parent.parent / "bots"
AGGRESSOR = str(BOTS / "aggressor.json")
TURTLE = str(BOTS / "turtle.json")
HEADER = "time/total_timesteps,eval/aggressor/win_rate,eval/aggressor/hp_margin,eval/noop/win_rate"


def write_run(root: Path, name: str, rows: list[str]) -> Path:
    run_dir = root / "runs" / "s" / name
    run_dir.mkdir(parents=True)
    (run_dir / "progress.csv").write_text("\n".join([HEADER, *rows]) + "\n", encoding="utf-8")
    (run_dir / "model.zip").write_bytes(b"")
    return run_dir


def test_mean_ci_matches_students_t() -> None:
    mean, half = mean_ci([0.0, 0.0, 1.0])
    assert mean == pytest.approx(1 / 3)
    assert half == pytest.approx(4.303 * math.sqrt(1 / 3) / math.sqrt(3))
    assert mean_ci([1.0, 1.0, 1.0]) == (1.0, 0.0)
    assert math.isnan(mean_ci([0.5])[1])


def test_plan_names_runs_by_bot_and_seed() -> None:
    runs = plan([AGGRESSOR, TURTLE], [0, 3])
    assert [r.name for r in runs] == ["aggressor_s0", "aggressor_s3", "turtle_s0", "turtle_s3"]


def test_a_mix_is_one_run_per_seed_against_all_the_bots() -> None:
    runs = plan([AGGRESSOR, TURTLE], [0, 3], mix=True)
    assert [r.name for r in runs] == ["mix_s0", "mix_s3"]
    assert series.train_command("s", runs[0], [])[3:6] == ["--bots", AGGRESSOR, TURTLE]


def test_a_mix_summary_has_a_table_per_bot(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "s" / "mix_s0"
    run_dir.mkdir(parents=True)
    (run_dir / "progress.csv").write_text(
        "time/total_timesteps,eval/aggressor/win_rate,eval/aggressor/hp_margin,"
        "eval/turtle/win_rate,eval/turtle/hp_margin,eval/noop/win_rate\n100,,,,,\n,1.0,0.5,0.0,-0.5,0.0\n",
        encoding="utf-8")
    (run_dir / "model.zip").write_bytes(b"")
    text = summarize("s", plan([AGGRESSOR, TURTLE], [0], mix=True), tmp_path)
    assert "## aggressor (mix)" in text and "## turtle (mix)" in text
    assert "| 0 | 100% | +0.50 | 0% | 100 |" in text and "| 0 | 0% | -0.50 | 0% | — |" in text


def test_read_result_takes_the_final_eval_and_the_first_full_win(tmp_path: Path) -> None:
    # Eval rows carry no step of their own: the last logged step applies.
    run_dir = write_run(tmp_path, "aggressor_s0", [
        "100,,,", ",0.5,0.1,0.0",
        "200,,,", ",1.0,0.9,1.0",
        "300,,,", ",0.95,0.8,0.0",
    ])
    result = read_result(run_dir, "aggressor")
    assert (result.win_rate, result.hp_margin, result.noop_win_rate) == (0.95, 0.8, 0.0)
    assert result.first_full_win == 200


def test_summary_aggregates_seeds_and_skips_unfinished(tmp_path: Path) -> None:
    write_run(tmp_path, "aggressor_s0", ["100,,,", ",1.0,1.0,1.0"])
    write_run(tmp_path, "aggressor_s1", ["100,,,", ",0.0,0.0,0.0"])
    runs = [Run("aggressor", (AGGRESSOR,), ("aggressor",), seed) for seed in range(3)]
    text = summarize("s", runs, tmp_path)
    assert "| 0 | 100% | +1.00 | 100% | 100 |" in text
    assert "| 1 | 0% | +0.00 | 0% | — |" in text
    assert "n=2" in text and "1 of 2 reached 100%" in text


def test_unknown_options_go_to_train_and_bad_ones_fail_early() -> None:
    args, train_args = series.parse_args(["--name", "s", "--bots", AGGRESSOR, "--steps", "10", "--react-delay", "0"])
    assert train_args == ["--steps", "10", "--react-delay", "0"] and args.seeds == [0, 1, 2, 3, 4]
    with pytest.raises(SystemExit):
        series.parse_args(["--name", "s", "--bots", AGGRESSOR, "--steps", "10", "--react-delay", "soon"])


def test_steps_must_be_given() -> None:
    with pytest.raises(SystemExit):
        series.parse_args(["--name", "s", "--bots", AGGRESSOR])
    _, train_args = series.parse_args(["--name", "s", "--bots", AGGRESSOR, "--steps=10"])
    assert train_args == ["--steps=10"]


def test_series_trains_resumes_and_summarizes(tmp_path: Path) -> None:
    argv = ["--name", "tiny", "--bots", AGGRESSOR, "--seeds", "0", "1", "--jobs", "2",
            "--steps", "1024", "--envs", "2", "--n-steps", "512", "--batch-size", "128",
            "--eval-every", "1024", "--eval-episodes", "2"]
    series.main(argv, root=tmp_path)
    out = tmp_path / "runs" / "tiny"
    assert (out / "aggressor_s0" / "model.zip").exists() and (out / "aggressor_s1" / "model.zip").exists()
    assert (tmp_path / "logs" / "tiny" / "aggressor_s0.log").exists()
    assert "n=2" in (out / "summary.md").read_text(encoding="utf-8")
    # Again: both runs are done, so nothing trains (train would refuse to overwrite them).
    series.main(argv, root=tmp_path)
    # An unfinished run is reported, not overwritten.
    (out / "aggressor_s2").mkdir()
    with pytest.raises(SystemExit):
        series.main([*argv[:6], "0", "1", "2", *argv[8:]], root=tmp_path)


def test_evaluate_prints_a_row_per_run_and_a_column_per_bot() -> None:
    from duelab.agents.evaluate import EvalResult, table

    result = EvalResult(episodes=4, wins=3, losses=1, draws=0, hp_margin=0.25, frames=300.0)
    text = table({"runs/a": {"x": result, "y": result}, "runs/b": {"x": result, "y": result}})
    assert text.splitlines()[0] == "| run | x | y |"
    assert "| runs/b | 75% (+0.25) | 75% (+0.25) |" in text
