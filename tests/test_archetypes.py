"""The archetype bots in bots/*.json: they load, matches replay, and each one
stands out from the others by its own trait against the same reference bot."""

from collections import Counter
from pathlib import Path

import pytest

from duelab.bot.match import match_config, play
from duelab.bot.spec import BotSpec, PolicyParams, load_botspec
from duelab.core.events import Blocked, Hit, Parried
from duelab.core.moves import DEFAULT_MOVESET
from duelab.core.state import Config
from duelab.core.step import MOVE_BASE, Action

BOTS_DIR = Path(__file__).resolve().parent.parent / "bots"
ARCHETYPES = ("aggressor", "counterpuncher", "turtle")

# A middle-of-the-road opponent every archetype is measured against.
REFERENCE = BotSpec("reference", DEFAULT_MOVESET, PolicyParams(
    react_delay=5, preferred_gap=220, p_approach=600, p_attack=80, p_feint=150,
    p_block=300, p_parry=150, p_whiff_punish=400, p_riposte=500,
))
SEEDS = range(10)


def archetype(name: str) -> BotSpec:
    return load_botspec(BOTS_DIR / f"{name}.json")


def test_every_bot_file_loads_and_is_named_after_its_file() -> None:
    files = sorted(BOTS_DIR.glob("**/*.json"))  # heldout/ too
    assert {f.stem for f in files} >= set(ARCHETYPES)
    for f in files:
        assert load_botspec(f).name == f.stem


def test_match_config_takes_movesets_from_the_bots() -> None:
    short = BotSpec("short", DEFAULT_MOVESET[:2], PolicyParams())
    cfg = match_config((short, REFERENCE), Config(max_hp=50))
    assert cfg.movesets == (DEFAULT_MOVESET[:2], DEFAULT_MOVESET)
    assert cfg.max_hp == 50


def test_a_match_replays_from_its_seed_and_ends() -> None:
    bots = (archetype("aggressor"), REFERENCE)
    first = list(play(bots, seed=3))
    assert first == list(play(bots, seed=3))
    assert first[-1].state.outcome is not None
    assert len(list(play(bots, seed=3, max_frames=50))) == 50


def traits(name: str) -> dict[str, float]:
    """Per-1000-frame rates of what the archetype (player 0) does."""
    counts: Counter[str] = Counter()
    frames = 0
    for seed in SEEDS:
        for frame in play((archetype(name), REFERENCE), seed):
            frames += 1
            action = frame.actions[0]
            counts["attacks"] += action >= MOVE_BASE
            counts["retreats"] += action == Action.BACK
            for e in frame.events:
                if e.attacker == 1:  # the reference attacking the archetype
                    counts["blocks"] += isinstance(e, Blocked)
                    counts["parries"] += isinstance(e, Parried)
                else:
                    counts["ripostes"] += isinstance(e, Hit) and e.riposte
    return {k: 1000 * v / frames for k, v in counts.items()} | {"frames": frames}


@pytest.fixture(scope="module")
def measured() -> dict[str, dict[str, float]]:
    return {name: traits(name) for name in ARCHETYPES}


def leader(measured: dict[str, dict[str, float]], trait: str) -> str:
    return max(ARCHETYPES, key=lambda name: measured[name].get(trait, 0))


def test_aggressor_attacks_most(measured: dict[str, dict[str, float]]) -> None:
    rates = {name: measured[name].get("attacks", 0) for name in ARCHETYPES}
    assert rates["aggressor"] > rates["counterpuncher"] > rates["turtle"]
    # Since M2.4a the counterpuncher wakes up guarding and so escapes the
    # reference bot's jab pressure, which gives it time to attack; since heavy
    # armor (2026-10-29) those jabs no longer stop its heavies either: from
    # 2.6x down to 1.9x.
    assert rates["aggressor"] > 1.5 * rates["counterpuncher"]


def test_turtle_blocks_and_retreats_most(measured: dict[str, dict[str, float]]) -> None:
    assert leader(measured, "blocks") == "turtle"
    assert leader(measured, "retreats") == "turtle"


def test_counterpuncher_parries_and_ripostes_most(measured: dict[str, dict[str, float]]) -> None:
    assert leader(measured, "parries") == "counterpuncher"
    assert leader(measured, "ripostes") == "counterpuncher"