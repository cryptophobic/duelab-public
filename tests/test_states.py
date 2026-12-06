from pathlib import Path

import pytest

from duelab.analysis.states import Graph, build_data, explore, render

PAGE = Path(__file__).resolve().parent.parent / "docs" / "states.html"


@pytest.fixture(scope="module")
def graph() -> Graph:
    # explore() asserts on every tick that its idea of the state matches the core's
    return explore(duels=1000)


def test_only_heavy_can_be_feinted(graph: Graph) -> None:
    assert graph.edges[("STARTUP", "FREE", "feint")] == {"heavy"}
    assert graph.edges[("STARTUP", "EXHAUSTED", "feint")] == {"heavy"}  # feinted in debt


def test_debt_is_always_paid_with_exhaustion_which_only_stands(graph: Graph) -> None:
    # Whatever made the debt, exhaustion comes when the fighter would act again:
    # after a move or a roll, a feint, a blockstun, a hitstun, a parry-stun, or a
    # successful parry (the parrier is freed, then pays).
    into = {(src, cause) for (src, dst, cause) in graph.edges if dst == "EXHAUSTED" and src != dst}
    assert into == {("RECOVERY", "debt"), ("STARTUP", "feint"), ("BLOCKSTUN", "debt"),
                    ("HITSTUN", "debt"), ("PARRY_STUN", "debt"), ("FREE", "debt"), ("ROLL", "debt")}
    out = {(dst, cause) for (src, dst, cause) in graph.edges if src == "EXHAUSTED" and src != dst}
    assert out <= {("FREE", "time"), ("HITSTUN", "crit"), ("HITSTUN", "backstab"), ("KO", "ko")}
    assert ("HITSTUN", "crit") in out


def test_a_hit_on_a_parried_fighter_is_a_crit(graph: Graph) -> None:
    assert ("PARRY_STUN", "HITSTUN", "crit") in graph.edges
    assert ("PARRY_STUN", "HITSTUN", "hit") not in graph.edges
    assert ("EXHAUSTED", "HITSTUN", "hit") not in graph.edges


def test_a_block_never_breaks(graph: Graph) -> None:
    out_of_guard = {(dst, cause) for (src, dst, cause) in graph.edges if src == "GUARD"}
    assert out_of_guard == {("FREE", "release"), ("STARTUP", "start"), ("ROLL", "start"), ("BLOCKSTUN", "blocked")}
    assert ("BLOCKSTUN", "EXHAUSTED", "debt") in graph.edges  # a block short of stamina


def test_moves_start_only_from_free_or_guard(graph: Graph) -> None:
    assert {src for (src, dst, cause) in graph.edges if cause == "start"} == {"FREE", "GUARD"}
    assert not any(src == "FREE" and dst in ("ACTIVE", "RECOVERY") for (src, dst, _) in graph.edges)


def test_ko_comes_from_a_hit_or_chip(graph: Graph) -> None:
    # A hit stuns, a chip leaves blockstun; on armor the heavy goes on to the end.
    into_ko = {src for (src, dst, _) in graph.edges if dst == "KO"}
    assert {"HITSTUN", "BLOCKSTUN", "STARTUP"} <= into_ko <= {"HITSTUN", "BLOCKSTUN", "STARTUP", "ACTIVE"}


def test_armor_holds_only_against_light_attacks(graph: Graph) -> None:
    assert graph.edges[("STARTUP", "STARTUP", "armored")] >= {"heavy", "jab"}
    assert "RECOVERY" not in {src for (src, dst, cause) in graph.edges if cause == "armored"}


def test_every_state_leads_back_to_free(graph: Graph) -> None:
    nodes = {n for (src, dst, _) in graph.edges for n in (src, dst)} - {"KO"}
    back = {"FREE"}
    while True:
        more = {src for (src, dst, _) in graph.edges if dst in back} - back
        if not more:
            break
        back |= more
    assert nodes <= back


def test_the_page_in_docs_is_up_to_date() -> None:
    # The page is generated from the core. Not a plain `==` assert: pytest's diff
    # of two half-megabyte pages takes minutes.
    if PAGE.read_text(encoding="utf-8") != render(build_data()):
        pytest.fail("docs page is stale: run .venv/bin/python -m duelab.analysis.states")


def test_the_shield_of_a_strike_holds_until_its_recovery(graph: Graph) -> None:
    absorbing = {src for (src, dst, cause) in graph.edges if cause == "absorbed"}
    assert absorbing == {"STARTUP", "ACTIVE"}
    assert {dst for (src, dst, cause) in graph.edges if cause == "bounced"} == {"HITSTUN"}


def test_a_roll_dodges_passes_and_can_be_hit_late(graph: Graph) -> None:
    assert graph.edges[("FREE", "ROLL", "start")] == {"roll_forward", "roll_back"}
    assert ("ROLL", "ROLL", "dodged") in graph.edges and ("ROLL", "HITSTUN", "hit") in graph.edges
    assert "roll_forward" in graph.edges[("ROLL", "ROLL", "passed")]  # a back roll only after being passed
    assert ("ROLL", "FREE", "time") in graph.edges
    # whoever is passed while busy is left with its back turned, the roller never
    turned = {src for (src, dst, cause) in graph.edges if cause == "turned"}
    assert turned and "ROLL" not in turned and "FREE" not in turned and "GUARD" not in turned


def test_a_hit_in_the_back_is_a_backstab_whatever_the_fighter_was_doing(graph: Graph) -> None:
    stabbed = {src for (src, dst, cause) in graph.edges if cause == "backstab"}
    assert stabbed and stabbed <= {"STARTUP", "ACTIVE", "RECOVERY", "HITSTUN", "BLOCKSTUN", "PARRY_STUN", "EXHAUSTED"}
    assert all(dst == "HITSTUN" for (src, dst, cause) in graph.edges if cause == "backstab")
