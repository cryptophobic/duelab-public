from pathlib import Path

import pytest

from duelab.analysis.matchups import build_data, play, render

PAGE = Path(__file__).resolve().parent.parent / "docs" / "matchups.html"


def test_jab_on_a_standing_opponent_hits_and_leaves_plus_two() -> None:
    m = play("jab", "idle", gap=150, stamina=100, offset=0)
    assert m.hp == (0, 5) and m.advantage == 2
    assert m.timelines[1].count("H") == 7  # hitstun 6 + the tick of the hit


def test_a_blocked_jab_chips_and_leaves_minus_one() -> None:
    m = play("jab", "block", gap=150, stamina=100, offset=0)
    assert m.hp == (0, 1) and m.advantage == -1


def test_low_stamina_holds_the_block_in_debt() -> None:
    m = play("jab", "block", gap=150, stamina=6, offset=0)
    assert m.hp == (0, 1)  # no guard break: only chip
    assert any("борг" in text for _, text in m.events)
    assert "X" in m.timelines[1]  # the blocker pays with exhaustion


def test_parry_catches_a_jab_and_the_riposte_crits() -> None:
    m = play("parry", "jab", gap=150, stamina=100, offset=0)
    assert m.hp == (0, 25)
    assert [text[0] for _, text in m.events] == ["🌀", "💥"]


def test_out_of_range_jab_whiffs() -> None:
    m = play("jab", "idle", gap=220, stamina=100, offset=0)
    assert m.hp == (0, 0) and m.advantage < 0
    assert any(text.startswith("✋") for _, text in m.events)


@pytest.mark.parametrize("offset", [-3, 0, 4])
def test_matchups_are_mirror_consistent(offset: int) -> None:
    # Swapping who is "you" swaps the HP losses and negates the advantage.
    for a, b in [("jab", "heavy"), ("feint", "parry"), ("block", "heavy")]:
        m, w = play(a, b, 150, 100, offset), play(b, a, 150, 100, -offset)
        assert m.hp == (w.hp[1], w.hp[0]) and m.advantage == -w.advantage


def test_the_page_in_docs_is_up_to_date() -> None:
    # The page is generated from the core. Not a plain `==` assert: pytest's diff
    # of two half-megabyte pages takes minutes.
    if PAGE.read_text(encoding="utf-8") != render(build_data()):
        pytest.fail("docs page is stale: run .venv/bin/python -m duelab.analysis.matchups")


def test_a_shield_strike_absorbs_a_jab_and_pushes() -> None:
    m = play("bash", "jab", gap=150, stamina=100, offset=0)
    assert m.hp == (0, 4)  # the jab is absorbed, the strike lands
    assert any("поглинає" in text for _, text in m.events)


def test_a_blocked_shield_strike_is_punishable() -> None:
    assert play("block", "bash", gap=150, stamina=100, offset=0).advantage >= 5


def test_a_heavy_shield_block_takes_no_chip() -> None:
    assert play("hblock", "heavy", gap=150, stamina=100, offset=0).hp == (0, 0)
    assert play("block", "heavy", gap=150, stamina=100, offset=0).hp[0] > 0
