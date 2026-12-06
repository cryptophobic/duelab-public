from pathlib import Path

import pytest

from duelab.analysis.stamina import build_data, play, render
from duelab.core.moves import JAB
from duelab.core.state import DEFAULT_CONFIG

PAGE = Path(__file__).resolve().parent.parent / "docs" / "stamina.html"


def _my_starts(mine: str, theirs: str, stamina: int) -> list[list[int | str]]:
    return [s for s in play(mine, theirs, stamina)["starts"] if s[1] == 0]


def test_spamming_jabs_in_debt_pays_with_exhaustion() -> None:
    run = play("jab_spam", "block", 100)
    debt = [s for s in run["starts"] if s[1] == 0 and s[3] < s[4]]
    assert debt and all(s[3] == 1 for s in debt)  # one tick of regen buys a jab, in debt
    ticks = [s[0] for s in debt]
    exhaustion = (JAB.stamina_cost - 1) * DEFAULT_CONFIG.exhaustion_per_debt
    # the jab, the exhaustion after it, one tick of waiting for stamina
    assert {b - a for a, b in zip(ticks, ticks[1:])} == {JAB.total + exhaustion + 1}
    assert "X" * exhaustion in run["act0"]


def test_paid_plans_never_start_in_debt() -> None:
    for mine in ("jab_paid", "heavy_paid"):
        assert all(s[3] >= s[4] for s in _my_starts(mine, "block", 30))


def test_holding_block_never_regenerates() -> None:
    st = play("jab_spam", "block", 100)["st1"]
    assert all(b <= a for a, b in zip(st, st[1:]))


def test_a_standing_opponent_regenerates() -> None:
    assert max(play("heavy_paid", "idle", 30)["st1"]) > 30


def test_the_page_in_docs_is_up_to_date() -> None:
    # The page is generated from the core. Not a plain `==` assert: pytest's diff
    # of two half-megabyte pages takes minutes.
    if PAGE.read_text(encoding="utf-8") != render(build_data()):
        pytest.fail("docs page is stale: run .venv/bin/python -m duelab.analysis.stamina")
