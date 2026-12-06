import pytest

from duelab.core.intmath import clamp, div, mod


@pytest.mark.parametrize(
    "a, b, q, r",
    [(7, 2, 3, 1), (-7, 2, -4, 1), (0, 5, 0, 0), (-1, 100, -1, 99), (6, 3, 2, 0)],
)
def test_div_mod_floor_semantics(a: int, b: int, q: int, r: int) -> None:
    assert div(a, b) == q
    assert mod(a, b) == r
    assert q * b + r == a


@pytest.mark.parametrize("b", [0, -3])
def test_non_positive_divisor_rejected(b: int) -> None:
    with pytest.raises(ValueError):
        div(1, b)
    with pytest.raises(ValueError):
        mod(1, b)


def test_clamp() -> None:
    assert clamp(-5, 0, 10) == 0
    assert clamp(15, 0, 10) == 10
    assert clamp(4, 0, 10) == 4
    with pytest.raises(ValueError):
        clamp(0, 5, 1)