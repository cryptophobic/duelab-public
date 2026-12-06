import pytest

from duelab.core import pcg

# Output of the reference C implementation (pcg32-demo): pcg32_srandom(42, 54).
PCG32_REFERENCE = [0xA15C02B7, 0x7B47F409, 0xBA1D3330, 0x83D2F293, 0xBFA4784B, 0xCBED606E]


def _draw(rng: pcg.Rng, n: int) -> tuple[list[int], pcg.Rng]:
    out = []
    for _ in range(n):
        v, rng = pcg.next_u32(rng)
        out.append(v)
    return out, rng


def test_matches_reference_implementation() -> None:
    out, _ = _draw(pcg.seed(42, 54), len(PCG32_REFERENCE))
    assert out == PCG32_REFERENCE


def test_same_seed_same_stream() -> None:
    assert _draw(pcg.seed(123), 50)[0] == _draw(pcg.seed(123), 50)[0]


def test_different_seed_or_sequence_differs() -> None:
    base = _draw(pcg.seed(1, 1), 10)[0]
    assert _draw(pcg.seed(2, 1), 10)[0] != base
    assert _draw(pcg.seed(1, 2), 10)[0] != base


def test_draw_does_not_mutate_and_is_replayable() -> None:
    rng0 = pcg.seed(7)
    v1, rng1 = pcg.next_u32(rng0)
    v2, _ = pcg.next_u32(rng0)
    assert v1 == v2
    assert rng1 != rng0


def test_below_range_and_coverage() -> None:
    rng = pcg.seed(99)
    seen = set()
    for _ in range(2000):
        v, rng = pcg.below(rng, 7)
        assert 0 <= v < 7
        seen.add(v)
    assert seen == set(range(7))


def test_chance_edges_and_rate() -> None:
    rng = pcg.seed(5)
    hits = 0
    for _ in range(10_000):
        always, rng = pcg.chance(rng, 1, 1)
        never, rng = pcg.chance(rng, 0, 1)
        assert always and not never
        hit, rng = pcg.chance(rng, 600, 1000)
        hits += hit
    assert 5800 < hits < 6200


@pytest.mark.parametrize("n", [0, -1, 2**32 + 1])
def test_below_rejects_bad_bound(n: int) -> None:
    with pytest.raises(ValueError):
        pcg.below(pcg.seed(0), n)


def test_chance_rejects_bad_probability() -> None:
    with pytest.raises(ValueError):
        pcg.chance(pcg.seed(0), 3, 2)