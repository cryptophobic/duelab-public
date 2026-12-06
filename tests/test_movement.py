import pytest
from helpers import at, mirror, random_play, xs

from duelab.core.state import Config, initial_state
from duelab.core.step import Action, _split_overlap, step

A = Action
CFG = Config()


def test_initial_state_is_centered() -> None:
    s = initial_state(seed=1)
    assert s.frame == 0
    assert s.gap() == CFG.start_gap
    assert s.fighters[0].x == CFG.arena_width - s.fighters[1].x


def test_forward_and_back_are_relative_to_facing() -> None:
    s, events = step(at(1000, 2000), (A.FORWARD, A.FORWARD))
    assert xs(s) == (1000 + CFG.walk_forward, 2000 - CFG.walk_forward)
    assert events == ()
    s, _ = step(at(1000, 2000), (A.BACK, A.BACK))
    assert xs(s) == (1000 - CFG.walk_back, 2000 + CFG.walk_back)
    s, _ = step(at(1000, 2000), (A.IDLE, A.IDLE))
    assert xs(s) == (1000, 2000)


def test_frame_counter_and_rng_passthrough() -> None:
    s0 = initial_state(seed=3)
    s1, _ = step(s0, (A.IDLE, A.IDLE))
    assert s1.frame == 1
    assert s1.rng == s0.rng


def test_walls_clamp_backward_movement() -> None:
    s, _ = step(at(5, CFG.arena_width - 5), (A.BACK, A.BACK))
    assert xs(s) == (0, CFG.arena_width)


def test_one_walker_stops_at_min_gap() -> None:
    x1 = 1000 + CFG.min_gap + 10
    s, _ = step(at(1000, x1), (A.FORWARD, A.IDLE))
    assert xs(s) == (1010, x1)


def test_both_walkers_share_overlap() -> None:
    s, _ = step(at(1000, 1000 + CFG.min_gap + 10), (A.FORWARD, A.FORWARD))
    assert xs(s) == (1005, 1005 + CFG.min_gap)


def test_odd_overlap_rounds_gap_up_symmetrically() -> None:
    x1 = 1000 + CFG.min_gap + 9
    s, _ = step(at(1000, x1), (A.FORWARD, A.FORWARD))
    assert s.gap() == CFG.min_gap + 1
    assert s.fighters[0].x - 1000 == x1 - s.fighters[1].x


def test_walker_cannot_push_retreating_opponent_through_wall() -> None:
    s, _ = step(at(CFG.arena_width - CFG.min_gap - 5, CFG.arena_width), (A.FORWARD, A.BACK))
    assert xs(s) == (CFG.arena_width - CFG.min_gap, CFG.arena_width)


@pytest.mark.parametrize(
    "overlap, fwd0, fwd1, cuts",
    [
        (10, 25, 25, (5, 5)),
        (9, 25, 25, (5, 5)),  # odd: rounded up, gap ends 1 above min
        (40, 10, 50, (10, 30)),  # player 0 moved less than half
        (40, 50, 10, (30, 10)),  # mirror of the above
        (60, 10, 50, (10, 50)),  # overlap == total forward movement
    ],
)
def test_split_overlap(overlap: int, fwd0: int, fwd1: int, cuts: tuple[int, int]) -> None:
    # Unequal forward moves can't happen with today's shared walk speed;
    # this guards the rule for future per-fighter speeds and lunges.
    assert _split_overlap(overlap, fwd0, fwd1) == cuts


def test_invalid_config_rejected() -> None:
    with pytest.raises(ValueError):
        Config(min_gap=0)
    with pytest.raises(ValueError):
        Config(start_gap=50, min_gap=100)
    with pytest.raises(ValueError):
        Config(walk_back=-1)


@pytest.mark.parametrize("seed", range(5))
def test_invariants_under_random_play(seed: int) -> None:
    for s, actions in random_play(seed, 3000):
        nxt, _ = step(s, actions)
        assert 0 <= nxt.fighters[0].x
        assert nxt.fighters[1].x <= CFG.arena_width
        assert nxt.gap() >= CFG.min_gap


@pytest.mark.parametrize("seed", range(5))
def test_mirror_symmetry(seed: int) -> None:
    for s, (a0, a1) in random_play(seed, frames=500):
        nxt, _ = step(s, (a0, a1))
        mirrored, _ = step(mirror(s), (a1, a0))
        assert mirrored == mirror(nxt)


def test_replay_is_deterministic() -> None:
    run1 = [s for s, _ in random_play(42, 500)]
    run2 = [s for s, _ in random_play(42, 500)]
    assert run1 == run2