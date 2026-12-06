import pytest
from helpers import at, random_play

from duelab.core import pcg
from duelab.core.moves import DEFAULT_MOVESET, JAB
from duelab.core.state import Config, Fighter, Outcome, State
from duelab.core.step import Action, do_move, step

A = Action
CFG = Config()
JAB_I = DEFAULT_MOVESET.index(JAB)
ST = CFG.max_stamina
IDLE2 = (A.IDLE, A.IDLE)


def jab_frames(s: State, actions: tuple[int, int]) -> State:
    s, _ = step(s, actions)
    for _ in range(JAB.startup):
        s, _ = step(s, IDLE2)
    return s


def test_round_in_progress_has_no_outcome() -> None:
    s, _ = step(at(1000, 2000), IDLE2)
    assert s.outcome is None


def test_knockout_wins() -> None:
    s = jab_frames(at(1000, 1000 + JAB.range, hp=JAB.damage), (do_move(JAB_I), A.IDLE))
    assert s.fighters[1].hp == 0
    assert s.outcome == Outcome.P0_WINS


def test_double_knockout_is_a_draw() -> None:
    s = jab_frames(at(1000, 1000 + JAB.range, hp=JAB.damage), (do_move(JAB_I), do_move(JAB_I)))
    assert s.outcome == Outcome.DRAW


@pytest.mark.parametrize(
    "hp0, hp1, outcome",
    [(50, 50, Outcome.DRAW), (51, 50, Outcome.P0_WINS), (50, 51, Outcome.P1_WINS)],
)
def test_time_limit_decides_by_hp(hp0: int, hp1: int, outcome: Outcome) -> None:
    cfg = Config(time_limit=5)
    s = State(0, (Fighter(1000, hp0, ST), Fighter(2000, hp1, ST)), pcg.seed(0))
    for _ in range(4):
        s, _ = step(s, IDLE2, cfg)
        assert s.outcome is None
    s, _ = step(s, IDLE2, cfg)
    assert s.outcome == outcome


def test_step_after_round_end_is_rejected() -> None:
    s = jab_frames(at(1000, 1000 + JAB.range, hp=JAB.damage), (do_move(JAB_I), A.IDLE))
    assert s.outcome is not None
    with pytest.raises(ValueError):
        step(s, IDLE2)


def test_random_play_reaches_every_outcome() -> None:
    # Rounds restart in random_play, so the property tests also cover endings.
    cfg = Config(time_limit=400)
    seen = set()
    for seed in range(10):
        for s, a in random_play(seed, 3000, cfg):
            nxt, _ = step(s, a, cfg)
            if nxt.outcome is not None:
                seen.add(nxt.outcome)
    assert seen == set(Outcome)
