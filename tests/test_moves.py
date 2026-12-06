import pytest
from helpers import at, random_play

from duelab.core.moves import DEFAULT_MOVESET, JAB, AttackSpec, Phase
from duelab.core.state import Config, Fighter, State
from duelab.core.step import Action, current_spec, do_move, is_busy, step

A = Action
CFG = Config()
JAB_IDX = DEFAULT_MOVESET.index(JAB)


def run(state: State, actions: list[tuple[int, int]]) -> list[State]:
    states = []
    for a in actions:
        state, _ = step(state, a)
        states.append(state)
    return states


def test_phase_timeline() -> None:
    m = AttackSpec(
        "t", startup=2, active=1, recovery=2, stamina_cost=0, range=100,
        damage=1, crit_damage=1, hitstun=0, blockstun=0, chip=1, guard_damage=0,
    )
    assert m.total == 5
    assert [m.phase(i) for i in range(1, 6)] == [
        Phase.STARTUP, Phase.STARTUP, Phase.ACTIVE, Phase.RECOVERY, Phase.RECOVERY,
    ]
    for bad in (0, 6):
        with pytest.raises(ValueError):
            m.phase(bad)


@pytest.mark.parametrize(
    "kwargs",
    [dict(startup=0), dict(active=0), dict(recovery=-1), dict(range=0), dict(damage=-1), dict(hitstun=-1),
     dict(blockstun=-1), dict(chip=0), dict(crit_damage=1), dict(stamina_cost=-1), dict(guard_damage=-1)],
)
def test_invalid_move_rejected(kwargs: dict[str, int]) -> None:
    base = dict(
        startup=3, active=1, recovery=4, stamina_cost=5, range=180,
        damage=2, crit_damage=4, hitstun=5, blockstun=3, chip=1, guard_damage=0,
    )
    with pytest.raises(ValueError):
        AttackSpec("bad", **(base | kwargs))


def test_choosing_attack_is_frame_one() -> None:
    s, _ = step(at(1000, 2000), (do_move(JAB_IDX), A.IDLE))
    assert s.fighters[0].move == JAB_IDX
    assert s.fighters[0].move_frame == 1
    assert JAB.phase(1) == Phase.STARTUP


def test_move_plays_out_then_fighter_is_free_next_frame() -> None:
    s = at(1000, 2000)
    # Choose jab, then spam FORWARD: ignored for the rest of the move.
    states = run(s, [(do_move(JAB_IDX), A.IDLE)] + [(A.FORWARD, A.IDLE)] * JAB.total)
    for i, st in enumerate(states[: JAB.total], start=1):
        f = st.fighters[0]
        assert (f.move, f.move_frame, f.x) == (JAB_IDX, i, 1000)
    assert is_busy(states[JAB.total - 2].fighters[0], DEFAULT_MOVESET)
    assert not is_busy(states[JAB.total - 1].fighters[0], DEFAULT_MOVESET)
    # The frame right after the last recovery frame obeys the action.
    free = states[JAB.total].fighters[0]
    assert free.move is None and free.move_frame == 0
    assert free.x == 1000 + CFG.walk_forward


def test_attack_can_be_chained_right_after_recovery() -> None:
    s = at(1000, 2000)
    states = run(s, [(do_move(JAB_IDX), A.IDLE)] * (JAB.total + 1))
    last = states[-1].fighters[0]
    assert (last.move, last.move_frame) == (JAB_IDX, 1)


def test_attacking_fighter_does_not_move_but_opponent_can() -> None:
    s, _ = step(at(1000, 2000), (do_move(JAB_IDX), A.FORWARD))
    assert s.fighters[0].x == 1000
    assert s.fighters[1].x == 2000 - CFG.walk_forward


@pytest.mark.parametrize("bad", [-1, do_move(len(DEFAULT_MOVESET))])
def test_invalid_action_rejected(bad: int) -> None:
    with pytest.raises(ValueError):
        step(at(1000, 2000), (bad, A.IDLE))


def test_fighter_move_fields_must_agree() -> None:
    with pytest.raises(ValueError):
        Fighter(0, 100, 100, move=0, move_frame=0)
    with pytest.raises(ValueError):
        Fighter(0, 100, 100, move=None, move_frame=3)


def test_per_player_movesets() -> None:
    solo = (JAB,)
    cfg = Config(movesets=(solo, DEFAULT_MOVESET))
    with pytest.raises(ValueError):
        step(at(1000, 2000), (do_move(1), A.IDLE), cfg)
    s, _ = step(at(1000, 2000), (do_move(0), do_move(1)), cfg)
    assert (s.fighters[0].move, s.fighters[1].move) == (0, 1)


def test_random_play_keeps_move_fields_consistent() -> None:
    for s, _ in random_play(7, 3000):
        for f, moveset in zip(s.fighters, CFG.movesets):
            spec = current_spec(f, moveset)
            if spec is not None:
                assert 1 <= f.move_frame <= spec.total