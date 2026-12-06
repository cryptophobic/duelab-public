from dataclasses import replace

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from helpers import at, mirror, random_play

from duelab.core import pcg
from duelab.core.activity import Activity, activity_of, frames_left
from duelab.core.moves import DEFAULT_MOVESET, HEAVY, JAB, PARRY
from duelab.core.state import Config, Fighter, State
from duelab.core.step import Action, do_move, step
from duelab.envs.observation import FEATURE_NAMES, ObservationEncoder, Visibility
from duelab.envs.vs_bot import VsBotEnv

A = Action
CFG = Config()
ENC = ObservationEncoder()
JAB_I = DEFAULT_MOVESET.index(JAB)
HP, ST = CFG.max_hp, CFG.max_stamina


def features(state: State, agent: int = 0, encoder: ObservationEncoder = ENC, cfg: Config = CFG) -> dict[str, float]:
    return encoder.describe(encoder.encode(state, agent, cfg))


# --- activity -------------------------------------------------------------------


@pytest.mark.parametrize(
    "fighter, activity",
    [
        (Fighter(0, HP, ST), Activity.FREE),
        (Fighter(0, HP, ST, move=JAB_I, move_frame=1), Activity.STARTUP),
        (Fighter(0, HP, ST, move=JAB_I, move_frame=JAB.startup + 1), Activity.ACTIVE),
        (Fighter(0, HP, ST, move=JAB_I, move_frame=JAB.total), Activity.RECOVERY),
        (Fighter(0, HP, ST, blocking=True), Activity.GUARD),
        (Fighter(0, HP, ST, blocking=True, stun=2), Activity.BLOCKSTUN),
        (Fighter(0, HP, ST, stun=4), Activity.HITSTUN),
        (Fighter(0, HP, ST, stun=4, parry_stunned=True), Activity.PARRY_STUN),
        # the last locked frame: stun is 0, the flag still says what it is
        (Fighter(0, HP, ST, stun=0, parry_stunned=True), Activity.PARRY_STUN),
    ],
)
def test_activity_of(fighter: Fighter, activity: Activity) -> None:
    assert activity_of(fighter, DEFAULT_MOVESET) == activity


def test_frames_left() -> None:
    assert frames_left(Fighter(0, HP, ST), DEFAULT_MOVESET) == (0, 0)
    assert frames_left(Fighter(0, HP, ST, move=JAB_I, move_frame=1), DEFAULT_MOVESET) == (JAB.startup - 1, JAB.total - 1)
    last_active = Fighter(0, HP, ST, move=JAB_I, move_frame=JAB.startup + JAB.active)
    assert frames_left(last_active, DEFAULT_MOVESET) == (0, JAB.recovery)
    assert frames_left(Fighter(0, HP, ST, stun=5), DEFAULT_MOVESET) == (5, 5)


# --- encoder --------------------------------------------------------------------


def test_names_are_unique_and_match_the_size() -> None:
    assert len(set(FEATURE_NAMES)) == len(FEATURE_NAMES) == ObservationEncoder.size


@pytest.mark.parametrize("seed", range(3))
def test_values_stay_in_unit_range(seed: int) -> None:
    for s, _ in random_play(seed, 2000):
        for agent in (0, 1):
            obs = ENC.encode(s, agent, CFG)
            assert obs.dtype == np.float32 and obs.shape == (ENC.size,)
            assert np.all((obs >= 0.0) & (obs <= 1.0)), ENC.describe(obs)


@pytest.mark.parametrize("seed", range(3))
def test_agent_sees_the_same_from_either_side(seed: int) -> None:
    # Mirroring the arena and swapping players must not change what the
    # agent sees: player 0 in s == player 1 in mirror(s).
    for s, _ in random_play(seed, 1500):
        assert np.array_equal(ENC.encode(s, 0, CFG), ENC.encode(mirror(s), 1, CFG))


def test_start_of_round() -> None:
    from duelab.core.state import initial_state

    f = features(initial_state(0, CFG))
    assert f["me.hp"] == f["opp.hp"] == 1.0
    assert f["me.activity.free"] == f["opp.activity.free"] == 1.0
    assert f["gap"] == pytest.approx(CFG.start_gap / CFG.arena_width)
    assert f["me.room_behind"] == f["opp.room_behind"]
    assert f["time"] == 0.0


def test_opponent_attack_is_described_by_its_properties() -> None:
    s, _ = step(at(1000, 1500), (A.IDLE, do_move(JAB_I)))
    f = features(s)
    assert f["opp.activity.startup"] == 1.0
    assert f["opp.move.is_attack"] == 1.0 and f["opp.move.is_parry"] == 0.0
    assert f["opp.move.reach"] == pytest.approx(JAB.range / 1000)
    assert f["opp.move.damage"] == pytest.approx(JAB.damage / HP)
    assert f["opp.phase_frames_left"] == pytest.approx((JAB.startup - 1) / 60)
    assert f["me.move.is_attack"] == 0.0


def test_a_longer_reaching_opponent_reads_differently() -> None:
    long_jab = replace(JAB, range=400)
    cfg = Config(movesets=(DEFAULT_MOVESET, (long_jab, *DEFAULT_MOVESET[1:])))
    s, _ = step(at(1000, 1500), (A.IDLE, do_move(JAB_I)), cfg)
    f = features(s, cfg=cfg)
    assert f["opp.move.reach"] == pytest.approx(0.4)
    assert f["opp.longest_reach"] == pytest.approx(0.4)
    assert f["me.longest_reach"] == pytest.approx(HEAVY.range / 1000)


def test_stun_kinds_are_visible() -> None:
    parried = State(0, (Fighter(1000, HP, ST), Fighter(1500, HP, ST, stun=PARRY.parry_stun, parry_stunned=True)), pcg.seed(0))
    f = features(parried)
    assert f["opp.activity.parry_stun"] == 1.0
    assert f["opp.busy_frames_left"] == pytest.approx(PARRY.parry_stun / 60)


def test_can_feint_only_inside_the_window() -> None:
    heavy_i = DEFAULT_MOVESET.index(HEAVY)
    inside = State(0, (Fighter(1000, HP, ST, move=heavy_i, move_frame=HEAVY.feint_until), Fighter(1500, HP, ST)), pcg.seed(0))
    after = State(0, (Fighter(1000, HP, ST, move=heavy_i, move_frame=HEAVY.feint_until + 1), Fighter(1500, HP, ST)), pcg.seed(0))
    assert features(inside)["me.can_feint"] == 1.0
    assert features(after)["me.can_feint"] == 0.0


def test_opponent_stamina_can_be_hidden() -> None:
    s = State(0, (Fighter(1000, HP, 40), Fighter(1500, HP, 70)), pcg.seed(0))
    shown = features(s)
    hidden = features(s, encoder=ObservationEncoder(Visibility(opponent_stamina=False)))
    assert shown["opp.stamina"] == pytest.approx(0.7)
    assert hidden["opp.stamina"] == 0.0
    assert hidden["me.stamina"] == shown["me.stamina"] == pytest.approx(0.4)


def test_env_with_the_real_encoder_passes_the_checker() -> None:
    from pathlib import Path

    from duelab.bot.spec import load_botspec

    bots = [load_botspec(p) for p in sorted((Path(__file__).resolve().parent.parent / "bots").glob("*.json"))]
    env = VsBotEnv(bots, ENC)
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)


def test_frame_advantage_after_a_hit() -> None:
    # A jab lands: the attacker is free before the defender (+2 with the
    # placeholder numbers), so it reads above 0.5 for the attacker and
    # below 0.5, by the same amount, for the defender.
    s = at(1000, 1000 + JAB.range)
    s, _ = step(s, (do_move(JAB_I), A.IDLE))
    for _ in range(JAB.startup):
        s, _ = step(s, (A.IDLE, A.IDLE))
    attacker, defender = features(s, 0)["frame_advantage"], features(s, 1)["frame_advantage"]
    me_free = frames_left(s.fighters[0], DEFAULT_MOVESET)[1]
    opp_free = frames_left(s.fighters[1], DEFAULT_MOVESET)[1]
    assert opp_free - me_free == JAB.hitstun - JAB.recovery == 2
    assert attacker == pytest.approx(0.5 + 2 / 120)
    assert attacker - 0.5 == pytest.approx(0.5 - defender, abs=1e-6)  # float32


def test_frame_advantage_is_even_when_both_free() -> None:
    assert features(at(1000, 1500))["frame_advantage"] == 0.5
