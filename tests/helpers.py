"""Shared test helpers: building states, mirroring, random play."""

from collections.abc import Iterator
from dataclasses import replace

from duelab.core import pcg
from duelab.core.events import Event
from duelab.core.state import DEFAULT_CONFIG, Config, Fighter, Outcome, State, initial_state
from duelab.core.step import MOVE_BASE, Action, step


def at(x0: int, x1: int, hp: int = DEFAULT_CONFIG.max_hp, stamina: int = DEFAULT_CONFIG.max_stamina) -> State:
    return State(frame=0, fighters=(Fighter(x0, hp, stamina), Fighter(x1, hp, stamina)), rng=pcg.seed(0))


def xs(state: State) -> tuple[int, int]:
    return state.fighters[0].x, state.fighters[1].x


def mirror(state: State, cfg: Config = DEFAULT_CONFIG) -> State:
    """Swap players and reflect the arena: the game must look identical.

    Only meaningful when both players share the same moveset.
    """
    f0, f1 = state.fighters
    return State(
        state.frame,
        (reflected(f1, cfg), reflected(f0, cfg)),
        state.rng,
        _MIRRORED_OUTCOME[state.outcome],
    )


def reflected(fighter: Fighter, cfg: Config = DEFAULT_CONFIG) -> Fighter:
    """The fighter in the reflected arena: position and on-screen roll direction flip."""
    return replace(fighter, x=cfg.arena_width - fighter.x, roll_dir=-fighter.roll_dir)


_MIRRORED_OUTCOME = {
    None: None,
    Outcome.P0_WINS: Outcome.P1_WINS,
    Outcome.P1_WINS: Outcome.P0_WINS,
    Outcome.DRAW: Outcome.DRAW,
}


def canonical(events: tuple[Event, ...]) -> list[Event]:
    """Events in an order-independent form: step() emits feints before hits,
    so a mirrored run may list the same events in a different order."""
    return sorted(events, key=lambda e: (e.attacker, type(e).__name__))


def mirror_events(events: tuple[Event, ...]) -> list[Event]:
    return canonical(tuple(replace(e, attacker=1 - e.attacker) for e in events))


FORWARD_BIAS = 2


def random_play(
    seed: int, frames: int, cfg: Config = DEFAULT_CONFIG
) -> Iterator[tuple[State, tuple[int, int]]]:
    """Drive both fighters with a separate PCG stream; yields (state, actions).

    Each fighter holds a random action for 1..8 frames, so held actions like
    BLOCK and walking actually matter (per-frame noise rarely blocks a hit).
    When a round ends, a new one starts (the terminal state is not yielded).
    FORWARD gets FORWARD_BIAS extra draws: after knockback, unbiased walkers
    rarely meet again, and blocks would almost never be exercised.
    """
    s = initial_state(seed, cfg)
    picker = pcg.seed(seed, 999)
    actions = [0, 0]
    hold = [0, 0]
    for _ in range(frames):
        for i in range(2):
            if hold[i] == 0:
                choices = MOVE_BASE + len(cfg.movesets[i])
                actions[i], picker = pcg.below(picker, choices + FORWARD_BIAS)
                if actions[i] >= choices:
                    actions[i] = Action.FORWARD
                hold[i], picker = pcg.below(picker, 8)
            else:
                hold[i] -= 1
        pair = (actions[0], actions[1])
        yield s, pair
        s, _ = step(s, pair, cfg)
        if s.outcome is not None:
            s = initial_state(seed, cfg)