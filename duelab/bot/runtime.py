"""Bot runtime: turns a BotSpec's policy into one action per frame.

Pure and deterministic like the core: no hidden state, the caller keeps a
`BotMemory` and passes it back. Randomness comes from the match's own RNG in
`State.rng`: the bot returns the advanced RNG, and the caller must put it
into the state (`with_rng`) before stepping, so a whole match replays from
one seed.

Reaction delay: the bot sees its opponent as it was `react_delay` frames
ago. It knows its own fighter exactly (its move, stamina) — the lag is in
reading the opponent, as with a human. The same perception (`first_sight`,
`remember`, `delayed_view`) serves the RL agent in duelab.envs, so bots and
agent perceive the game alike.
"""

from collections.abc import Callable
from dataclasses import dataclass, replace

from duelab.bot.spec import BotSpec
from duelab.core import pcg
from duelab.core.state import Config, Fighter, State
from duelab.core.step import MOVE_BASE


@dataclass(frozen=True, slots=True)
class BotMemory:
    # The opponent as seen on the last react_delay + 1 frames, oldest first.
    opponent_seen: tuple[Fighter, ...]
    # The situation the bot last decided on (a key that stays the same while
    # the situation lasts) and what it decided; see policy.py.
    decision_key: tuple[int, int] | None = None
    decision: int = 0
    feint_planned: bool = False  # feint the attack being played
    # The wake-up guard decision has its own slot: it is about the bot's own
    # stun, and must not overwrite a decision about an opponent situation
    # that outlasts the stun (that would re-roll it and inflate its chance).
    wakeup_end: int | None = None  # frame the stun decided on ends
    wakeup_guard: bool = False


# (spec, player, view, rng, memory, cfg) -> (action, rng, memory). `view` is the
# delayed view of the match; `cfg` gives the rules and the opponent's moveset.
Policy = Callable[[BotSpec, int, State, pcg.Rng, BotMemory, Config], tuple[int, pcg.Rng, BotMemory]]


# --- perception, shared by bots and the agent ---------------------------------


def first_sight(opponent: Fighter, react_delay: int) -> tuple[Fighter, ...]:
    """The opponent as remembered at the start of a round: it has always
    looked like it does now (nothing older to remember yet). Oldest first,
    react_delay + 1 entries."""
    return (opponent,) * (react_delay + 1)


def remember(seen: tuple[Fighter, ...], opponent: Fighter) -> tuple[Fighter, ...]:
    """Add this frame's opponent and forget the oldest one."""
    return seen[1:] + (opponent,)


def delayed_view(player: int, state: State, seen_opponent: Fighter) -> State:
    """The match as perceived: own fighter now, the opponent as it was seen
    (`seen[0]` = react_delay frames ago)."""
    fighters = (state.fighters[0], seen_opponent) if player == 0 else (seen_opponent, state.fighters[1])
    return replace(state, fighters=fighters)


# --- the bot ---------------------------------------------------------------------


def bot_start(spec: BotSpec, player: int, state: State) -> BotMemory:
    """Memory at the start of a round."""
    return BotMemory(first_sight(state.fighters[1 - player], spec.policy.react_delay))


def bot_act(
    spec: BotSpec, player: int, state: State, memory: BotMemory, policy: Policy, cfg: Config
) -> tuple[int, pcg.Rng, BotMemory]:
    """One decision: the action for this frame, the advanced RNG and the
    memory for the next frame. Call once per frame, before `step`."""
    if cfg.movesets[player] != spec.moveset:
        raise ValueError(f"{spec.name}: the match config gives player {player} another moveset")
    memory = replace(memory, opponent_seen=remember(memory.opponent_seen, state.fighters[1 - player]))
    view = delayed_view(player, state, memory.opponent_seen[0])
    action, rng, memory = policy(spec, player, view, state.rng, memory, cfg)
    if not 0 <= action < MOVE_BASE + len(spec.moveset):
        raise ValueError(f"{spec.name}: policy returned invalid action {action}")
    return action, rng, memory


def with_rng(state: State, rng: pcg.Rng) -> State:
    """The state with the RNG a bot advanced; step from this one."""
    return replace(state, rng=rng)
