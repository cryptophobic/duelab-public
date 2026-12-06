"""Which sprite frame to show for a fighter. Pure logic, no pygame.

Moves are split into startup / active / recovery segments of animation
frames, and each segment is stretched over the core frames of that phase, so
the strike frame of the art lines up with the core's active frames.

Stretch rule (`pick`): one core frame shows the segment's last frame; two
show the first and the last; more are spread evenly, first and last included.
"""

from dataclasses import dataclass

from duelab.core.events import Absorbed, Blocked, Event, Hit, Parried
from duelab.core.moves import AttackSpec, Phase
from duelab.core.state import Config, State, toward
from duelab.core.step import current_spec

# Frame count of every sheet used; checked against the files on load.
SHEET_FRAMES = {
    "Fighting_Stance": 6,
    "Walk": 12,
    "Defense": 1,
    "Blow_to_shield": 4,
    "Hurt": 4,
    "Stunned": 8,
    "Dead": 5,
    "Attack_2": 3,
    "Power_punch_2": 4,
    "Parry": 4,
    "Riposte": 5,
    "Shield_Strike": 4,
    "Rolling": 8,
    "Falling": 11,  # another character of the same artist's pack: only for knockback
}


@dataclass(frozen=True, slots=True)
class MoveAnim:
    sheet: str
    startup: tuple[int, ...]
    active: tuple[int, ...]
    recovery: tuple[int, ...]

    def segment(self, phase: Phase) -> tuple[int, ...]:
        return (self.startup, self.active, self.recovery)[phase]


# Keyed by MoveSpec.name; moves without an entry are drawn as rectangles.
MOVE_ANIMS = {
    "jab": MoveAnim("Attack_2", startup=(0,), active=(1,), recovery=(2,)),
    "heavy": MoveAnim("Power_punch_2", startup=(0, 1), active=(2,), recovery=(3,)),
    "parry": MoveAnim("Parry", startup=(0, 1), active=(2,), recovery=(3,)),
    "riposte": MoveAnim("Riposte", startup=(0, 1, 2), active=(3,), recovery=(4,)),
    "shield_strike": MoveAnim("Shield_Strike", startup=(0, 1), active=(2,), recovery=(3,)),
    "roll_forward": MoveAnim("Rolling", startup=(0, 1, 2, 3), active=(4, 5), recovery=(6, 7)),
    "roll_back": MoveAnim("Rolling", startup=(7, 6, 5, 4), active=(3, 2), recovery=(1, 0)),  # played backward
}

STUN_SHEETS = {"hit": "Hurt", "block": "Blow_to_shield", "parry": "Stunned", "knock": "Falling"}
# A hit that knocks back (heavy, shield strike) staggers: the first frames of
# the fall and back to the feet. A knockout by one plays the whole fall.
STAGGER = (1, 2, 3, 3, 2, 1)
STANCE_HOLD = 6  # core frames per stance frame (looping)
WALK_HOLD = 3  # core frames per walk frame (looping)
DEAD_HOLD = 4  # core frames per death frame (played once)
FALL_HOLD = 2  # core frames per frame of a knockout fall (played once)

Pose = tuple[str, int]  # (sheet name, frame index)


def pick(n_anim: int, n_core: int, k: int) -> int:
    """Animation frame for core frame k (0-based) of n_core, out of n_anim."""
    if not (n_anim >= 1 and n_core >= 1 and 0 <= k < n_core):
        raise ValueError(f"bad pick({n_anim}, {n_core}, {k})")
    if n_core == 1:
        return n_anim - 1
    return (2 * k * (n_anim - 1) + (n_core - 1)) // (2 * (n_core - 1))


@dataclass(slots=True)
class _Stun:
    kind: str  # key of STUN_SHEETS
    onset: int  # state.frame on which it started
    length: int  # frames it is shown: the onset frame plus the stun count


class Animator:
    """Tracks what the core state alone doesn't keep: when a stun started and
    how long it is, whether a fighter walked, how long ago the round ended."""

    def __init__(self, cfg: Config, state: State) -> None:
        self.cfg = cfg
        self._prev = state
        self._stuns: list[_Stun | None] = [None, None]
        self._walk = [0, 0]  # +1 forward, -1 back, 0 standing (last frame)
        self._after_end = 0
        self._knocked = [False, False]  # the last hit taken knocked back: a knockout falls

    def observe(self, state: State, events: tuple[Event, ...]) -> None:
        """Call after every core step with its result."""
        for e in events:
            match e:
                case Hit():
                    knock = not e.armored and self._knockback(e) > 0
                    self._knocked[1 - e.attacker] = knock
                    self._start(1 - e.attacker, "knock" if knock else "hit", state)
                case Blocked():
                    self._start(1 - e.attacker, "block", state)
                case Parried():
                    self._start(e.attacker, "parry", state)
                case Absorbed():  # the attacker bounces off the shield
                    self._start(e.attacker, "hit", state)
        for i in range(2):
            dx = state.fighters[i].x - self._prev.fighters[i].x
            self._walk[i] = (dx > 0) - (dx < 0)
            self._walk[i] *= toward(state.fighters[i], state.fighters[1 - i])
        self._prev = state

    def tick_after_end(self) -> None:
        """Call once per displayed frame after the round is over."""
        self._after_end += 1

    def _knockback(self, e: Hit) -> int:
        spec = self.cfg.movesets[e.attacker][e.move]
        if e.riposte and isinstance(spec, AttackSpec) and spec.riposte is not None:
            spec = spec.riposte
        return getattr(spec, "knockback", 0)

    def _start(self, i: int, kind: str, state: State) -> None:
        self._stuns[i] = _Stun(kind, state.frame, state.fighters[i].stun + 1)

    def pose(self, state: State, i: int) -> Pose | None:
        """Sprite frame for fighter i, or None if there is no art for it."""
        f = state.fighters[i]
        if state.outcome is not None and f.hp == 0:
            if self._knocked[i]:
                return "Falling", min(self._after_end // FALL_HOLD, SHEET_FRAMES["Falling"] - 1)
            return "Dead", min(self._after_end // DEAD_HOLD, SHEET_FRAMES["Dead"] - 1)
        stun = self._stuns[i]
        if stun is not None and state.frame - stun.onset < stun.length:
            sheet = STUN_SHEETS[stun.kind]
            k = state.frame - stun.onset
            if stun.kind == "knock":
                return sheet, STAGGER[pick(len(STAGGER), stun.length, k)]
            return sheet, pick(SHEET_FRAMES[sheet], stun.length, k)
        spec = current_spec(f, self.cfg.movesets[i])
        if spec is not None:
            anim = MOVE_ANIMS.get(spec.name)
            if anim is None:
                return None
            phase = spec.phase(f.move_frame)
            starts = (0, spec.startup, spec.startup + spec.active)
            lengths = (spec.startup, spec.active, spec.recovery)
            seg = anim.segment(phase)
            k = f.move_frame - 1 - starts[phase]
            return anim.sheet, seg[pick(len(seg), lengths[phase], k)]
        if f.blocking:
            return "Defense", 0
        if self._walk[i] != 0:
            n = SHEET_FRAMES["Walk"]
            k = (state.frame // WALK_HOLD) % n
            return "Walk", k if self._walk[i] > 0 else n - 1 - k
        return "Fighting_Stance", (state.frame // STANCE_HOLD) % SHEET_FRAMES["Fighting_Stance"]
