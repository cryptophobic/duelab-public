"""The single transition function: step(state, actions) -> (state, events).

An action is an int: one of `Action` (movement, block) or `do_move(k)` to
start move k of the fighter's moveset. While a move plays out or the fighter
is stunned, actions are ignored and the fighter does not walk, except FEINT,
which cancels an attack within its feint window (the fighter is free from the
next frame). Outside the window, or with nothing to cancel, FEINT acts as
IDLE. BLOCK is held: it guards from the frame it is chosen, and the fighter
does not walk.

Order within a frame:
  1. each fighter advances: stun countdown, ongoing move, new move or walk;
  2. walls and min_gap are resolved; a roll that runs into the
     opponent passes it if the rest of the roll lands it min_gap behind
     (RollSpec); a fighter that was crossed while in a move or stunned is
     turned (back to the opponent) until it is free, the roller is not;
  3. hits of both fighters are checked on the resulting positions and
     applied together, so simultaneous hits trade. A hit landing on a roll's
     invulnerable frames passes through (Dodged) and the attack goes on. A hit landing on a
     parry window is parried (attacker interrupted and parry-stunned, the
     parrier is free next frame), unless it is a shield strike; on the
     shield of a shield strike it is absorbed (no HP lost, the striker pays
     stamina as its shield blocks, the attacker is stunned for guard_stun);
     on a blocking fighter it is blocked (blockstun; with a light shield the
     attack's chip and guard_damage, with a heavy one no chip and absorb% of
     the damage in stamina; a blocked shield strike costs its guard_damage;
     what the stamina can't cover becomes debt: a block never breaks);
     otherwise it hits (damage and hitstun).
     A hit on a parry-stunned, exhausted or turned fighter is a crit
     (crit_damage); an attack started in debt adds its desperation bonus;
     a hit pushes the target back by the attack's knockback. A hit on a
     move with armor (in its startup or active frames) by an attack
     without armor only deals its damage: the move goes on (a shield
     strike still shoves it away: it pushes everyone who doesn't block).
     A turned attacker strikes away from the opponent: it never connects.
     A hit in the back of a turned fighter is a backstab: a crit that no
     shield, parry, block or armor stops; any hit turns its target to face
     the attacker, so only the first hit of a series is in the back;
  4. the round ends on a KO or at the time limit (see Outcome).

Stamina: a move can be started only with stamina > 0; its cost is paid at
the start (floored at 0); otherwise the action acts as IDLE. Whatever the
stamina can't cover (a move's cost, a blocked hit's guard_damage) is debt.
Debt is always paid with exhaustion: the next time the fighter would act
again (its move ends or is feinted, its stun runs out) it is exhausted for
debt * exhaustion_per_debt frames, a stun without regen. So a move started
in debt and then hit or parried is still paid for after that stun. A hit on
an exhausted fighter is a crit, and its hitstun replaces the rest of the
exhaustion.

Desperation: an attack started in debt hits harder (`desperation_bonus`):
the deeper the debt and the lower the attacker's HP, the bigger the bonus.

Riposte (hybrid): an attack chosen while the opponent is parry-stunned or
has its back turned (as seen at the start of the frame) is played as its
riposte variant. Whether it crits is decided only when it lands, so a late
riposte is a normal hit.
"""

from dataclasses import replace
from enum import IntEnum

from duelab.core.events import Absorbed, Blocked, Dodged, Event, Feinted, Hit, Parried
from duelab.core.intmath import clamp, div
from duelab.core.moves import AttackSpec, Move, Moveset, ParrySpec, Phase, RollSpec, ShieldSpec, ShieldStrikeSpec
from duelab.core.state import DEFAULT_CONFIG, Config, Fighter, Outcome, State, toward


class Action(IntEnum):
    IDLE = 0
    FORWARD = 1
    BACK = 2
    BLOCK = 3
    FEINT = 4


MOVE_BASE = 5


def do_move(k: int) -> int:
    return MOVE_BASE + k


def current_spec(fighter: Fighter, moveset: Moveset) -> Move | None:
    """The move being played, taking the riposte variant into account."""
    if fighter.move is None:
        return None
    move_spec = moveset[fighter.move]
    if fighter.riposte:
        assert isinstance(move_spec, AttackSpec) and move_spec.riposte is not None
        return move_spec.riposte
    return move_spec


def desperation_bonus(fighter: Fighter, attack: AttackSpec, damage: int, cfg: Config) -> int:
    """Extra damage of `fighter`'s attack (`damage` before the bonus): its
    desperation percentage, times the share of the cost in debt, times the
    share of HP already lost. 0 for a paid attack or at full HP."""
    if fighter.stake == 0:  # only debt staked on the move counts, not debt from absorbing hits
        return 0
    lost = cfg.max_hp - fighter.hp
    return div(damage * cfg.desperation * fighter.stake * lost, 100 * attack.stamina_cost * cfg.max_hp)


def is_busy(fighter: Fighter, moveset: Moveset) -> bool:
    """True while the fighter's current move still has frames to play."""
    move_spec = current_spec(fighter, moveset)
    return move_spec is not None and fighter.move_frame < move_spec.total


# --- what a fighter is doing --------------------------------------------------
#
# Fighter fields are of two kinds: the body (x, hp, stamina, debt), which
# lives on across activities (debt until it is paid with exhaustion), and the
# activity below, which says what the fighter is doing right now. Every
# change of activity goes through _with_activity: it copies the fighter,
# resets the whole activity and sets only what is given. So a new body field
# carries over by itself, and a new activity field is added here.

_NO_ACTIVITY: dict[str, object] = {
    "move": None,
    "move_frame": 0,
    "riposte": False,
    "move_hit": False,
    "stun": 0,
    "blocking": False,
    "parry_stunned": False,
    "exhausted": False,
    "stake": 0,
    "roll_dir": 0,
}


def _with_activity(fighter: Fighter, **activity: object) -> Fighter:
    return replace(fighter, **(_NO_ACTIVITY | activity))  # type: ignore[arg-type]


def _free(fighter: Fighter) -> Fighter:
    """Doing nothing: ready to act on the next frame."""
    return _with_activity(fighter)


def _starting_move(fighter: Fighter, move_index: int, *, riposte: bool, debt: int, roll_dir: int) -> Fighter:
    """On the first frame of a move."""
    return _with_activity(fighter, move=move_index, move_frame=1, riposte=riposte,
                          debt=fighter.debt + debt, stake=debt, roll_dir=roll_dir)


def _guarding(fighter: Fighter) -> Fighter:
    """Holding BLOCK, not stunned."""
    return _with_activity(fighter, blocking=True)


def _stunned(
    fighter: Fighter, frames: int, *, blocking: bool = False, parried: bool = False, exhausted: bool = False
) -> Fighter:
    """Can't act for `frames` more frames: hitstun, blockstun (`blocking`),
    parry-stun (`parried`) or exhaustion (`exhausted`)."""
    return _with_activity(fighter, stun=frames, blocking=blocking, parry_stunned=parried, exhausted=exhausted)


def _exhausted(fighter: Fighter, frames: int) -> Fighter:
    """Paying the debt: exhausted for `frames` more frames."""
    return _stunned(replace(fighter, debt=0, stake=0), frames, exhausted=True)


def _regenerated(fighter: Fighter, cfg: Config) -> Fighter:
    return replace(fighter, stamina=min(cfg.max_stamina, fighter.stamina + cfg.regen))


# --- step 1: each fighter on its own -------------------------------------------


def _walk_dx(direction: int, action: int, cfg: Config) -> int:
    """`direction`: toward the opponent, +1 or -1."""
    if action == Action.FORWARD:
        return direction * cfg.walk_forward
    if action == Action.BACK:
        return -direction * cfg.walk_back
    return 0


def _roll_dx(fighter: Fighter, moveset: Moveset) -> int:
    """How far a roll still travelling moves on this frame (move_frame)."""
    move_spec = current_spec(fighter, moveset)
    if not isinstance(move_spec, RollSpec) or fighter.roll_dir == 0:
        return 0
    return fighter.roll_dir * (move_spec.travelled(fighter.move_frame) - move_spec.travelled(fighter.move_frame - 1))


def _rolling(fighter: Fighter, moveset: Moveset) -> bool:
    return isinstance(current_spec(fighter, moveset), RollSpec)


def _invulnerable(fighter: Fighter, moveset: Moveset) -> bool:
    """In the invulnerable (STARTUP) frames of a roll."""
    move_spec = current_spec(fighter, moveset)
    return isinstance(move_spec, RollSpec) and move_spec.phase(fighter.move_frame) == Phase.STARTUP


def _pass_through(
    player: int, before: State, advanced: list[Fighter], positions: list[int], cfg: Config
) -> int | None:
    """Where `player`'s roll lands if it passes the opponent on this
    frame: it runs into it (closer than min_gap) and the rest of the roll,
    from where it was, ends min_gap or more behind the opponent, in the arena."""
    roller, opponent = advanced[player], 1 - player
    move_spec = current_spec(roller, cfg.movesets[player])
    if not isinstance(move_spec, RollSpec) or roller.roll_dir == 0:
        return None
    start = before.fighters[player].x
    if roller.roll_dir != toward(before.fighters[player], before.fighters[opponent]):
        return None  # rolling away
    if abs(positions[opponent] - positions[player]) >= cfg.min_gap and \
            (positions[opponent] - positions[player]) * roller.roll_dir > 0:
        return None  # not there yet
    rest = move_spec.distance - move_spec.travelled(roller.move_frame - 1)
    landing = clamp(start + roller.roll_dir * rest, 0, cfg.arena_width)
    if (landing - positions[opponent]) * roller.roll_dir < cfg.min_gap:
        return None  # it would land inside the opponent or against the wall: stops in front
    return landing


def _can_feint(fighter: Fighter, moveset: Moveset) -> bool:
    move_spec = current_spec(fighter, moveset)
    return isinstance(move_spec, AttackSpec) and fighter.move_frame <= move_spec.feint_until


def _advance(
    player: int, fighter: Fighter, opponent: Fighter, action: int, cfg: Config
) -> tuple[Fighter, int, Event | None]:
    """Step 1 for one fighter: the updated fighter, how far it wants to walk
    (`walk_dx`; positions are settled by step) and an optional Feinted event.

    `opponent` is the opponent at the start of the frame (not yet advanced),
    so neither player sees what the other does on the same frame. Branches go
    by who controls the fighter: the stun, then the ongoing move, then the
    player's choice. Stamina regenerates only when the fighter ends up free.
    """
    moveset = cfg.movesets[player]
    if not 0 <= action < MOVE_BASE + len(moveset):
        raise ValueError(f"player {player}: invalid action {action}")

    if fighter.stun > 0:  # the kind of stun (block / parry / exhaustion) lasts with it
        return _stunned(
            fighter, fighter.stun - 1, blocking=fighter.blocking, parried=fighter.parry_stunned,
            exhausted=fighter.exhausted,
        ), 0, None

    exhaustion = fighter.debt * cfg.exhaustion_per_debt
    if is_busy(fighter, moveset):
        if action == Action.FEINT and _can_feint(fighter, moveset):
            assert fighter.move is not None
            feint = Feinted(attacker=player, move=fighter.move, riposte=fighter.riposte)
            if exhaustion > 0:  # exhausted from the next frame on
                return _exhausted(fighter, exhaustion), 0, feint
            return _free(_regenerated(replace(fighter, debt=0, stake=0), cfg)), 0, feint
        rolled = replace(fighter, move_frame=fighter.move_frame + 1)
        return rolled, _roll_dx(rolled, moveset), None

    # The fighter is back in control (a move or a stun just ended): debt first.
    if exhaustion > 0:  # this frame is the first exhausted one
        return _exhausted(fighter, exhaustion - 1), 0, None
    # exhaustion_per_debt == 0: debt is forgiven. A turned fighter turns back now.
    fighter = replace(fighter, debt=0, stake=0, turned=False)

    if action >= MOVE_BASE and fighter.stamina > 0:
        move_index = action - MOVE_BASE
        move_spec = moveset[move_index]
        riposte = (  # against a parried opponent, or one with its back turned
            isinstance(move_spec, AttackSpec) and move_spec.riposte is not None
            and (opponent.parry_stunned or opponent.turned)
        )
        played = move_spec.riposte if riposte and isinstance(move_spec, AttackSpec) else move_spec
        assert played is not None
        paid = replace(fighter, stamina=max(0, fighter.stamina - played.stamina_cost))
        debt = max(0, played.stamina_cost - fighter.stamina)
        roll_dir = played.direction * toward(fighter, opponent) if isinstance(played, RollSpec) else 0
        started = _starting_move(paid, move_index, riposte=riposte, debt=debt, roll_dir=roll_dir)
        return started, _roll_dx(started, moveset), None

    if action == Action.BLOCK:
        return _guarding(fighter), 0, None

    # IDLE, walking, FEINT with nothing to cancel, or a move without stamina
    return _free(_regenerated(fighter, cfg)), _walk_dx(toward(fighter, opponent), action, cfg), None


# --- step 2: walls and min_gap ----------------------------------------------------


def _split_overlap(overlap: int, forward0: int, forward1: int) -> tuple[int, int]:
    """How far each fighter's forward walk is pushed back to restore min_gap.

    Only forward walking is pushed back. Shared equally (rounded up, so the
    gap may end one unit above min_gap); a fighter that walked less than its
    half passes the rest to the other. Symmetric under swapping players.
    """
    half = div(overlap + 1, 2)
    pushback0 = min(forward0, half)
    pushback1 = min(forward1, half)
    rest = overlap - pushback0 - pushback1
    if rest > 0:
        extra0 = min(forward0 - pushback0, rest)
        pushback0 += extra0
        pushback1 += rest - extra0
    assert pushback0 <= forward0 and pushback1 <= forward1
    return pushback0, pushback1


# --- step 3: hits ------------------------------------------------------------------


def _connects(fighter: Fighter, moveset: Moveset, gap: int) -> bool:
    """The fighter's attack reaches the opponent on this frame."""
    move_spec = current_spec(fighter, moveset)
    if not isinstance(move_spec, AttackSpec) or fighter.move_hit or fighter.turned:
        return False
    return move_spec.phase(fighter.move_frame) == Phase.ACTIVE and gap <= move_spec.range


def _armored(fighter: Fighter, moveset: Moveset) -> bool:
    """In the startup or active frames of an attack with armor."""
    move_spec = current_spec(fighter, moveset)
    return (isinstance(move_spec, AttackSpec) and move_spec.armor
            and move_spec.phase(fighter.move_frame) != Phase.RECOVERY)


def _shielding(fighter: Fighter, moveset: Moveset) -> bool:
    """In the startup or active frames of a shield strike: the shield takes every hit."""
    move_spec = current_spec(fighter, moveset)
    return isinstance(move_spec, ShieldStrikeSpec) and move_spec.phase(fighter.move_frame) != Phase.RECOVERY


def _shield_stun(fighter: Fighter, moveset: Moveset) -> int:
    move_spec = current_spec(fighter, moveset)
    assert isinstance(move_spec, ShieldStrikeSpec)
    return move_spec.guard_stun


def _block_cost(attack: AttackSpec, damage: int, shield: ShieldSpec) -> tuple[int, int]:
    """(chip, stamina) a blocked hit costs the blocker."""
    if isinstance(attack, ShieldStrikeSpec):
        return attack.chip, attack.guard_damage
    if shield.absorb > 0:
        return 0, div(damage * shield.absorb, 100)
    return attack.chip, attack.guard_damage


def _paying(fighter: Fighter, cost: int) -> Fighter:
    """`cost` off the stamina; what it can't cover is debt."""
    short = max(0, cost - fighter.stamina)
    return replace(fighter, stamina=max(0, fighter.stamina - cost), debt=fighter.debt + short)


def _away(positions: list[int], attacker: int) -> int:
    """The direction pushing the attacker's target away from it, +1 or -1."""
    return 1 if positions[1 - attacker] > positions[attacker] else -1


def _parrying(fighter: Fighter, moveset: Moveset) -> bool:
    move_spec = current_spec(fighter, moveset)
    return isinstance(move_spec, ParrySpec) and move_spec.phase(fighter.move_frame) == Phase.ACTIVE


def step(
    state: State, actions: tuple[int, int], cfg: Config = DEFAULT_CONFIG
) -> tuple[State, tuple[Event, ...]]:
    if state.outcome is not None:
        raise ValueError("the round is over")

    # 1. advance each fighter; positions are only wished for here
    advanced: list[Fighter] = []
    positions = [0, 0]
    walked_forward = [0, 0]  # how far each walked toward the opponent, >= 0
    events: list[Event] = []
    for player in range(2):
        before, opponent = state.fighters[player], state.fighters[1 - player]
        fighter, walk_dx, feint = _advance(player, before, opponent, actions[player], cfg)
        if feint is not None:
            events.append(feint)
        advanced.append(fighter)
        positions[player] = clamp(before.x + walk_dx, 0, cfg.arena_width)
        walked_forward[player] = max(0, (positions[player] - before.x) * toward(before, opponent))

    # 2. a forward roll passing the opponent (not when both roll into each
    # other); then walls and min_gap, by who stood on the left at the start
    # of the frame
    landings = [_pass_through(player, state, advanced, positions, cfg) for player in range(2)]
    passed = (landings[0] is None) != (landings[1] is None)
    if passed:
        roller = 0 if landings[0] is not None else 1
        landing = landings[roller]
        assert landing is not None
        positions[roller] = landing
        advanced[roller] = replace(advanced[roller], roll_dir=0)  # passed: the roll stops travelling
    left = 0 if state.fighters[0].x < state.fighters[1].x else 1
    right = 1 - left
    overlap = cfg.min_gap - (positions[right] - positions[left])
    if overlap > 0 and not passed:  # a pass lands min_gap or more from the opponent
        pushback = _split_overlap(overlap, walked_forward[left], walked_forward[right])
        positions[left] -= pushback[0]
        positions[right] += pushback[1]
    if (positions[0] < positions[1]) != (left == 0):  # crossed: who can't turn now has its back to it
        advanced = [
            replace(f, turned=not f.turned)
            if (f.stun > 0 or f.move is not None) and not _rolling(f, cfg.movesets[player]) else f
            for player, f in enumerate(advanced)
        ]
    gap = abs(positions[1] - positions[0])

    # 3. hits, checked on the same snapshot and applied together. Both
    # fighters connecting means both are in attacks: neither blocks nor parries.
    connects = [_connects(advanced[player], cfg.movesets[player], gap) for player in range(2)]
    for player in range(2):  # through a roll's invulnerable frames: the attack is still live
        if connects[player] and _invulnerable(advanced[1 - player], cfg.movesets[1 - player]):
            connects[player] = False
            attacker = advanced[player]
            assert attacker.move is not None
            events.append(Dodged(attacker=player, move=attacker.move, riposte=attacker.riposte))
    result = list(advanced)
    for player in range(2):
        if not connects[player]:
            continue
        target = 1 - player
        attacker, defender = advanced[player], advanced[target]
        move = attacker.move
        assert move is not None
        move_spec = current_spec(attacker, cfg.movesets[player])
        assert isinstance(move_spec, AttackSpec)

        damage = move_spec.damage + desperation_bonus(attacker, move_spec, move_spec.damage, cfg)
        guarded = not defender.turned  # a backstab gets past every guard
        if guarded and _shielding(defender, cfg.movesets[target]):  # absorbed: no HP lost, the strike goes on
            _, cost = _block_cost(move_spec, damage, cfg.shields[target])
            before = result[target]
            result[target] = _paying(before, cost)
            # A fighter behind its own shield isn't stunned; one already hit keeps the hit.
            if result[player] is advanced[player] and not _shielding(attacker, cfg.movesets[player]):
                result[player] = _stunned(attacker, _shield_stun(defender, cfg.movesets[target]))
            events.append(Absorbed(attacker=player, move=move, debt=result[target].debt - before.debt,
                                   riposte=attacker.riposte))

        elif guarded and _parrying(defender, cfg.movesets[target]) and not isinstance(move_spec, ShieldStrikeSpec):
            parry = current_spec(defender, cfg.movesets[target])
            assert isinstance(parry, ParrySpec)
            result[player] = _stunned(attacker, parry.parry_stun, parried=True)
            result[target] = _free(defender)  # the parrier skips the rest of its parry
            events.append(Parried(attacker=player, move=move, riposte=attacker.riposte))

        elif guarded and defender.blocking:  # never breaks: what the stamina can't cover is debt
            chip, cost = _block_cost(move_spec, damage, cfg.shields[target])
            hurt = _paying(replace(defender, hp=max(0, defender.hp - chip)), cost)
            result[target] = _stunned(hurt, move_spec.blockstun, blocking=True)
            events.append(Blocked(attacker=player, move=move, chip=chip, riposte=attacker.riposte,
                                  debt=hurt.debt - defender.debt))

        elif guarded and _armored(defender, cfg.movesets[target]) and not move_spec.armor:  # damage only
            result[target] = replace(defender, hp=max(0, defender.hp - damage))
            if isinstance(move_spec, ShieldStrikeSpec):  # the armored move goes on, but it is shoved away
                positions[target] = clamp(
                    positions[target] + _away(positions, player) * move_spec.knockback, 0, cfg.arena_width
                )
            events.append(Hit(
                attacker=player, move=move, damage=damage, riposte=attacker.riposte,
                desperate=damage > move_spec.damage, armored=True,
            ))

        else:  # a hit; the defender's move is interrupted (its debt stays to be paid)
            crit = defender.parry_stunned or defender.exhausted or defender.turned
            damage = move_spec.crit_damage if crit else move_spec.damage
            bonus = desperation_bonus(attacker, move_spec, damage, cfg)
            damage += bonus
            # A hit turns the target to face its attacker: one backstab per back, not a loop.
            hurt = replace(defender, hp=max(0, defender.hp - damage), turned=False)
            result[target] = _stunned(hurt, move_spec.hitstun)  # replaces any exhaustion
            # Knockback: away from the attacker; only widens the gap, so min_gap holds.
            positions[target] = clamp(
                positions[target] + _away(positions, player) * move_spec.knockback, 0, cfg.arena_width
            )
            events.append(Hit(
                attacker=player, move=move, damage=damage, crit=crit,
                riposte=attacker.riposte, desperate=bonus > 0, backstab=defender.turned,
            ))

    for player in range(2):
        if connects[player] and result[player].move is not None:  # landed, not interrupted
            result[player] = replace(result[player], move_hit=True)
    result = [replace(fighter, x=positions[player]) for player, fighter in enumerate(result)]

    # 4. round end
    frame = state.frame + 1
    outcome = _outcome(result[0].hp, result[1].hp, frame, cfg)
    return State(frame, (result[0], result[1]), state.rng, outcome), tuple(events)


def _outcome(hp0: int, hp1: int, frame: int, cfg: Config) -> Outcome | None:
    if hp0 == 0 or hp1 == 0 or frame >= cfg.time_limit:
        if hp0 == hp1:  # double KO or equal HP at the time limit
            return Outcome.DRAW
        return Outcome.P0_WINS if hp0 > hp1 else Outcome.P1_WINS
    return None