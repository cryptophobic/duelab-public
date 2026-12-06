"""The one parametric policy: a bot's behaviour is a handful of numbers.

Each frame the first matching rule decides (the opponent is the delayed one
from the view):

  0. busy (own move or stun): FEINT on the last frame of the feint window if
     a feint was planned when the attack started (p_feint), else nothing.
     While stunned, decide once whether to come out of the stun holding
     block (p_wakeup_guard); if so, hold BLOCK from the first free frame for
     react_delay + 1 frames — until the delayed view has caught up with the
     moment the stun ended, after which rule 3 sees any new attack itself;
  1. opponent parry-stunned: riposte (p_riposte);
  1a. opponent's back turned (it was rolled past while busy): attack with an
     attack that can walk in and land before it is free and turns
     (p_backstab; the core plays it as the riposte; with no such attack the
     situation isn't the rule's);
  1b. opponent exhausted, or owing stamina debt while stunned or recovering
     from a move (it will be exhausted when that ends; a bot that waited to see
     the exhaustion itself would be too late with its react_delay): attack
     with an attack that can walk in and land before the exhaustion ends
     (p_punish_exhausted; with 0 the rule is off and the bot plays on; with
     no such attack the situation isn't the rule's and the bot plays on);
  2. opponent recovering from an attack that missed: punish (p_whiff_punish);
  3. opponent's attack in startup/active and reaching the bot: parry
     (p_parry; with a heavy shield, shield strike instead), else roll
     (p_dodge: forward if the roll can pass the opponent, else back; the
     bot waits so the hit lands on the roll's invulnerable frames, and
     doesn't roll if that is no longer possible), else block (p_block) —
     the block is held while it lasts;
  4. an own attack reaches: attack (p_attack, chosen by attack_weights), if
     stamina >= stamina_reserve;
  5. off preferred_gap: step toward it (p_approach); else IDLE.

Reactive rolls (rules 0-3) are made once per situation and remembered: a
per-frame chance would compound over a situation's frames (p_block = 300
over an 8-frame startup would block 94% of the time) and would depend on the
frame rate. A situation is keyed by something that stays fixed while it
lasts: the frame the opponent's move started, or the frame its stun ends.
Proactive rules 4-5 roll every frame: there `p` is a pace, not an event.

Rules 1, 1a, 1b and 2 own their situation: a "no" there means no attack at all (only
spacing), otherwise rule 4 would riposte or punish anyway. A "no" on a
threat (rule 3) falls through, so an aggressive bot may trade.
"""

from dataclasses import replace

from duelab.bot.runtime import BotMemory
from duelab.bot.spec import PERMILLE, BotSpec
from duelab.core import pcg
from duelab.core.intmath import div
from duelab.core.moves import AttackSpec, Moveset, ParrySpec, Phase, RollSpec, ShieldStrikeSpec
from duelab.core.state import Config, Fighter, State
from duelab.core.activity import frames_left as busy_frames
from duelab.core.step import Action, current_spec, do_move, is_busy

SPACING_SLACK = 50  # units around preferred_gap where the bot stays put

# situation kinds, the first half of a decision key
RIPOSTE, WHIFF, THREAT, EXHAUSTED, BACKSTAB = 1, 2, 3, 4, 5
# answers to a threat: _decide_once numbers the options it was given, 1-based
NO_GUARD, GUARD_PARRY, GUARD_DODGE, GUARD_BLOCK = 0, 1, 2, 3


def _decide_once(
    memory: BotMemory, key: tuple[int, int], rng: pcg.Rng, permilles: tuple[int, ...]
) -> tuple[int, pcg.Rng, BotMemory]:
    """For a new situation, roll the options in order (each with its own
    per-mille chance) and remember the answer: 1-based index of the first
    that came up, 0 if none. The same situation returns the same answer."""
    if memory.decision_key == key:
        return memory.decision, rng, memory
    answer = 0
    for option, permille in enumerate(permilles, start=1):
        hit, rng = pcg.chance(rng, permille, PERMILLE)
        if hit:
            answer = option
            break
    return answer, rng, replace(memory, decision_key=key, decision=answer)


def _is_attack(move: AttackSpec | ParrySpec) -> bool:
    """An attack the bot strikes with; a shield strike is its guard, not an attack."""
    return isinstance(move, AttackSpec) and not isinstance(move, ShieldStrikeSpec)


def _reach(move: AttackSpec, riposte: bool) -> int:
    played = move.riposte if riposte and move.riposte is not None else move
    return played.range


def _pick_attack(
    spec: BotSpec, gap: int, riposte: bool, rng: pcg.Rng, allowed: frozenset[int] | None = None
) -> tuple[int | None, pcg.Rng]:
    """Index of an attack that reaches (and is in `allowed`, if given), chosen
    by attack_weights (all equal if none are given), or None if none does."""
    weights = dict(spec.policy.attack_weights)
    options: list[tuple[int, int]] = []
    for index, move in enumerate(spec.moveset):
        if allowed is not None and index not in allowed:
            continue
        if _is_attack(move) and gap <= _reach(move, riposte):
            weight = weights.get(move.name, 0) if weights else 1
            if weight > 0:
                options.append((index, weight))
    total = sum(weight for _, weight in options)
    if total == 0:
        return None, rng
    roll, rng = pcg.below(rng, total)
    for index, weight in options:
        if roll < weight:
            return index, rng
        roll -= weight
    raise AssertionError("unreachable")


def _start_attack(
    spec: BotSpec, index: int, riposte: bool, rng: pcg.Rng, memory: BotMemory
) -> tuple[int, pcg.Rng, BotMemory]:
    """Start attack `index`; if it can be feinted, decide now whether to."""
    move = spec.moveset[index]
    assert isinstance(move, AttackSpec)
    played = move.riposte if riposte and move.riposte is not None else move
    feint = False
    if played.feint_until > 0:
        feint, rng = pcg.chance(rng, spec.policy.p_feint, PERMILLE)
    return do_move(index), rng, replace(memory, feint_planned=feint)


def _spacing(spec: BotSpec, gap: int, rng: pcg.Rng, memory: BotMemory) -> tuple[int, pcg.Rng, BotMemory]:
    preferred = spec.policy.preferred_gap
    if abs(gap - preferred) <= SPACING_SLACK:
        return Action.IDLE, rng, memory
    move, rng = pcg.chance(rng, spec.policy.p_approach, PERMILLE)
    if not move:
        return Action.IDLE, rng, memory
    return (Action.FORWARD if gap > preferred else Action.BACK), rng, memory


def _in_time(spec: BotSpec, gap: int, frames_left: int, walk: int, riposte: bool = False) -> frozenset[int]:
    """The bot's attacks (with a weight) that can walk into range and land
    within `frames_left` frames from now (as their riposte, if `riposte`)."""
    weights = dict(spec.policy.attack_weights)
    found = set()
    for index, base in enumerate(spec.moveset):
        if not _is_attack(base) or (weights and weights.get(base.name, 0) <= 0):
            continue
        assert isinstance(base, AttackSpec)
        move = base.riposte if riposte and base.riposte is not None else base
        short = max(0, gap - move.range)
        if short > 0 and walk == 0:
            continue
        walking = div(short + walk - 1, walk) if short else 0  # frames, rounded up
        # chosen now, the move's first frame is the next one: it lands startup + 1 frames ahead
        if walking + move.startup + 1 <= frames_left:
            found.add(index)
    return frozenset(found)


def _exhausted_until(opp: Fighter, opp_spec: AttackSpec | ParrySpec | None, frame: int, cfg: Config) -> int | None:
    """The last frame the opponent will be exhausted, if it is now, or owes
    debt and is stunned or recovering from a move; else None."""
    if opp.exhausted:
        return frame + opp.stun
    exhaustion = opp.debt * cfg.exhaustion_per_debt
    if exhaustion == 0:
        return None
    if opp.stun > 0 or opp.parry_stunned:  # pays when the stun runs out
        return frame + opp.stun + exhaustion
    if opp_spec is None or opp_spec.phase(opp.move_frame) != Phase.RECOVERY:
        return None
    return frame + opp_spec.total - opp.move_frame + exhaustion


def _roll(spec: BotSpec, gap: int, cfg: Config) -> int | None:
    """The roll to dodge with: forward if it can pass the opponent (as seen),
    else back; None if the bot has no rolls."""
    rolls = {m.direction: k for k, m in enumerate(spec.moveset) if isinstance(m, RollSpec)}
    forward = rolls.get(1)
    if forward is not None:
        roll = spec.moveset[forward]
        assert isinstance(roll, RollSpec)
        if roll.distance - gap >= cfg.min_gap:  # lands min_gap behind (the wall is not checked)
            return forward
    return rolls.get(-1, forward)


def _while_busy(me: Fighter, moveset: Moveset, memory: BotMemory) -> tuple[int, BotMemory]:
    move_spec = current_spec(me, moveset)
    if memory.feint_planned and isinstance(move_spec, AttackSpec) and me.move_frame == move_spec.feint_until:
        return Action.FEINT, replace(memory, feint_planned=False)
    return Action.IDLE, memory


def parametric_policy(
    spec: BotSpec, player: int, view: State, rng: pcg.Rng, memory: BotMemory, cfg: Config
) -> tuple[int, pcg.Rng, BotMemory]:
    policy = spec.policy
    me, opp = view.fighters[player], view.fighters[1 - player]
    gap = abs(opp.x - me.x)

    # 0. busy: only a planned feint can still be done. While stunned, decide
    # once per stun (keyed by the frame it ends) whether to wake up guarding;
    # bots without the guard don't roll, so their RNG stream is unchanged.
    if me.stun > 0:
        stun_end = view.frame + me.stun
        if policy.p_wakeup_guard > 0 and memory.wakeup_end != stun_end:
            guard, rng = pcg.chance(rng, policy.p_wakeup_guard, PERMILLE)
            memory = replace(memory, wakeup_end=stun_end, wakeup_guard=guard)
        return Action.IDLE, rng, memory
    if is_busy(me, spec.moveset):
        action, memory = _while_busy(me, spec.moveset, memory)
        return action, rng, memory
    memory = replace(memory, feint_planned=False)

    # 0b. wake-up guard: block until the delayed view catches up with the
    # frame the stun ended
    if memory.wakeup_guard and memory.wakeup_end is not None and view.frame <= memory.wakeup_end + policy.react_delay:
        return Action.BLOCK, rng, memory

    opp_spec = current_spec(opp, cfg.movesets[1 - player])
    opp_phase = opp_spec.phase(opp.move_frame) if opp_spec is not None else None
    move_started = view.frame - opp.move_frame  # fixed while the opponent's move lasts

    # 1. riposte an opponent in parry-stun
    if opp.parry_stunned:
        go, rng, memory = _decide_once(memory, (RIPOSTE, view.frame + opp.stun), rng, (policy.p_riposte,))
        if go:
            index, rng = _pick_attack(spec, gap, True, rng)
            if index is not None:
                return _start_attack(spec, index, True, rng, memory)
            return Action.FORWARD, rng, memory
        return _spacing(spec, gap, rng, memory)

    # 1a. stab a turned back while it lasts: the opponent turns once free,
    # and it is seen react_delay frames late. Keyed by when it will be free.
    if opp.turned and policy.p_backstab > 0:
        free_in = busy_frames(opp, cfg.movesets[1 - player])[1]
        in_time = _in_time(spec, gap, free_in - policy.react_delay, cfg.walk_forward, riposte=True)
        if in_time:
            go, rng, memory = _decide_once(memory, (BACKSTAB, view.frame + free_in), rng, (policy.p_backstab,))
            if go:
                index, rng = _pick_attack(spec, gap, True, rng, in_time)
                if index is not None:
                    return _start_attack(spec, index, True, rng, memory)
                return Action.FORWARD, rng, memory
            return _spacing(spec, gap, rng, memory)

    # 1b. punish an exhausted opponent, or one about to be, if an attack can
    # still land in time: the opponent is seen react_delay frames late, so
    # its exhaustion really ends that much earlier than it looks. The key is
    # the last exhausted frame as seen, the same whether seen ahead or during.
    exhausted_until = _exhausted_until(opp, opp_spec, view.frame, cfg)
    if exhausted_until is not None and policy.p_punish_exhausted > 0:
        frames_left = exhausted_until - policy.react_delay - view.frame
        in_time = _in_time(spec, gap, frames_left, cfg.walk_forward)
        if in_time:
            key = (EXHAUSTED, exhausted_until)
            go, rng, memory = _decide_once(memory, key, rng, (policy.p_punish_exhausted,))
            if go:
                index, rng = _pick_attack(spec, gap, False, rng, in_time)
                if index is not None:
                    return _start_attack(spec, index, False, rng, memory)
                return Action.FORWARD, rng, memory
            return _spacing(spec, gap, rng, memory)

    # 2. punish an attack that missed, during its recovery
    if isinstance(opp_spec, AttackSpec) and opp_phase == Phase.RECOVERY and not opp.move_hit:
        go, rng, memory = _decide_once(memory, (WHIFF, move_started), rng, (policy.p_whiff_punish,))
        if go:
            index, rng = _pick_attack(spec, gap, False, rng)
            if index is not None:
                return _start_attack(spec, index, False, rng, memory)
            return Action.FORWARD, rng, memory
        return _spacing(spec, gap, rng, memory)

    # 3. guard against an attack that reaches
    threat = (
        isinstance(opp_spec, AttackSpec)
        and opp_phase in (Phase.STARTUP, Phase.ACTIVE)
        and not opp.move_hit
        and not opp.turned  # striking away from the bot
        and gap <= opp_spec.range
    )
    if threat:
        # a light shield parries, a heavy one strikes: the same answer, with the same p_parry
        parry = next((k for k, m in enumerate(spec.moveset) if isinstance(m, ParrySpec | ShieldStrikeSpec)), None)
        roll = _roll(spec, gap, cfg)
        chances = (policy.p_parry if parry is not None else 0, policy.p_dodge if roll is not None else 0,
                   policy.p_block)  # GUARD_PARRY, GUARD_DODGE, GUARD_BLOCK
        guard, rng, memory = _decide_once(memory, (THREAT, move_started), rng, chances)
        if guard == GUARD_PARRY and parry is not None:
            return do_move(parry), rng, memory
        if guard == GUARD_DODGE and roll is not None:
            # The hit lands `lands_in` frames from now (0: this frame); a roll
            # started now is invulnerable on this frame and the next startup - 1.
            assert isinstance(opp_spec, AttackSpec)
            lands_in = opp_spec.startup - opp.move_frame - policy.react_delay
            invulnerable = spec.moveset[roll].startup
            if lands_in >= invulnerable:
                return Action.IDLE, rng, memory  # wait for the last moment
            if lands_in >= 0:
                return do_move(roll), rng, memory
        if guard == GUARD_BLOCK:
            return Action.BLOCK, rng, memory

    # 4. attack when something reaches
    if me.stamina >= policy.stamina_reserve:
        attack, rng = pcg.chance(rng, policy.p_attack, PERMILLE)
        if attack:
            index, rng = _pick_attack(spec, gap, False, rng)
            if index is not None:
                return _start_attack(spec, index, False, rng, memory)

    # 5. keep the preferred distance
    return _spacing(spec, gap, rng, memory)
