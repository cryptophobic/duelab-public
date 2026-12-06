"""BotSpec: a bot as data. Parsing, validation and dumping of its JSON form.

A BotSpec is a moveset (frame data, the same `AttackSpec` / `ParrySpec` /
`ShieldStrikeSpec` / `RollSpec` the core plays), the shield the bot carries, and the
parameters of one parametric policy. Probabilities are
integer per-mille (600 = 0.6), like everything in the core.

JSON shape (version 1):

    {
      "botspec": 1,
      "name": "counterpuncher",
      "moves": [
        {"kind": "attack", "name": "jab", "startup": 3, ..., "riposte": {...}},
        {"kind": "parry", "name": "parry", "startup": 2, ...}
      ],
      "shield": {"name": "light"},
      "policy": {"react_delay": 4, "p_parry": 600, ...}
    }

`shield` is optional (a light shield). A heavy shield, {"name": "heavy",
"absorb": 250}, comes with a "shield_strike" move instead of the parry.

Move fields mirror the core dataclasses: a field without a default there is
required here, one with a default is optional. Parsing is strict: unknown
keys, non-integer numbers and newer versions are rejected, and every error
names its path (`moves[1].startup`).
"""

import json
from dataclasses import MISSING, dataclass, fields
from pathlib import Path
from typing import Any

from duelab.core.moves import (
    LIGHT_SHIELD, AttackSpec, Move, Moveset, ParrySpec, RollSpec, ShieldSpec, ShieldStrikeSpec, fits_shield,
)

BOTSPEC_VERSION = 1
PERMILLE = 1000
MAX_REACT_DELAY = 60  # frames


class BotSpecError(ValueError):
    """A BotSpec that can't be loaded; the message starts with the bad path."""


@dataclass(frozen=True, slots=True)
class PolicyParams:
    """Parameters of the one parametric policy (`duelab.bot.policy` says how
    each is used). Every field has a safe default so that older bot files
    stay valid when new parameters appear."""

    react_delay: int = 0  # frames the bot's view of the game lags behind
    preferred_gap: int = 200  # units the bot tries to keep to the opponent
    p_approach: int = 500  # per-mille per frame: step toward preferred_gap when off it
    p_attack: int = 300  # per-mille per frame: attack when an own attack reaches
    attack_weights: tuple[tuple[str, int], ...] = ()  # move name -> weight; () = all equal
    p_feint: int = 0  # per-mille per attack: feint one that has a feint window
    p_block: int = 0  # per-mille per opponent attack that reaches: block it
    p_parry: int = 0  # per-mille per opponent attack that reaches: parry it (tried before p_block)
    p_whiff_punish: int = 0  # per-mille per missed opponent attack: punish its recovery
    p_riposte: int = 0  # per-mille per parry-stun of the opponent: riposte
    stamina_reserve: int = 0  # don't start attacks below this stamina
    p_wakeup_guard: int = 0  # per-mille per own stun: come out of it holding block
    p_punish_exhausted: int = 0  # per-mille per exhaustion of the opponent: attack it (0: rule off)
    p_dodge: int = 0  # per-mille per opponent attack that reaches: roll (tried after p_parry, before p_block)
    p_backstab: int = 0  # per-mille per turned back of the opponent: attack it (0: rule off)

    def __post_init__(self) -> None:
        for f in fields(self):
            if f.name.startswith("p_") and not 0 <= getattr(self, f.name) <= PERMILLE:
                raise ValueError(f"{f.name}: per-mille, need 0..{PERMILLE}")
        if not 0 <= self.react_delay <= MAX_REACT_DELAY:
            raise ValueError(f"react_delay: need 0..{MAX_REACT_DELAY}")
        if self.preferred_gap < 0 or self.stamina_reserve < 0:
            raise ValueError("preferred_gap and stamina_reserve must be non-negative")
        names = [name for name, _ in self.attack_weights]
        if len(names) != len(set(names)):
            raise ValueError("attack_weights: a move is listed twice")
        if any(weight < 0 for _, weight in self.attack_weights):
            raise ValueError("attack_weights: weights must be non-negative")


@dataclass(frozen=True, slots=True)
class BotSpec:
    name: str
    moveset: Moveset
    policy: PolicyParams
    shield: ShieldSpec = LIGHT_SHIELD

    def __post_init__(self) -> None:
        if not self.moveset:
            raise ValueError("moves: a bot needs at least one move")
        why = fits_shield(self.moveset, self.shield)
        if why is not None:
            raise ValueError(f"shield: {why}")
        names = [move.name for move in self.moveset]
        if len(names) != len(set(names)):
            raise ValueError("moves: move names must be unique")
        attacks = {move.name for move in self.moveset if isinstance(move, AttackSpec)}
        unknown = [name for name, _ in self.policy.attack_weights if name not in attacks]
        if unknown:
            raise ValueError(f"policy.attack_weights: not attacks of this bot: {unknown}")


# --- parsing ---------------------------------------------------------------------

_KINDS: dict[str, type[Move]] = {
    "attack": AttackSpec, "parry": ParrySpec, "shield_strike": ShieldStrikeSpec, "roll": RollSpec,
}
_KIND_OF = {cls: kind for kind, cls in _KINDS.items()}


def _int(value: object, path: str) -> int:
    # bool is an int in Python; `true` in a frame count is a typo, not a 1.
    if not isinstance(value, int) or isinstance(value, bool):
        raise BotSpecError(f"{path}: expected an integer, got {value!r}")
    return value


def _bool(value: object, path: str) -> bool:
    if not isinstance(value, bool):
        raise BotSpecError(f"{path}: expected true or false, got {value!r}")
    return value


def _object(value: object, path: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise BotSpecError(f"{path}: expected an object, got {value!r}")
    return value


def _check_keys(data: dict[str, Any], allowed: set[str], required: set[str], path: str) -> None:
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise BotSpecError(f"{path}: unknown keys {unknown}")
    missing = sorted(required - set(data))
    if missing:
        raise BotSpecError(f"{path}: missing keys {missing}")


def _parse_move(data: object, path: str, *, nested: bool = False) -> Move:
    obj = _object(data, path)
    kind = "attack" if nested else obj.get("kind")
    if kind not in _KINDS:
        raise BotSpecError(f"{path}.kind: expected one of {sorted(_KINDS)}, got {kind!r}")
    cls = _KINDS[kind]
    allowed = {f.name for f in fields(cls)} | ({"kind"} if not nested else set())
    required = {f.name for f in fields(cls) if f.default is MISSING} | ({"kind"} if not nested else set())
    _check_keys(obj, allowed, required, path)

    values: dict[str, Any] = {}
    for f in fields(cls):
        if f.name not in obj:
            continue
        value = obj[f.name]
        where = f"{path}.{f.name}"
        if f.name == "name":
            if not isinstance(value, str) or not value:
                raise BotSpecError(f"{where}: expected a non-empty string")
            values[f.name] = value
        elif f.name == "riposte":
            values[f.name] = None if value is None else _parse_move(value, where, nested=True)
        elif f.type in (bool, "bool"):
            values[f.name] = _bool(value, where)
        else:
            values[f.name] = _int(value, where)
    try:
        return cls(**values)
    except ValueError as err:
        raise BotSpecError(f"{path}: {err}") from err


def _parse_policy(data: object, path: str) -> PolicyParams:
    obj = _object(data, path)
    allowed = {f.name for f in fields(PolicyParams)}
    _check_keys(obj, allowed, set(), path)
    values: dict[str, Any] = {}
    for name, value in obj.items():
        where = f"{path}.{name}"
        if name == "attack_weights":
            weights = _object(value, where)
            values[name] = tuple((move, _int(w, f"{where}.{move}")) for move, w in weights.items())
        else:
            values[name] = _int(value, where)
    try:
        return PolicyParams(**values)
    except ValueError as err:
        raise BotSpecError(f"{path}.{err}") from err


def _parse_shield(data: object, path: str) -> ShieldSpec:
    obj = _object(data, path)
    _check_keys(obj, {"name", "absorb"}, {"name"}, path)
    name = obj["name"]
    if not isinstance(name, str) or not name:
        raise BotSpecError(f"{path}.name: expected a non-empty string")
    try:
        return ShieldSpec(name, _int(obj.get("absorb", 0), f"{path}.absorb"))
    except ValueError as err:
        raise BotSpecError(f"{path}: {err}") from err


def parse_botspec(data: object) -> BotSpec:
    """BotSpec from its decoded JSON (dicts, lists, ints, strings)."""
    obj = _object(data, "botspec")
    _check_keys(obj, {"botspec", "name", "moves", "shield", "policy"}, {"botspec", "name", "moves"}, "botspec")
    version = _int(obj["botspec"], "botspec.botspec")
    if version != BOTSPEC_VERSION:
        raise BotSpecError(f"botspec.botspec: version {version} is not supported (this code reads {BOTSPEC_VERSION})")
    name = obj["name"]
    if not isinstance(name, str) or not name:
        raise BotSpecError("botspec.name: expected a non-empty string")
    moves = obj["moves"]
    if not isinstance(moves, list):
        raise BotSpecError(f"moves: expected a list, got {moves!r}")
    moveset = tuple(_parse_move(m, f"moves[{k}]") for k, m in enumerate(moves))
    policy = _parse_policy(obj.get("policy", {}), "policy")
    shield = _parse_shield(obj["shield"], "shield") if "shield" in obj else LIGHT_SHIELD
    try:
        return BotSpec(name, moveset, policy, shield)
    except ValueError as err:
        raise BotSpecError(str(err)) from err


def load_botspec(path: Path) -> BotSpec:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as err:
        raise BotSpecError(f"{path}: not valid JSON: {err}") from err
    try:
        return parse_botspec(data)
    except BotSpecError as err:
        raise BotSpecError(f"{path}: {err}") from err


# --- dumping ---------------------------------------------------------------------


def _dump_move(move: Move, *, nested: bool = False) -> dict[str, Any]:
    out: dict[str, Any] = {} if nested else {"kind": _KIND_OF[type(move)]}
    for f in fields(move):
        value = getattr(move, f.name)
        if f.default is not MISSING and value == f.default:
            continue  # optional fields left at their default stay out of the file
        out[f.name] = _dump_move(value, nested=True) if f.name == "riposte" else value
    return out


def dump_botspec(spec: BotSpec) -> dict[str, Any]:
    """The JSON-ready form of `spec`; `parse_botspec` reads it back unchanged."""
    policy: dict[str, Any] = {}
    for f in fields(PolicyParams):
        value = getattr(spec.policy, f.name)
        if value == f.default:
            continue
        policy[f.name] = dict(value) if f.name == "attack_weights" else value
    return {
        "botspec": BOTSPEC_VERSION,
        "name": spec.name,
        "moves": [_dump_move(move) for move in spec.moveset],
        **({} if spec.shield == LIGHT_SHIELD else {"shield": {"name": spec.shield.name, "absorb": spec.shield.absorb}}),
        "policy": policy,
    }