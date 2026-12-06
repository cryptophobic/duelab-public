import copy
import json
from pathlib import Path
from typing import Any

import pytest

from duelab.bot.spec import (
    BOTSPEC_VERSION,
    BotSpec,
    BotSpecError,
    PolicyParams,
    dump_botspec,
    load_botspec,
    parse_botspec,
)
from duelab.core.moves import DEFAULT_MOVESET, HEAVY, JAB, PARRY, RIPOSTE


def default_spec(**policy: Any) -> BotSpec:
    return BotSpec("default", DEFAULT_MOVESET, PolicyParams(**policy))


def default_json(**policy: Any) -> dict[str, Any]:
    return dump_botspec(default_spec(**policy))


def test_default_moveset_round_trips() -> None:
    spec = default_spec(react_delay=4, p_parry=600, attack_weights=(("jab", 3), ("heavy", 1)))
    data = dump_botspec(spec)
    assert parse_botspec(json.loads(json.dumps(data))) == spec


def test_dump_is_readable_json() -> None:
    data = default_json()
    assert data["botspec"] == BOTSPEC_VERSION
    jab = data["moves"][0]
    assert jab["kind"] == "attack" and jab["name"] == "jab"
    assert jab["riposte"]["name"] == RIPOSTE.name and "kind" not in jab["riposte"]
    assert "knockback" not in jab  # optional fields at their default stay out
    assert data["moves"][1]["knockback"] == HEAVY.knockback
    assert data["moves"][2] == {
        "kind": "parry", "name": "parry", "startup": PARRY.startup, "active": PARRY.active,
        "recovery": PARRY.recovery, "stamina_cost": PARRY.stamina_cost, "parry_stun": PARRY.parry_stun,
    }
    assert data["policy"] == {}


def test_parsed_moves_are_the_core_dataclasses() -> None:
    spec = parse_botspec(default_json())
    assert spec.moveset == DEFAULT_MOVESET
    assert spec.moveset[0] is not JAB  # a fresh object, equal by value


def test_policy_section_is_optional() -> None:
    data = default_json()
    del data["policy"]
    assert parse_botspec(data).policy == PolicyParams()


def test_load_from_file(tmp_path: Path) -> None:
    path = tmp_path / "bot.json"
    path.write_text(json.dumps(default_json(p_block=250)), encoding="utf-8")
    assert load_botspec(path).policy.p_block == 250


def test_invalid_json_file_names_the_file(tmp_path: Path) -> None:
    path = tmp_path / "broken.json"
    path.write_text("{ not json", encoding="utf-8")
    with pytest.raises(BotSpecError, match="broken.json"):
        load_botspec(path)


def edited(edit: str) -> dict[str, Any]:
    """The default bot's JSON with one deliberate mistake."""
    data = copy.deepcopy(default_json())
    jab = data["moves"][0]
    match edit:
        case "unknown top key":
            data["colour"] = "red"
        case "missing name":
            del data["name"]
        case "newer version":
            data["botspec"] = BOTSPEC_VERSION + 1
        case "moves not a list":
            data["moves"] = {"jab": jab}
        case "no moves":
            data["moves"] = []
        case "unknown kind":
            jab["kind"] = "kick"
        case "unknown move key":
            jab["dmg"] = 5
        case "missing move key":
            del jab["startup"]
        case "float frame count":
            jab["startup"] = 3.0
        case "bool frame count":
            jab["active"] = True
        case "string frame count":
            jab["recovery"] = "4"
        case "core validation":
            jab["feint_until"] = jab["startup"] + 1
        case "nested riposte with kind":
            jab["riposte"]["kind"] = "attack"
        case "duplicate move names":
            data["moves"][1]["name"] = "jab"
        case "unknown policy key":
            data["policy"]["p_teleport"] = 100
        case "per-mille out of range":
            data["policy"]["p_parry"] = 1001
        case "react delay too long":
            data["policy"]["react_delay"] = 61
        case "weights name a parry":
            data["policy"]["attack_weights"] = {"parry": 1}
        case "weights name no move":
            data["policy"]["attack_weights"] = {"uppercut": 1}
    return data


@pytest.mark.parametrize(
    "edit, where",
    [
        ("unknown top key", "botspec: unknown keys"),
        ("missing name", "botspec: missing keys"),
        ("newer version", "botspec.botspec: version"),
        ("moves not a list", "moves: expected a list"),
        ("no moves", "at least one move"),
        ("unknown kind", "moves[0].kind"),
        ("unknown move key", "moves[0]: unknown keys ['dmg']"),
        ("missing move key", "moves[0]: missing keys ['startup']"),
        ("float frame count", "moves[0].startup: expected an integer"),
        ("bool frame count", "moves[0].active: expected an integer"),
        ("string frame count", "moves[0].recovery: expected an integer"),
        ("core validation", "moves[0]: jab: need 0 <= feint_until <= startup"),
        ("nested riposte with kind", "moves[0].riposte: unknown keys ['kind']"),
        ("duplicate move names", "move names must be unique"),
        ("unknown policy key", "policy: unknown keys ['p_teleport']"),
        ("per-mille out of range", "policy.p_parry"),
        ("react delay too long", "policy.react_delay"),
        ("weights name a parry", "not attacks of this bot"),
        ("weights name no move", "not attacks of this bot"),
    ],
)
def test_mistakes_are_rejected_with_their_path(edit: str, where: str) -> None:
    with pytest.raises(BotSpecError) as err:
        parse_botspec(edited(edit))
    assert where in str(err.value)


def test_policy_defaults_are_valid_and_safe() -> None:
    p = PolicyParams()
    assert p.react_delay == 0 and p.attack_weights == ()
    assert p.p_block == p.p_parry == p.p_feint == 0