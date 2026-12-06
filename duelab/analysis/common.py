"""What the analysis pages share: reading a tick off the core, and rendering."""

import json
from pathlib import Path
from typing import Any

from duelab.core.activity import Activity, activity_of
from duelab.core.events import Absorbed, Blocked, Dodged, Event, Feinted, Hit, Parried
from duelab.core.moves import Moveset
from duelab.core.state import Fighter

HERE = Path(__file__).parent


def tick_activity(before: Fighter, after: Fighter, moveset: Moveset) -> Activity:
    """What the fighter was doing during the tick. A stun's last locked tick
    already ends with stun == 0, so it is read off the state before it."""
    activity = activity_of(after, moveset)
    if activity in (Activity.FREE, Activity.GUARD) and before.stun > 0:
        activity = activity_of(before, moveset)
    return activity


def describe_event(event: Event, names: tuple[tuple[str, ...], tuple[str, ...]]) -> tuple[str, bool]:
    """A short Ukrainian description, and whether player 0 did it. `names`:
    each player's move names (the event's move is the attacker's)."""
    who = ("ти", "суперник")
    moves = names[event.attacker]
    if isinstance(event, Hit):
        extra = [k for k, on in (("у спину", event.backstab), ("крит", event.crit), ("ріпост", event.riposte),
                                 ("відчай", event.desperate), ("по броні, прийом не перервано", event.armored)) if on]
        tail = f", {', '.join(extra)}" if extra else ""
        return f"💥 {who[event.attacker]}: {moves[event.move]} влучає, −{event.damage} HP{tail}", event.attacker == 0
    if isinstance(event, Blocked):
        debt = f", борг {event.debt} (буде виснаження)" if event.debt else ""
        return (f"🛡 {who[1 - event.attacker]}: блок {moves[event.move]}, −{event.chip} HP крізь блок{debt}",
                event.attacker == 1)
    if isinstance(event, Absorbed):
        debt = f", борг {event.debt} (буде виснаження)" if event.debt else ""
        return (f"🪨 {who[1 - event.attacker]}: shield strike поглинає {moves[event.move]} — "
                f"нападник відскакує{debt}", event.attacker == 1)
    if isinstance(event, Dodged):
        return f"🤸 {who[1 - event.attacker]}: {moves[event.move]} проходить крізь перекат", event.attacker == 1
    if isinstance(event, Parried):
        return f"🌀 {who[1 - event.attacker]}: парирує {moves[event.move]}", event.attacker == 1
    assert isinstance(event, Feinted)
    return f"🎭 {who[event.attacker]}: фінт, {moves[event.move]} скасовано", event.attacker == 0


def render_page(template: str, data: dict[str, Any]) -> str:
    """The template with the shared CSS and the data inlined: one file, no dependencies."""
    page = (HERE / template).read_text(encoding="utf-8")
    page = page.replace("/*COMMON_CSS*/", (HERE / "page.css").read_text(encoding="utf-8").rstrip("\n"))
    return page.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False, separators=(",", ":")))
