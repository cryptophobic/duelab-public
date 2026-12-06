"""pygame front end: input, fixed-rate tick loop and rendering.

The Viewer class advances the core and draws it; main() owns the pygame
event loop. The core runs in logic ticks (15 per second by default,
DESIGN §2); the display runs at 60 FPS and interpolates positions between
the last two ticks, so a tick shows for several display frames. Floats
appear only here, in screen coordinates.
"""

import argparse
from collections.abc import Sequence
from pathlib import Path

import pygame

from duelab.core.activity import Activity, activity_of
from duelab.core.events import Absorbed, Blocked, Dodged, Event, Feinted, Hit, Parried
from duelab.core.moves import AttackSpec, ParrySpec, Phase
from duelab.core.state import DEFAULT_CONFIG, Config, Fighter, facing, initial_state, toward
from duelab.core.step import current_spec, is_busy, step
from duelab.viewer.animation import Animator
from duelab.viewer.controls import Button, Controller, rolls
from duelab.viewer.gamepad import HELP_TEXT as PAD_HELP
from duelab.viewer.gamepad import HELP, NEW_ROUND, PAUSE, QUIT, Gamepads
from duelab.viewer.players import Player, make_players
from duelab.viewer.spritesheet import SpriteSet

WIDTH, HEIGHT = 1100, 460
MARGIN = 50
VIEW_MIN = 1300  # narrowest camera view, world units
VIEW_PAD = 450  # world units kept around the fighters
FIT_PAD = 300  # world units around the fighters a zoomed static camera always keeps (a sprite's width)
ZOOM_SPEED = 1.5  # a full right stick doubles or halves the static view in 1 / ZOOM_SPEED seconds
GROUND_Y = 330
BODY_H = 130
DISPLAY_FPS = 60
TICK_RATES = (5, 10, 15, 30, 60)  # logic ticks per second; 15 is real time
MAX_TICKS_PER_DRAW = 4  # after a stall, drop the backlog instead of fast-forwarding

BG = (24, 26, 32)
FG = (225, 225, 225)
DIM = (120, 120, 130)
COLORS = {
    "idle": (190, 190, 200),
    "startup": (235, 210, 80),
    "active": (235, 60, 60),
    "recovery": (130, 130, 140),
    "parry_window": (60, 215, 215),
    "block": (80, 140, 255),
    "hitstun": (255, 150, 0),
    "parry_stun": (220, 60, 220),
    "exhausted": (150, 110, 70),
    "roll": (120, 200, 120),
    "roll_invulnerable": (200, 255, 200),
}

KEYS: tuple[dict[int, Button], dict[int, Button]] = (
    {
        pygame.K_a: Button.LEFT, pygame.K_d: Button.RIGHT, pygame.K_s: Button.BLOCK,
        pygame.K_f: Button.FEINT, pygame.K_g: Button.MOVE_1, pygame.K_h: Button.MOVE_2,
        pygame.K_j: Button.MOVE_3, pygame.K_k: Button.ROLL,
    },
    {
        pygame.K_LEFT: Button.LEFT, pygame.K_RIGHT: Button.RIGHT, pygame.K_DOWN: Button.BLOCK,
        pygame.K_m: Button.FEINT, pygame.K_COMMA: Button.MOVE_1, pygame.K_PERIOD: Button.MOVE_2,
        pygame.K_SLASH: Button.MOVE_3, pygame.K_RSHIFT: Button.ROLL,
    },
)
MOVE_KEY_NAMES = (("G", "H", "J"), (",", ".", "/"))
ROLL_KEY_NAMES = ("K", "RShift")


HELP_HINT = "F1 / Create: controls"


def wrap(line: str, font: pygame.font.Font, width: int) -> list[str]:
    """`line` split at spaces into pieces no wider than `width` (a longer word stays whole)."""
    out: list[str] = []
    for word in line.split(" "):
        if out and font.size(out[-1] + " " + word)[0] <= width:
            out[-1] += " " + word
        else:
            out.append(word)
    return out


def help_lines(cfg: Config, players: tuple[Player | None, Player | None], pads: Sequence[str] = ()) -> tuple[str, ...]:
    """`pads`: names of the connected gamepads; they play for the human players in order."""
    def moves(i: int) -> str:
        names = "  ".join(f"{k} {m.name}" for k, m in zip(MOVE_KEY_NAMES[i], cfg.movesets[i]))
        if rolls(cfg.movesets[i]) is not None:
            names += f"  {ROLL_KEY_NAMES[i]} roll (+back: back)"
        return names

    keys = ("A/D move  S block  F feint (in a heavy: S/J/K feint into them)",
            "arrows  Down block  M feint (in a heavy: Down / / RShift feint into them)")
    return (
        *(f"P{i}: {keys[i]}  {moves(i)}" if p is None else f"P{i}: {p.name}" for i, p in enumerate(players)),
        *((f"{PAD_HELP[0]}  ({', '.join(pads)})", *PAD_HELP[1:]) if pads else ()),
        "P pause  N tick  R restart  -/= ticks/s  F1 this help  Esc quit",
    )


def fighter_state(f: Fighter, cfg: Config, i: int) -> tuple[str, str]:
    """(color key, label) describing what a fighter is doing."""
    activity = activity_of(f, cfg.movesets[i])
    match activity:
        case Activity.PARRY_STUN:
            return "parry_stun", f"parry-stun {f.stun}"
        case Activity.GUARD:
            return "block", "block"
        case Activity.BLOCKSTUN:
            return "block", f"block {f.stun}"
        case Activity.HITSTUN:
            return "hitstun", f"hitstun {f.stun}"
        case Activity.EXHAUSTED:
            return "exhausted", f"exhausted {f.stun}"
        case Activity.FREE:
            return "idle", "idle"
    spec = current_spec(f, cfg.movesets[i])
    assert spec is not None
    label = f"{spec.name} {f.move_frame}/{spec.total} {activity.name.lower()}"
    if isinstance(spec, ParrySpec) and activity == Activity.ACTIVE:
        return "parry_window", label
    if activity == Activity.ROLL:
        invulnerable = spec.phase(f.move_frame) == Phase.STARTUP
        return ("roll_invulnerable" if invulnerable else "roll"), f"{label}{' invulnerable' if invulnerable else ''}"
    return activity.name.lower(), label


def describe(event: Event, cfg: Config) -> str:
    who = f"P{event.attacker}"
    move = cfg.movesets[event.attacker][event.move]
    name = f"{move.name}{' (riposte)' if event.riposte else ''}"
    match event:
        case Hit():
            tags = "".join(t for t, on in ((" BACKSTAB", event.backstab), (" CRIT", event.crit),
                                           (" DESPERATE", event.desperate),
                                           (" ON ARMOR", event.armored)) if on)
            return f"{who} {name} hits for {event.damage}{tags}"
        case Blocked():
            debt = f", blocker in debt {event.debt}" if event.debt else ""
            return f"{who} {name} blocked, chip {event.chip}{debt}"
        case Parried():
            return f"{who} {name} PARRIED"
        case Feinted():
            return f"{who} feints {name}"
        case Absorbed():
            return f"{who} {name} absorbed by the shield"
        case Dodged():
            return f"{who} {name} DODGED"
        case _:
            raise TypeError(f"unknown event {event!r}")


class Viewer:
    def __init__(
        self, cfg: Config, seed: int, players: tuple[Player | None, Player | None],
        sprites: SpriteSet | None = None, static_camera: bool = False,
    ) -> None:
        self.cfg = cfg
        self.seed = seed
        self.players = players  # None: a human at the keyboard
        self.sprites = sprites  # None: fighters are drawn as rectangles
        self.static_camera = static_camera  # True: the whole arena, or zoomed by the right stick
        self.static_view: float | None = None  # the static camera's zoom wish, world units; None: the arena
        self.pads: list[str] = []  # names of the connected gamepads, for the help
        self.show_help = False  # all controls over the arena (F1, pad Create)
        self.controllers = (
            Controller(0, len(cfg.movesets[0]), rolls(cfg.movesets[0])),
            Controller(1, len(cfg.movesets[1]), rolls(cfg.movesets[1])),
        )
        self.restart()

    def restart(self) -> None:
        self.state = initial_state(self.seed, self.cfg)
        self.prev_state = self.state  # the tick before, for interpolation
        self.alpha = 1.0  # how far the display is from prev_state to state
        for player in self.players:
            if player is not None:
                player.reset(self.state)
        self.animator = Animator(self.cfg, self.state)
        self.log: list[tuple[int, str]] = []

    def _free(self, i: int) -> bool:
        f = self.state.fighters[i]
        return f.stun == 0 and not is_busy(f, self.cfg.movesets[i])

    def frame(self, held: tuple[frozenset[Button], frozenset[Button]],
              pressed: tuple[frozenset[Button], frozenset[Button]]) -> None:
        """Advance the core by one frame (no-op once the round is over)."""
        if self.state.outcome is not None:
            self.prev_state = self.state  # the last move (a KO's pushback) is done: no more sliding to and fro
            self.animator.tick_after_end()
            return
        self.prev_state = self.state
        actions = [0, 0]
        for i, player in enumerate(self.players):  # player 0 first, as in duelab.bot.match
            if player is None:
                me, opp = self.state.fighters[i], self.state.fighters[1 - i]
                actions[i] = self.controllers[i].action(held[i], pressed[i], self._free(i), toward(me, opp))
            else:
                actions[i], self.state = player.act(self.state)
        self.state, events = step(self.state, (actions[0], actions[1]), self.cfg)
        self.animator.observe(self.state, events)
        for e in events:
            self.log.append((self.state.frame, describe(e, self.cfg)))
        del self.log[:-6]  # what fits under the ground line

    # --- drawing -----------------------------------------------------------

    def zoom(self, stick: float, dt: float) -> None:
        """Right stick (-1 up .. +1 down) zooms a static camera in or out; the
        wish is kept within the arena and what fits both fighters."""
        if not self.static_camera or stick == 0:
            return
        width = self.cfg.arena_width
        wish = (self.static_view or width) * 2 ** (stick * ZOOM_SPEED * dt)
        self.static_view = max(self._fit(), min(width, wish))

    def _fit(self) -> float:
        """The narrowest view that still holds both fighters."""
        x0, x1 = self._x(0), self._x(1)
        return min(self.cfg.arena_width, abs(x1 - x0) + 2 * FIT_PAD)

    def _aim_camera(self) -> None:
        """Fighting-game camera: centred between the fighters, zoomed to keep
        both in view, never wider than the arena. A static camera shows the
        whole arena, or as much as the right stick asked (static_view), but
        never less than what holds both fighters: they walk apart, it widens."""
        x0, x1 = self._x(0), self._x(1)
        width = self.cfg.arena_width
        if self.static_camera:
            view = max(self._fit(), self.static_view or width)
        else:
            view = min(width, max(VIEW_MIN, abs(x1 - x0) + 2 * VIEW_PAD))
        left = min(max((x0 + x1) / 2 - view / 2, 0), width - view)
        self._cam_left = left
        self._px_per_unit = (WIDTH - 2 * MARGIN) / view

    def _facing(self, i: int) -> int:
        return facing(self.state.fighters[i], self.state.fighters[1 - i])

    def _x(self, i: int) -> float:
        """Fighter i's position on screen, between the last two ticks."""
        before, now = self.prev_state.fighters[i].x, self.state.fighters[i].x
        return before + (now - before) * self.alpha

    def _sx(self, x: float) -> float:
        return MARGIN + (x - self._cam_left) * self._px_per_unit

    def draw(self, surf: pygame.Surface, font: pygame.font.Font, tps: int, paused: bool) -> None:
        surf.fill(BG)
        self._aim_camera()
        pygame.draw.line(surf, DIM, (self._sx(0), GROUND_Y), (self._sx(self.cfg.arena_width), GROUND_Y), 2)
        for wall in (0, self.cfg.arena_width):
            pygame.draw.line(surf, DIM, (self._sx(wall), GROUND_Y), (self._sx(wall), GROUND_Y - 200), 2)
        body_w = self.cfg.min_gap * self._px_per_unit
        for i, f in enumerate(self.state.fighters):
            self._draw_fighter(surf, font, i, f, body_w)
        for i, f in enumerate(self.state.fighters):  # reach on top of both bodies
            self._draw_reach(surf, i, f)
        self._draw_bars(surf, font)
        for k, (frame, text) in enumerate(reversed(self.log)):
            color = FG if k == 0 else DIM
            surf.blit(font.render(f"{frame:5d}  {text}", True, color), (MARGIN, GROUND_Y + 15 + 17 * k))
        if self.show_help:
            self._draw_help(surf, font)
        else:
            hint = font.render(HELP_HINT, True, DIM)
            surf.blit(hint, (WIDTH - MARGIN - hint.get_width(), GROUND_Y + 15))
        status = f"tick {self.state.frame}/{self.cfg.time_limit}  {tps} ticks/s{'  PAUSED' if paused else ''}"
        surf.blit(font.render(status, True, FG), (WIDTH // 2 - 110, 12))
        if self.state.outcome is not None:
            banner = font.render(f"{self.state.outcome.name}  -  R / cross: new round   Esc / square: quit", True, (255, 255, 120))
            surf.blit(banner, (WIDTH // 2 - banner.get_width() // 2, 120))

    def _draw_help(self, surf: pygame.Surface, font: pygame.font.Font) -> None:
        """All controls, word-wrapped, on a panel over the arena."""
        lines = [part for line in help_lines(self.cfg, self.players, self.pads)
                 for part in wrap(line, font, WIDTH - 4 * MARGIN)]
        top = 150
        panel = pygame.Surface((WIDTH - 2 * MARGIN, 17 * len(lines) + 16), pygame.SRCALPHA)
        panel.fill((*BG, 235))
        surf.blit(panel, (MARGIN, top))
        for k, line in enumerate(lines):
            surf.blit(font.render(line, True, FG), (2 * MARGIN, top + 8 + 17 * k))

    def _draw_fighter(self, surf: pygame.Surface, font: pygame.font.Font, i: int, f: Fighter, body_w: float) -> None:
        key, _ = fighter_state(f, self.cfg, i)
        cx = self._sx(self._x(i))
        pose = self.animator.pose(self.state, i) if self.sprites is not None else None
        top = GROUND_Y - BODY_H
        if self.sprites is not None and pose is not None:
            top = GROUND_Y - self.sprites.height_px(self._px_per_unit)
            self.sprites.draw(surf, pose, i, self._facing(i), cx, GROUND_Y, self._px_per_unit)
            # Phase strip under the feet keeps the frame-data colours readable.
            strip = pygame.Rect(cx - body_w / 2, GROUND_Y + 3, body_w, 6)
            pygame.draw.rect(surf, (255, 215, 0) if f.riposte else COLORS[key], strip)
        else:
            body = pygame.Rect(cx - body_w / 2, GROUND_Y - BODY_H, body_w, BODY_H)
            pygame.draw.rect(surf, COLORS[key], body)
            if f.riposte:
                pygame.draw.rect(surf, (255, 215, 0), body, 3)
            eye_y = GROUND_Y - BODY_H + 20
            pygame.draw.line(surf, BG, (cx, eye_y), (cx + self._facing(i) * body_w / 3, eye_y), 4)
        tag = font.render(f"P{i}", True, FG)
        surf.blit(tag, (cx - tag.get_width() / 2, top - 22))

    def _draw_reach(self, surf: pygame.Surface, i: int, f: Fighter) -> None:
        """Attack reach during startup (outline) and active frames (filled)."""
        spec = current_spec(f, self.cfg.movesets[i])
        if not isinstance(spec, AttackSpec) or spec.phase(f.move_frame) == Phase.RECOVERY:
            return
        key, _ = fighter_state(f, self.cfg, i)
        cx = self._sx(self._x(i))
        reach = self._sx(self._x(i) + self._facing(i) * spec.range) - cx
        rect = pygame.Rect(min(cx, cx + reach), GROUND_Y - BODY_H // 2 - 6, abs(reach), 12)
        width = 0 if spec.phase(f.move_frame) == Phase.ACTIVE else 2
        pygame.draw.rect(surf, COLORS[key], rect, width)

    def _draw_bars(self, surf: pygame.Surface, font: pygame.font.Font) -> None:
        bar_w = 300
        for i, f in enumerate(self.state.fighters):
            x = MARGIN if i == 0 else WIDTH - MARGIN - bar_w
            for row, (name, value, top, color) in enumerate((
                ("HP", f.hp, self.cfg.max_hp, (210, 60, 60)),
                ("ST", f.stamina, self.cfg.max_stamina, (70, 190, 90)),
            )):
                y = 12 + row * 22
                pygame.draw.rect(surf, (60, 60, 70), (x, y, bar_w, 16))
                pygame.draw.rect(surf, color, (x, y, bar_w * value / top, 16))
                surf.blit(font.render(f"{name} {value}", True, FG), (x + 4, y))
            key, label = fighter_state(f, self.cfg, i)
            pygame.draw.rect(surf, COLORS[key], (x, 60, 12, 14))
            surf.blit(font.render(f"P{i}  {label}", True, FG), (x + 18, 59))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Play duelab by hand, against a bot, or watch two bots.")
    who = ("human, idle, random (add :heavy for a heavy shield, e.g. human:heavy), "
           "a bot file (bots/*.json) or a trained run (runs/<name>)")
    parser.add_argument("--p0", default="human", help=f"left player: {who}")
    parser.add_argument("--p1", default="random", help=f"right player: {who}")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tps", type=int, choices=TICK_RATES, default=15,
                        help="logic ticks per second (15 = real time); the display stays at 60 FPS")
    parser.add_argument("--sprites", type=Path, default=None,
                        help="directory with the sprite sheets (not part of the repo)")
    parser.add_argument("--static-camera", action="store_true",
                        help="always show the whole arena instead of following the fighters")
    args = parser.parse_args(argv)

    pygame.init()
    surf = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("duelab")
    font = pygame.font.Font(None, 22)
    clock = pygame.time.Clock()
    gamepads = Gamepads()
    sprites = SpriteSet(args.sprites.expanduser()) if args.sprites else None
    def new_viewer() -> Viewer:
        cfg, players = make_players((args.p0, args.p1), args.seed, DEFAULT_CONFIG)
        return Viewer(cfg, args.seed, players, sprites, static_camera=args.static_camera)

    def new_round(old: Viewer) -> Viewer:
        viewer = new_viewer()
        viewer.static_view = old.static_view  # a new round keeps the zoom and the help
        viewer.show_help = old.show_help
        return viewer

    viewer = new_viewer()
    rate = TICK_RATES.index(args.tps)
    paused = False
    elapsed = 0.0  # seconds since the last tick
    dt = 0.0
    # Key presses wait here until a tick consumes them: at 60 FPS and 15
    # ticks/s most display frames have no tick, and a press must not vanish.
    pressed: tuple[set[Button], set[Button]] = (set(), set())

    running = True
    while running:
        step_once = False
        for event in pygame.event.get():
            gamepads.handle(event)
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                match event.key:
                    case pygame.K_ESCAPE:
                        running = False
                    case pygame.K_F1:
                        viewer.show_help = not viewer.show_help
                    case pygame.K_p:
                        paused = not paused
                    case pygame.K_n:
                        step_once = True
                    case pygame.K_r:
                        viewer = new_round(viewer)
                    case pygame.K_MINUS:
                        rate = max(0, rate - 1)
                    case pygame.K_EQUALS:
                        rate = min(len(TICK_RATES) - 1, rate + 1)
                for i in range(2):
                    if event.key in KEYS[i]:
                        pressed[i].add(KEYS[i][event.key])
        keys = pygame.key.get_pressed()
        held = [frozenset(b for k, b in KEYS[i].items() if keys[k]) for i in range(2)]
        # The k-th pad plays for the k-th human player, alongside the keyboard.
        pad_input, pad_menu = gamepads.poll()
        humans = [i for i, p in enumerate(viewer.players) if p is None]
        for i, (pad_held, pad_pressed) in zip(humans, pad_input):
            held[i] |= pad_held
            pressed[i].update(pad_pressed)
        paused ^= PAUSE in pad_menu
        viewer.show_help ^= HELP in pad_menu
        if viewer.state.outcome is not None:  # mid-round these buttons do nothing, so a stray press can't end it
            if QUIT in pad_menu:
                running = False
            elif NEW_ROUND in pad_menu:
                viewer = new_round(viewer)
        viewer.pads = gamepads.names()
        viewer.zoom(gamepads.zoom_stick(), dt)
        period = 1 / TICK_RATES[rate]
        ticks = 0
        if step_once:
            ticks = 1
        elif not paused:
            elapsed += dt
            ticks = min(int(elapsed / period), MAX_TICKS_PER_DRAW)
            elapsed = elapsed - ticks * period if ticks < MAX_TICKS_PER_DRAW else 0.0
        for _ in range(ticks):
            viewer.frame((held[0], held[1]), (frozenset(pressed[0]), frozenset(pressed[1])))
            pressed = (set(), set())
        viewer.alpha = 1.0 if paused else min(elapsed / period, 1.0)
        viewer.draw(surf, font, TICK_RATES[rate], paused)
        pygame.display.flip()
        dt = clock.tick(DISPLAY_FPS) / 1000
    pygame.quit()
