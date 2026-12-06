"""Loads sprite sheets from an external directory and draws poses.

The art is licensed for use but not for redistribution, so it is never part
of the repository: the viewer gets a path (`--sprites`). Sprites are a purely
cosmetic layer of the viewer and never feed observations or training.
"""

from collections.abc import Callable
from pathlib import Path

import pygame

from duelab.viewer.animation import SHEET_FRAMES, Pose

FRAME_PX = 128
# World units per sprite pixel: the stance (48 px wide) then spans min_gap and
# the jab's thrust roughly matches its range, so art and frame data agree.
UNITS_PER_SPRITE_PX = 2.1
P1_TINT = (255, 175, 175)  # tells the two identical knights apart
# Sheets the art may lack, each with the pose shown in its place.
OPTIONAL: dict[str, Callable[[int], Pose]] = {
    "Falling": lambda k: ("Hurt", min(k, 3)) if k <= 3 else ("Dead", min(k - 4, 4)),
}


class SpriteSet:
    def __init__(self, directory: Path) -> None:
        self.frames: dict[str, list[tuple[pygame.Surface, pygame.Surface]]] = {}
        for name, count in SHEET_FRAMES.items():
            path = directory / f"{name}.png"
            if not path.exists() and name in OPTIONAL:
                continue
            if not path.exists():
                raise FileNotFoundError(f"sprite sheet not found: {path}")
            sheet = pygame.image.load(path)
            if sheet.get_width() != count * FRAME_PX or sheet.get_height() != FRAME_PX:
                raise ValueError(f"{path}: expected {count} frames of {FRAME_PX}px")
            frames = []
            for k in range(count):
                frame = sheet.subsurface((k * FRAME_PX, 0, FRAME_PX, FRAME_PX))
                tinted = frame.copy()
                tinted.fill(P1_TINT, special_flags=pygame.BLEND_RGB_MULT)
                frames.append((frame, tinted))
            self.frames[name] = frames
        # Feet and body centre measured once on the stance, used for all poses
        # so the character doesn't jitter between sheets.
        box = pygame.mask.from_surface(self.frames["Fighting_Stance"][0][0]).get_bounding_rects()
        union = box[0].unionall(box[1:])
        self.anchor_x = union.centerx
        self.anchor_y = union.bottom
        self.height = union.height  # character height in sprite pixels
        # An optional sheet may draw its character elsewhere in the frame: its
        # first (standing) frame is centred where the stance is.
        self.shift_x = {name: self._centre_x(name) - self.anchor_x for name in OPTIONAL if name in self.frames}

    def _centre_x(self, sheet: str) -> int:
        box = pygame.mask.from_surface(self.frames[sheet][0][0]).get_bounding_rects()
        return box[0].unionall(box[1:]).centerx

    def height_px(self, px_per_unit: float) -> float:
        return self.height * px_per_unit * UNITS_PER_SPRITE_PX

    def draw(
        self, surf: pygame.Surface, pose: Pose, player: int, facing: int, x: float, ground_y: float,
        px_per_unit: float,
    ) -> None:
        """Draw `pose` with the body centre at x and the feet on ground_y, scaled
        with the world. Sheets face right; facing left (-1) mirrors the frame;
        player 1 is tinted."""
        sheet, index = pose
        if sheet not in self.frames:
            sheet, index = OPTIONAL[sheet](index)
        scale = px_per_unit * UNITS_PER_SPRITE_PX
        frame = self.frames[sheet][index][player]
        if facing < 0:
            frame = pygame.transform.flip(frame, True, False)
        frame = pygame.transform.scale_by(frame, scale)
        anchor = self.anchor_x + self.shift_x.get(sheet, 0)
        ax = anchor if facing > 0 else FRAME_PX - anchor
        surf.blit(frame, (x - ax * scale, ground_y - self.anchor_y * scale))
