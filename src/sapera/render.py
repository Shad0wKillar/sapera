"""Headless NumPy RGB renderer and interactive Pygame renderer for Sapera."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from sapera.types import DeathReason, Direction

if TYPE_CHECKING:
    from sapera.core import SnakeGame


# Modern dark slate + emerald + coral palette
BG_EVEN = np.array([19, 23, 34], dtype=np.uint8)       # #131722
BG_ODD = np.array([24, 29, 43], dtype=np.uint8)        # #181d2b
HEAD_COLOR = np.array([74, 222, 128], dtype=np.uint8)  # #4ade80
NECK_COLOR = np.array([52, 211, 153], dtype=np.uint8)  # #34d399
TAIL_COLOR = np.array([13, 148, 136], dtype=np.uint8)  # #0d9488
FOOD_COLOR = np.array([244, 63, 94], dtype=np.uint8)   # #f43f5e
FOOD_GLOW = np.array([120, 32, 54], dtype=np.uint8)
FOOD_SHINE = np.array([254, 205, 211], dtype=np.uint8)
BIG_EGG_GLOW = np.array([120, 82, 18], dtype=np.uint8)
BIG_EGG_COLOR = np.array([245, 158, 11], dtype=np.uint8)   # #f59e0b
BIG_EGG_INNER = np.array([253, 224, 71], dtype=np.uint8)   # #fde047
BIG_EGG_SHINE = np.array([254, 249, 195], dtype=np.uint8)
LEAF_COLOR = np.array([134, 239, 172], dtype=np.uint8)
EYE_WHITE = np.array([248, 250, 252], dtype=np.uint8)
EYE_PUPIL = np.array([15, 23, 42], dtype=np.uint8)


def _draw_circle_np(
    canvas: np.ndarray,
    cy: float,
    cx: float,
    radius: float,
    color: np.ndarray,
) -> None:
    """Draw a filled circle onto an (H, W, 3) uint8 array."""
    h, w, _ = canvas.shape
    y0 = max(0, int(np.floor(cy - radius)))
    y1 = min(h, int(np.ceil(cy + radius)) + 1)
    x0 = max(0, int(np.floor(cx - radius)))
    x1 = min(w, int(np.ceil(cx + radius)) + 1)
    if y0 >= y1 or x0 >= x1:
        return
    yy, xx = np.ogrid[y0:y1, x0:x1]
    mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= radius * radius
    canvas[y0:y1, x0:x1][mask] = color


def render_rgb_array(game: SnakeGame, cell_size: int = 24) -> np.ndarray:
    """Render the current board state to an ``(H*cell_size, W*cell_size, 3)`` uint8 RGB image.

    Pure NumPy implementation: works identically on headless servers with no
    X11/Wayland/SDL display and zero GUI overhead.
    """
    if cell_size < 4:
        raise ValueError(f"cell_size must be >= 4, got {cell_size}.")

    h, w = game.height, game.width
    cs = cell_size
    img = np.empty((h * cs, w * cs, 3), dtype=np.uint8)

    # Checkerboard background
    board_pattern = (np.arange(h)[:, None] + np.arange(w)[None, :]) & 1
    tile_colors = np.where(board_pattern[:, :, None] == 0, BG_EVEN, BG_ODD)
    img[:] = np.repeat(np.repeat(tile_colors, cs, axis=0), cs, axis=1)

    pad = max(1, cs // 8)

    # Draw food (apple with subtle glow, shine, and leaf)
    if game.food is not None:
        fr, fc = game.food
        cy = fr * cs + cs * 0.52
        cx = fc * cs + cs * 0.5
        if cs >= 12:
            _draw_circle_np(img, cy, cx, cs * 0.42, FOOD_GLOW)
        _draw_circle_np(img, cy, cx, cs * 0.34, FOOD_COLOR)
        if cs >= 12:
            _draw_circle_np(img, cy - cs * 0.11, cx - cs * 0.11, max(1.0, cs * 0.08), FOOD_SHINE)
            # Tiny leaf on top
            ly = max(0, int(fr * cs + cs * 0.10))
            lx = min(w * cs - 1, int(fc * cs + cs * 0.52))
            lh = max(1, cs // 7)
            lw = max(1, cs // 6)
            img[ly : ly + lh, lx : lx + lw] = LEAF_COLOR

    # Draw 2x2 golden Big Egg if active
    if game.big_egg is not None and game.big_egg_timer > 0:
        br, bc = game.big_egg
        cy = (br + 1.0) * cs
        cx = (bc + 1.0) * cs
        if cs >= 8:
            _draw_circle_np(img, cy, cx, cs * 0.92, BIG_EGG_GLOW)
        _draw_circle_np(img, cy, cx, cs * 0.78, BIG_EGG_COLOR)
        _draw_circle_np(img, cy - cs * 0.06, cx - cs * 0.06, cs * 0.50, BIG_EGG_INNER)
        if cs >= 10:
            _draw_circle_np(
                img, cy - cs * 0.28, cx - cs * 0.28, max(1.0, cs * 0.16), BIG_EGG_SHINE
            )

    # Draw snake body from tail to head with gradient and seamless bridges
    coords = game.snake
    length = len(coords)
    for idx in range(length - 1, -1, -1):
        r, c = coords[idx]
        if idx == 0:
            color = HEAD_COLOR
        else:
            t = 1.0 if length == 2 else (idx - 1) / float(length - 2)
            color = (
                NECK_COLOR.astype(np.float32) * (1.0 - t)
                + TAIL_COLOR.astype(np.float32) * t
            ).astype(np.uint8)

        y0 = r * cs + pad
        y1 = (r + 1) * cs - pad
        x0 = c * cs + pad
        x1 = (c + 1) * cs - pad
        img[y0:y1, x0:x1] = color

        # Bridge seamlessly to the next segment toward the head
        if idx > 0:
            pr, pc = coords[idx - 1]
            if pr == r and pc == c + 1:
                img[y0:y1, x1 : (c + 1) * cs + pad] = color
            elif pr == r and pc == c - 1:
                img[y0:y1, c * cs - pad : x0] = color
            elif pc == c and pr == r + 1:
                img[y1 : (r + 1) * cs + pad, x0:x1] = color
            elif pc == c and pr == r - 1:
                img[r * cs - pad : y0, x0:x1] = color

    # Draw directional eyes on head when cell_size is large enough
    if cs >= 10 and length > 0:
        hr, hc = coords[0]
        ey0, ex0 = hr * cs, hc * cs
        eye_r = max(1.5, cs * 0.12)
        pupil_r = max(1.0, cs * 0.06)
        d = game.direction
        if d == Direction.RIGHT:
            eyes = [(ey0 + cs * 0.32, ex0 + cs * 0.68), (ey0 + cs * 0.68, ex0 + cs * 0.68)]
            poff = (0.0, cs * 0.04)
        elif d == Direction.LEFT:
            eyes = [(ey0 + cs * 0.32, ex0 + cs * 0.32), (ey0 + cs * 0.68, ex0 + cs * 0.32)]
            poff = (0.0, -cs * 0.04)
        elif d == Direction.UP:
            eyes = [(ey0 + cs * 0.32, ex0 + cs * 0.32), (ey0 + cs * 0.32, ex0 + cs * 0.68)]
            poff = (-cs * 0.04, 0.0)
        else:  # DOWN
            eyes = [(ey0 + cs * 0.68, ex0 + cs * 0.32), (ey0 + cs * 0.68, ex0 + cs * 0.68)]
            poff = (cs * 0.04, 0.0)
        for ey, ex in eyes:
            _draw_circle_np(img, ey, ex, eye_r, EYE_WHITE)
            _draw_circle_np(img, ey + poff[0], ex + poff[1], pupil_r, EYE_PUPIL)

    return img


class PygameRenderer:
    """Polished interactive Pygame renderer with HUD and status overlays."""

    HUD_HEIGHT = 64
    BOARD_MARGIN = 16

    def __init__(
        self,
        width: int,
        height: int,
        cell_size: int = 36,
        title: str = "Sapera — RL-Ready Snake",
    ) -> None:
        if cell_size < 8:
            raise ValueError(f"PygameRenderer cell_size must be >= 8, got {cell_size}.")
        import os

        # Silence ALSA warnings on headless/no-sound-card Linux servers (no audio used)
        os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
        import pygame

        self._pygame = pygame
        self.grid_width = width
        self.grid_height = height
        self.cell_size = cell_size
        self.board_px_w = width * cell_size
        self.board_px_h = height * cell_size
        self.win_w = max(420, self.board_px_w + 2 * self.BOARD_MARGIN)
        self.win_h = self.HUD_HEIGHT + self.board_px_h + 2 * self.BOARD_MARGIN
        self.board_x = (self.win_w - self.board_px_w) // 2
        self.board_y = self.HUD_HEIGHT + self.BOARD_MARGIN

        if not pygame.get_init():
            pygame.init()
        self.screen = pygame.display.set_mode((self.win_w, self.win_h))
        pygame.display.set_caption(title)
        self.clock = pygame.time.Clock()
        self.font_lg = pygame.font.SysFont("dejavusans,arial,sans-serif", 24, bold=True)
        self.font_md = pygame.font.SysFont("dejavusans,arial,sans-serif", 16, bold=True)
        self.font_sm = pygame.font.SysFont("dejavusans,arial,sans-serif", 13)
        self._closed = False

    def draw(
        self,
        game: SnakeGame,
        *,
        best_score: int = 0,
        fps: float = 10.0,
        paused: bool = False,
        pump_events: bool = True,
    ) -> None:
        """Render the full window (HUD + board + optional overlay)."""
        if self._closed:
            return
        pg = self._pygame
        if pump_events:
            pg.event.pump()
        screen = self.screen
        cs = self.cell_size

        # Window background & HUD header
        screen.fill((11, 15, 25))
        pg.draw.rect(screen, (17, 24, 39), (0, 0, self.win_w, self.HUD_HEIGHT))
        pg.draw.line(
            screen,
            (38, 49, 70),
            (0, self.HUD_HEIGHT - 1),
            (self.win_w, self.HUD_HEIGHT - 1),
            2,
        )

        # HUD metrics
        fill_pct = 100.0 * game.length / game.area
        score_surf = self.font_md.render(f"SCORE  {game.score}", True, (248, 250, 252))
        best_surf = self.font_sm.render(f"BEST {best_score}", True, (148, 163, 184))
        len_surf = self.font_sm.render(
            f"LEN {game.length}/{game.area} ({fill_pct:.0f}%)", True, (52, 211, 153)
        )
        if game.big_egg is not None and game.big_egg_timer > 0:
            be_secs = game.big_egg_timer / max(1.0, fps)
            info_surf = self.font_sm.render(
                f"BIG EGG +{game.config.big_egg_points}  {be_secs:.1f}s ({game.big_egg_timer}t)",
                True,
                (250, 204, 21),
            )
        else:
            info_surf = self.font_sm.render(
                f"STEPS {game.steps}  |  {fps:.0f} FPS", True, (148, 163, 184)
            )

        screen.blit(score_surf, (18, 10))
        screen.blit(best_surf, (18, 36))
        screen.blit(len_surf, (self.win_w - len_surf.get_width() - 18, 12))
        screen.blit(info_surf, (self.win_w - info_surf.get_width() - 18, 36))

        # Board frame
        bx, by = self.board_x, self.board_y
        pg.draw.rect(
            screen,
            (45, 58, 82),
            (bx - 3, by - 3, self.board_px_w + 6, self.board_px_h + 6),
            border_radius=8,
        )

        # Checkerboard cells
        for r in range(game.height):
            for c in range(game.width):
                color = (19, 23, 34) if (r + c) % 2 == 0 else (24, 29, 43)
                pg.draw.rect(screen, color, (bx + c * cs, by + r * cs, cs, cs))

        # Apple
        if game.food is not None:
            fr, fc = game.food
            acx = bx + int((fc + 0.5) * cs)
            acy = by + int((fr + 0.54) * cs)
            pg.draw.circle(screen, (95, 28, 48), (acx, acy), int(cs * 0.43))
            pg.draw.circle(screen, (244, 63, 94), (acx, acy), int(cs * 0.34))
            pg.draw.circle(
                screen,
                (254, 205, 211),
                (acx - int(cs * 0.11), acy - int(cs * 0.11)),
                max(2, int(cs * 0.08)),
            )
            pg.draw.ellipse(
                screen,
                (134, 239, 172),
                (acx, by + int(fr * cs + cs * 0.08), max(4, cs // 5), max(3, cs // 7)),
            )

        # 2x2 Golden Big Egg
        if game.big_egg is not None and game.big_egg_timer > 0:
            br, bc = game.big_egg
            ecx = bx + (bc + 1) * cs
            ecy = by + (br + 1) * cs
            pg.draw.circle(screen, (120, 82, 18), (ecx, ecy), int(cs * 0.94))
            pg.draw.circle(screen, (245, 158, 11), (ecx, ecy), int(cs * 0.78))
            pg.draw.circle(
                screen,
                (253, 224, 71),
                (ecx - int(cs * 0.06), ecy - int(cs * 0.06)),
                int(cs * 0.52),
            )
            pg.draw.circle(
                screen,
                (254, 249, 195),
                (ecx - int(cs * 0.28), ecy - int(cs * 0.28)),
                max(3, int(cs * 0.16)),
            )

        # Snake segments (tail -> head)
        coords = game.snake
        length = len(coords)
        pad = max(2, cs // 8)
        radius = max(4, cs // 4)
        for idx in range(length - 1, -1, -1):
            r, c = coords[idx]
            if idx == 0:
                col = (74, 222, 128)
            else:
                t = 1.0 if length == 2 else (idx - 1) / float(length - 2)
                col = (
                    int(52 * (1 - t) + 13 * t),
                    int(211 * (1 - t) + 148 * t),
                    int(153 * (1 - t) + 136 * t),
                )
            rect = pg.Rect(bx + c * cs + pad, by + r * cs + pad, cs - 2 * pad, cs - 2 * pad)
            pg.draw.rect(screen, col, rect, border_radius=radius)

            # Bridge seamlessly center-to-center to previous segment (closer to head)
            if idx > 0:
                pr, pc = coords[idx - 1]
                if pr == r and abs(pc - c) == 1:
                    x_min = min(c, pc) * cs + cs // 2
                    pg.draw.rect(
                        screen,
                        col,
                        (bx + x_min, by + r * cs + pad, cs, cs - 2 * pad),
                    )
                elif pc == c and abs(pr - r) == 1:
                    y_min = min(r, pr) * cs + cs // 2
                    pg.draw.rect(
                        screen,
                        col,
                        (bx + c * cs + pad, by + y_min, cs - 2 * pad, cs),
                    )

        # Directional eyes on head
        if length > 0:
            hr, hc = coords[0]
            hx, hy = bx + hc * cs, by + hr * cs
            eye_r = max(3, int(cs * 0.12))
            pupil_r = max(2, int(cs * 0.06))
            d = game.direction
            if d == Direction.RIGHT:
                eyes = [(hx + int(cs * 0.68), hy + int(cs * 0.32)), (hx + int(cs * 0.68), hy + int(cs * 0.68))]
                poff = (max(1, cs // 24), 0)
            elif d == Direction.LEFT:
                eyes = [(hx + int(cs * 0.32), hy + int(cs * 0.32)), (hx + int(cs * 0.32), hy + int(cs * 0.68))]
                poff = (-max(1, cs // 24), 0)
            elif d == Direction.UP:
                eyes = [(hx + int(cs * 0.32), hy + int(cs * 0.32)), (hx + int(cs * 0.68), hy + int(cs * 0.32))]
                poff = (0, -max(1, cs // 24))
            else:
                eyes = [(hx + int(cs * 0.32), hy + int(cs * 0.68)), (hx + int(cs * 0.68), hy + int(cs * 0.68))]
                poff = (0, max(1, cs // 24))
            for ex, ey in eyes:
                pg.draw.circle(screen, (248, 250, 252), (ex, ey), eye_r)
                pg.draw.circle(screen, (15, 23, 42), (ex + poff[0], ey + poff[1]), pupil_r)

        # Overlays (Victory / Game Over / Paused)
        if game.won:
            self._draw_overlay("VICTORY!", "Board 100% filled — Press R to play again", (74, 222, 128))
        elif game.done:
            reason_label = {
                DeathReason.WALL: "Hit the wall",
                DeathReason.SELF: "Collided with body",
                DeathReason.STARVATION: "Starvation limit reached",
                DeathReason.MAX_STEPS: "Episode step limit reached",
            }.get(game.death_reason, "Episode finished")
            self._draw_overlay("GAME OVER", f"{reason_label} — Press R to restart", (244, 63, 94))
        elif paused:
            self._draw_overlay("PAUSED", "Press SPACE to resume  |  R to restart", (250, 204, 21))

        pg.display.flip()

    def _draw_overlay(self, title: str, subtitle: str, accent: tuple[int, int, int]) -> None:
        pg = self._pygame
        overlay = pg.Surface((self.board_px_w, self.board_px_h), pg.SRCALPHA)
        overlay.fill((11, 15, 25, 175))
        self.screen.blit(overlay, (self.board_x, self.board_y))

        t_surf = self.font_lg.render(title, True, accent)
        s_surf = self.font_sm.render(subtitle, True, (226, 232, 240))
        cx = self.board_x + self.board_px_w // 2
        cy = self.board_y + self.board_px_h // 2
        self.screen.blit(t_surf, (cx - t_surf.get_width() // 2, cy - 26))
        self.screen.blit(s_surf, (cx - s_surf.get_width() // 2, cy + 10))

    def tick(self, fps: float) -> None:
        if not self._closed:
            self.clock.tick(fps)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._pygame.display.quit()
