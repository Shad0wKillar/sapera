"""High-resolution 24-bit TrueColor half-block Terminal UI (TUI) for Sapera Snake.

Renders a true pixel canvas directly in the terminal using Unicode upper half-blocks
(``▀``) so every character cell displays 2 vertically stacked square pixels:
  - Auto-scales pixel resolution (6px / 4px / 2px per board cell) to fit the terminal
  - Smoothly bridged, 3D-shaded gradient snake with expressive directional eyes
  - Animated pulsing apple glow + specular shine + leaf
  - Expanding golden sparkle burst animation on every apple eaten
  - Neon-framed HUD with board-fill progress bar, keycap legend, and modal overlays
"""

from __future__ import annotations

import math
import os
import select
import shutil
import sys
import termios
import time
import tty
from dataclasses import dataclass

import numpy as np

from sapera.core import SnakeGame
from sapera.types import DeathReason, Direction, GameConfig

# ANSI terminal control sequences
RESET = "\x1b[0m"
BOLD = "\x1b[1m"
HIDE_CURSOR = "\x1b[?25l"
SHOW_CURSOR = "\x1b[?25h"
ALT_SCREEN_ON = "\x1b[?1049h"
ALT_SCREEN_OFF = "\x1b[?1049l"
HOME = "\x1b[H"
CLEAR_BELOW = "\x1b[J"

# Palette (RGB)
_BG_EVEN = np.array([15, 20, 32], dtype=np.float32)
_BG_ODD = np.array([21, 28, 44], dtype=np.float32)
_HEAD_COL = np.array([74, 222, 128], dtype=np.float32)
_HEAD_HI = np.array([187, 247, 208], dtype=np.float32)
_NECK_COL = np.array([45, 212, 191], dtype=np.float32)
_TAIL_COL = np.array([14, 116, 144], dtype=np.float32)
_FOOD_CORE = np.array([244, 63, 94], dtype=np.float32)
_FOOD_GLOW = np.array([251, 113, 133], dtype=np.float32)
_FOOD_SHINE = np.array([255, 228, 230], dtype=np.float32)
_LEAF_COL = np.array([134, 239, 172], dtype=np.float32)
_EYE_WHITE = np.array([248, 250, 252], dtype=np.float32)
_EYE_PUPIL = np.array([15, 23, 42], dtype=np.float32)
_SPARK_GOLD = np.array([253, 224, 71], dtype=np.float32)
_SPARK_MINT = np.array([110, 231, 183], dtype=np.float32)
_BIG_EGG_GLOW = np.array([251, 191, 36], dtype=np.float32)
_BIG_EGG_CORE = np.array([245, 158, 11], dtype=np.float32)
_BIG_EGG_INNER = np.array([253, 224, 71], dtype=np.float32)
_BIG_EGG_SHINE = np.array([254, 249, 195], dtype=np.float32)


@dataclass
class BurstEffect:
    """Short-lived sparkle ring played at an eaten egg's board coordinate."""

    row: float
    col: float
    started_at: float
    duration: float = 0.36
    scale: float = 1.0


def _fg(r: int, g: int, b: int) -> str:
    return f"\x1b[38;2;{r};{g};{b}m"


def _bg(r: int, g: int, b: int) -> str:
    return f"\x1b[48;2;{r};{g};{b}m"


def choose_cell_pixels(
    board_width: int,
    board_height: int,
    term_cols: int,
    term_rows: int,
) -> int:
    """Select the crispest even pixel-per-cell size (6, 4, or 2) that fits the terminal."""
    for cs in (6, 4, 2):
        canvas_cols = board_width * cs
        canvas_rows = board_height * (cs // 2)
        if canvas_cols + 6 <= term_cols and canvas_rows + 9 <= term_rows:
            return cs
    return 2


def _blend_circle(
    canvas: np.ndarray,
    cy: float,
    cx: float,
    radius: float,
    color: np.ndarray,
    alpha: float = 1.0,
) -> None:
    h, w, _ = canvas.shape
    y0 = max(0, int(math.floor(cy - radius)))
    y1 = min(h, int(math.ceil(cy + radius)) + 1)
    x0 = max(0, int(math.floor(cx - radius)))
    x1 = min(w, int(math.ceil(cx + radius)) + 1)
    if y0 >= y1 or x0 >= x1:
        return
    yy, xx = np.ogrid[y0:y1, x0:x1]
    dist2 = (yy - cy) ** 2 + (xx - cx) ** 2
    mask = dist2 <= radius * radius
    if not mask.any():
        return
    region = canvas[y0:y1, x0:x1]
    if alpha >= 0.999:
        region[mask] = color
    else:
        region[mask] = region[mask] * (1.0 - alpha) + color * alpha


def render_tui_canvas(
    game: SnakeGame,
    *,
    cell_px: int = 4,
    phase: float = 0.0,
    bursts: list[BurstEffect] | None = None,
    now: float = 0.0,
) -> np.ndarray:
    """Render an animated RGB pixel canvas of shape ``(H*cell_px, W*cell_px, 3)`` uint8."""
    h, w = game.height, game.width
    cs = cell_px
    px_h, px_w = h * cs, w * cs

    # Subtle checkerboard with gentle radial vignette for arcade depth
    pattern = (np.arange(h)[:, None] + np.arange(w)[None, :]) & 1
    tiles = np.where(pattern[:, :, None] == 0, _BG_EVEN, _BG_ODD)
    canvas = np.repeat(np.repeat(tiles, cs, axis=0), cs, axis=1).astype(np.float32)

    # Pulsing apple with soft halo, specular highlight, and leaf
    if game.food is not None:
        fr, fc = game.food
        cy = fr * cs + cs * 0.52
        cx = fc * cs + cs * 0.50
        pulse = 0.5 + 0.5 * math.sin(phase * 5.0)
        if cs >= 4:
            glow_r = cs * (0.48 + 0.14 * pulse)
            _blend_circle(canvas, cy, cx, glow_r, _FOOD_GLOW, alpha=0.26 + 0.14 * pulse)
            _blend_circle(canvas, cy, cx, cs * 0.36, _FOOD_CORE, alpha=1.0)
            # Specular highlight & leaf
            hy = max(0, min(px_h - 1, int(round(cy - cs * 0.16))))
            hx = max(0, min(px_w - 1, int(round(cx - cs * 0.16))))
            canvas[hy, hx] = _FOOD_SHINE
            ly = max(0, min(px_h - 1, int(fr * cs)))
            lx = max(0, min(px_w - 1, int(fc * cs + cs // 2)))
            canvas[ly, lx] = _LEAF_COL
        else:
            canvas[fr * cs : (fr + 1) * cs, fc * cs : (fc + 1) * cs] = _FOOD_CORE

    # Gleaming 2x2 timed Big Egg (golden pulsing oval with urgent flicker near expiry)
    if game.big_egg is not None and game.big_egg_timer > 0:
        br, bc = game.big_egg
        cy = (br + 1.0) * cs
        cx = (bc + 1.0) * cs
        timer_ratio = game.big_egg_timer / float(game.config.big_egg_duration_steps)
        pulse_speed = 14.0 if timer_ratio < 0.3 else 6.0
        pulse = 0.5 + 0.5 * math.sin(phase * pulse_speed)
        if cs >= 4:
            _blend_circle(
                canvas,
                cy,
                cx,
                cs * (0.98 + 0.12 * pulse),
                _BIG_EGG_GLOW,
                alpha=0.28 + 0.16 * pulse,
            )
            _blend_circle(canvas, cy, cx, cs * 0.80, _BIG_EGG_CORE, alpha=1.0)
            _blend_circle(canvas, cy - cs * 0.08, cx - cs * 0.08, cs * 0.52, _BIG_EGG_INNER, alpha=0.9)
            _blend_circle(canvas, cy - cs * 0.30, cx - cs * 0.28, max(1.0, cs * 0.18), _BIG_EGG_SHINE, alpha=1.0)
        else:
            canvas[br * cs : (br + 2) * cs, bc * cs : (bc + 2) * cs] = _BIG_EGG_INNER

    # Connected, gradient-shaded snake (tail -> head)
    coords = game.snake
    length = len(coords)
    pad = 1 if cs >= 6 else 0
    for idx in range(length - 1, -1, -1):
        r, c = coords[idx]
        if idx == 0:
            col = _HEAD_COL
        else:
            t = 1.0 if length == 2 else (idx - 1) / float(length - 2)
            col = _NECK_COL * (1.0 - t) + _TAIL_COL * t

        # Subtle taper on the very tip of the tail when cs >= 6
        seg_pad = pad + (1 if (idx == length - 1 and length >= 3 and cs >= 6) else 0)
        y0 = r * cs + seg_pad
        y1 = (r + 1) * cs - seg_pad
        x0 = c * cs + seg_pad
        x1 = (c + 1) * cs - seg_pad
        canvas[y0:y1, x0:x1] = col

        # 3D inner spine highlight
        if cs >= 4 and idx > 0 and idx < length - 1:
            hy0 = r * cs + cs // 2 - (1 if cs >= 6 else 0)
            hx0 = c * cs + cs // 2 - (1 if cs >= 6 else 0)
            canvas[hy0 : hy0 + 1, hx0 : hx0 + 1] = np.minimum(255.0, col + 28.0)

        # Seamless bridge to the next segment closer to head
        if idx > 0 and seg_pad > 0:
            pr, pc = coords[idx - 1]
            by0 = r * cs + pad
            by1 = (r + 1) * cs - pad
            bx0 = c * cs + pad
            bx1 = (c + 1) * cs - pad
            if pr == r and pc == c + 1:
                canvas[by0:by1, bx1 : (c + 1) * cs + pad] = col
            elif pr == r and pc == c - 1:
                canvas[by0:by1, c * cs - pad : bx0] = col
            elif pc == c and pr == r + 1:
                canvas[by1 : (r + 1) * cs + pad, bx0:bx1] = col
            elif pc == c and pr == r - 1:
                canvas[r * cs - pad : by0, bx0:bx1] = col

    # Expressive directional eyes on head
    if length > 0:
        hr, hc = coords[0]
        ry, rx = hr * cs, hc * cs
        d = game.direction
        if cs >= 6:
            # Round head corners slightly by clipping outer corner pixels back to bg
            tile_bg = _BG_EVEN if (hr + hc) % 2 == 0 else _BG_ODD
            if d == Direction.RIGHT:
                canvas[ry + pad, rx + cs - pad - 1] = tile_bg
                canvas[ry + cs - pad - 1, rx + cs - pad - 1] = tile_bg
                eyes = [(ry + 2, rx + 3), (ry + 3, rx + 3)]
                pupils = [(ry + 2, rx + 4), (ry + 3, rx + 4)]
            elif d == Direction.LEFT:
                canvas[ry + pad, rx + pad] = tile_bg
                canvas[ry + cs - pad - 1, rx + pad] = tile_bg
                eyes = [(ry + 2, rx + 2), (ry + 3, rx + 2)]
                pupils = [(ry + 2, rx + 1), (ry + 3, rx + 1)]
            elif d == Direction.UP:
                canvas[ry + pad, rx + pad] = tile_bg
                canvas[ry + pad, rx + cs - pad - 1] = tile_bg
                eyes = [(ry + 2, rx + 2), (ry + 2, rx + 3)]
                pupils = [(ry + 1, rx + 2), (ry + 1, rx + 3)]
            else:
                canvas[ry + cs - pad - 1, rx + pad] = tile_bg
                canvas[ry + cs - pad - 1, rx + cs - pad - 1] = tile_bg
                eyes = [(ry + 3, rx + 2), (ry + 3, rx + 3)]
                pupils = [(ry + 4, rx + 2), (ry + 4, rx + 3)]
            for ey, ex in eyes:
                canvas[ey, ex] = _EYE_WHITE
            for py, px in pupils:
                canvas[py, px] = _EYE_PUPIL
        elif cs == 4:
            # Crisp 1-px eyes + highlight nose on 4x4 head
            if d == Direction.RIGHT:
                canvas[ry + 1, rx + 2] = _EYE_WHITE
                canvas[ry + 2, rx + 2] = _EYE_WHITE
                canvas[ry + 1, rx + 3] = _EYE_PUPIL
                canvas[ry + 2, rx + 3] = _EYE_PUPIL
                canvas[ry + 1 : ry + 3, rx + 1] = _HEAD_HI
            elif d == Direction.LEFT:
                canvas[ry + 1, rx + 1] = _EYE_WHITE
                canvas[ry + 2, rx + 1] = _EYE_WHITE
                canvas[ry + 1, rx + 0] = _EYE_PUPIL
                canvas[ry + 2, rx + 0] = _EYE_PUPIL
                canvas[ry + 1 : ry + 3, rx + 2] = _HEAD_HI
            elif d == Direction.UP:
                canvas[ry + 1, rx + 1] = _EYE_WHITE
                canvas[ry + 1, rx + 2] = _EYE_WHITE
                canvas[ry + 0, rx + 1] = _EYE_PUPIL
                canvas[ry + 0, rx + 2] = _EYE_PUPIL
                canvas[ry + 2, rx + 1 : rx + 3] = _HEAD_HI
            else:
                canvas[ry + 2, rx + 1] = _EYE_WHITE
                canvas[ry + 2, rx + 2] = _EYE_WHITE
                canvas[ry + 3, rx + 1] = _EYE_PUPIL
                canvas[ry + 3, rx + 2] = _EYE_PUPIL
                canvas[ry + 1, rx + 1 : rx + 3] = _HEAD_HI
        else:
            # 2x2 micro head highlight
            canvas[ry, rx] = _HEAD_HI

    # Expanding sparkle ring bursts when apples are eaten
    if bursts:
        for b in bursts:
            progress = (now - b.started_at) / max(1e-3, b.duration)
            if 0.0 <= progress < 1.0:
                cy = b.row * cs + cs * 0.5
                cx = b.col * cs + cs * 0.5
                r_px = cs * (0.35 + 0.95 * progress) * b.scale
                fade = 1.0 - progress
                sparks = 12 if b.scale > 1.2 else 8
                for k in range(sparks):
                    ang = k * (2.0 * math.pi / sparks) + progress * 0.8
                    sy = int(round(cy + math.sin(ang) * r_px))
                    sx = int(round(cx + math.cos(ang) * r_px))
                    if 0 <= sy < px_h and 0 <= sx < px_w:
                        scol = _SPARK_GOLD if (k & 1) == 0 else _SPARK_MINT
                        canvas[sy, sx] = canvas[sy, sx] * (1.0 - fade) + scol * fade

    return np.clip(canvas, 0, 255).astype(np.uint8)


def _encode_halfblock_rows(canvas: np.ndarray) -> list[str]:
    """Encode an ``(2*R, C, 3)`` uint8 image into ``R`` ANSI ``▀`` strings (run-length optimized)."""
    h, w, _ = canvas.shape
    rows: list[str] = []
    for y in range(0, h, 2):
        top = canvas[y]
        bot = canvas[y + 1] if y + 1 < h else top
        parts: list[str] = []
        last_pair: tuple[int, int, int, int, int, int] | None = None
        for x in range(w):
            tr, tg, tb = int(top[x, 0]), int(top[x, 1]), int(top[x, 2])
            br, bg_c, bb = int(bot[x, 0]), int(bot[x, 1]), int(bot[x, 2])
            pair = (tr, tg, tb, br, bg_c, bb)
            if pair != last_pair:
                parts.append(f"\x1b[38;2;{tr};{tg};{tb};48;2;{br};{bg_c};{bb}m")
                last_pair = pair
            parts.append("▀")
        parts.append(RESET)
        rows.append("".join(parts))
    return rows


def _overlay_modal_box(
    board_rows: list[str],
    canvas_cols: int,
    *,
    title: str,
    subtitle: str,
    accent_rgb: tuple[int, int, int],
) -> list[str]:
    """Composite a crisp framed modal banner centered over the half-block board."""
    box_inner = min(canvas_cols - 4, max(len(title) + 4, len(subtitle) + 4, 24))
    if box_inner < 16 or len(board_rows) < 7:
        return board_rows

    t_pad = title[:box_inner].center(box_inner)
    s_pad = subtitle[:box_inner].center(box_inner)
    ac = _fg(*accent_rgb)
    bg_m = _bg(12, 18, 30)
    txt = _fg(226, 232, 240)

    modal_lines = [
        f"{bg_m}{ac}╭{'─' * box_inner}╮{RESET}",
        f"{bg_m}{ac}│{BOLD}{t_pad}{RESET}{bg_m}{ac}│{RESET}",
        f"{bg_m}{ac}│{txt}{s_pad}{ac}│{RESET}",
        f"{bg_m}{ac}╰{'─' * box_inner}╯{RESET}",
    ]

    mid = len(board_rows) // 2 - 2
    left_pad = (canvas_cols - (box_inner + 2)) // 2
    right_pad = canvas_cols - (box_inner + 2) - left_pad
    dim_fill_l = f"{_bg(10, 14, 24)}{' ' * left_pad}{RESET}"
    dim_fill_r = f"{_bg(10, 14, 24)}{' ' * right_pad}{RESET}"

    out = list(board_rows)
    for offset, mline in enumerate(modal_lines):
        row_idx = mid + offset
        if 0 <= row_idx < len(out):
            out[row_idx] = dim_fill_l + mline + dim_fill_r
    return out


def render_tui_frame(
    game: SnakeGame,
    *,
    best_score: int = 0,
    fps: float = 10.0,
    paused: bool = False,
    cell_px: int | None = None,
    phase: float = 0.0,
    bursts: list[BurstEffect] | None = None,
    now: float = 0.0,
    term_size: tuple[int, int] | None = None,
) -> str:
    """Render a complete, flicker-free HD half-block TrueColor terminal frame."""
    if term_size is None:
        ts = shutil.get_terminal_size((88, 34))
        term_cols, term_rows = ts.columns, ts.lines
    else:
        term_cols, term_rows = term_size

    cs = (
        cell_px
        if cell_px is not None
        else choose_cell_pixels(game.width, game.height, term_cols, term_rows)
    )
    canvas = render_tui_canvas(game, cell_px=cs, phase=phase, bursts=bursts, now=now)
    canvas_cols = game.width * cs
    board_rows = _encode_halfblock_rows(canvas)

    # Modal overlay when paused / game over / victory
    if game.won:
        board_rows = _overlay_modal_box(
            board_rows,
            canvas_cols,
            title="★  VICTORY! 100% FILLED  ★",
            subtitle="Press R to play again  •  Q to quit",
            accent_rgb=(74, 222, 128),
        )
    elif game.done:
        reason_text = {
            DeathReason.WALL: "Hit the wall",
            DeathReason.SELF: "Collided with body",
            DeathReason.STARVATION: "Starvation limit",
            DeathReason.MAX_STEPS: "Step limit reached",
        }.get(game.death_reason, "Episode ended")
        board_rows = _overlay_modal_box(
            board_rows,
            canvas_cols,
            title="GAME OVER",
            subtitle=f"{reason_text} • Press R to restart",
            accent_rgb=(244, 63, 94),
        )
    elif paused:
        board_rows = _overlay_modal_box(
            board_rows,
            canvas_cols,
            title="PAUSED",
            subtitle="SPACE resume • R restart • Q quit",
            accent_rgb=(250, 204, 21),
        )

    # Palette shortcuts for HUD chrome
    frame_c = _fg(56, 189, 248) if not game.done else (
        _fg(74, 222, 128) if game.won else _fg(244, 63, 94)
    )
    dim = _fg(148, 163, 184)
    bright = _fg(248, 250, 252)
    green = _fg(74, 222, 128)
    teal = _fg(45, 212, 191)
    amber = _fg(250, 204, 21)
    hud_bg = _bg(14, 20, 33)
    key_bg = _bg(30, 41, 59)

    inner_w = max(canvas_cols, 44)
    pad_l = (inner_w - canvas_cols) // 2
    pad_r = inner_w - canvas_cols - pad_l
    margin = " " * max(1, (term_cols - (inner_w + 2)) // 2)

    # Fill progress bar
    fill_ratio = game.length / float(game.area)
    bar_w = max(10, min(22, inner_w - 30))
    filled = int(round(fill_ratio * bar_w))
    bar_str = (
        f"{green}{'━' * filled}{_fg(51, 65, 85)}{'━' * (bar_w - filled)}"
    )

    lines: list[str] = []
    # Top neon cabinet border
    lines.append(f"{margin}{frame_c}╭{'─' * inner_w}╮{RESET}")

    # HUD Row 1: Brand + Score + Best + Speed
    left_h1 = f" ◆ SAPERA"
    mid_h1 = f"SCORE {game.score:<3}  BEST {best_score:<3}"
    right_h1 = f"{fps:.0f} FPS "
    gap1 = max(1, inner_w - len(left_h1) - len(mid_h1) - len(right_h1))
    g1_a = gap1 // 2
    g1_b = gap1 - g1_a
    lines.append(
        f"{margin}{frame_c}│{hud_bg}{BOLD}{green}{left_h1}{RESET}{hud_bg}"
        f"{' ' * g1_a}{BOLD}{bright}SCORE {amber}{game.score:<3}{bright}  "
        f"{dim}BEST {bright}{best_score:<3}{' ' * g1_b}{teal}{right_h1}"
        f"{RESET}{frame_c}│{RESET}"
    )

    # HUD Row 2: Fill progress bar (or urgent Big Egg countdown bar!) + Length + Steps
    if game.big_egg is not None and game.big_egg_timer > 0:
        be_ratio = min(1.0, game.big_egg_timer / float(game.config.big_egg_duration_steps))
        be_secs = game.big_egg_timer / max(1.0, fps)
        be_lbl = f" ★ BIG EGG +{game.config.big_egg_points}"
        be_time = f" {be_secs:.1f}s ({game.big_egg_timer}t) "
        be_bar_w = max(8, min(20, inner_w - len(be_lbl) - len(be_time) - 2))
        be_filled = int(round(be_ratio * be_bar_w))
        be_col = _fg(244, 63, 94) if be_ratio < 0.3 else amber
        be_bar = f"{be_col}{'━' * be_filled}{_fg(51, 65, 85)}{'━' * (be_bar_w - be_filled)}"
        gap2 = max(1, inner_w - len(be_lbl) - be_bar_w - 2 - len(be_time))
        lines.append(
            f"{margin}{frame_c}│{hud_bg}{BOLD}{amber}{be_lbl}{RESET}{hud_bg}  {be_bar}"
            f"{' ' * gap2}{be_col}{be_time}{RESET}{frame_c}│{RESET}"
        )
    else:
        len_txt = f" LEN {game.length}/{game.area} ({fill_ratio * 100:.0f}%)"
        steps_txt = f"STEPS {game.steps} "
        gap2 = max(1, inner_w - len(len_txt) - bar_w - 2 - len(steps_txt))
        lines.append(
            f"{margin}{frame_c}│{hud_bg}{teal}{len_txt}  {bar_str}"
            f"{' ' * gap2}{dim}{steps_txt}{RESET}{frame_c}│{RESET}"
        )

    # Divider between HUD and HD playfield
    lines.append(f"{margin}{frame_c}├{'─' * inner_w}┤{RESET}")

    # HD Half-Block Playfield Rows
    bpad_l = f"{hud_bg}{' ' * pad_l}{RESET}" if pad_l > 0 else ""
    bpad_r = f"{hud_bg}{' ' * pad_r}{RESET}" if pad_r > 0 else ""
    for row_str in board_rows:
        lines.append(f"{margin}{frame_c}│{RESET}{bpad_l}{row_str}{bpad_r}{frame_c}│{RESET}")

    # Footer controls with keycap badges
    lines.append(f"{margin}{frame_c}├{'─' * inner_w}┤{RESET}")
    footer_plain = " [↑↓←→/WASD] Steer  [SPACE] Pause  [R] Reset  [±] Speed  [Q] Quit "
    if len(footer_plain) <= inner_w:
        fpad = inner_w - len(footer_plain)
        fl = fpad // 2
        fr = fpad - fl
        footer_styled = (
            f"{hud_bg}{' ' * fl} "
            f"{key_bg}{bright}[↑↓←→/WASD]{hud_bg}{dim} Steer  "
            f"{key_bg}{bright}[SPACE]{hud_bg}{dim} Pause  "
            f"{key_bg}{bright}[R]{hud_bg}{dim} Reset  "
            f"{key_bg}{bright}[±]{hud_bg}{dim} Speed  "
            f"{key_bg}{bright}[Q]{hud_bg}{dim} Quit "
            f"{' ' * fr}{RESET}"
        )
    else:
        compact = " WASD/Arrows • SPACE • R • ± • Q "
        compact_fit = compact[:inner_w].center(inner_w)
        footer_styled = f"{hud_bg}{dim}{compact_fit}{RESET}"

    lines.append(f"{margin}{frame_c}│{footer_styled}{frame_c}│{RESET}")
    lines.append(f"{margin}{frame_c}╰{'─' * inner_w}╯{RESET}")

    return HOME + "\r\n".join(line + "\x1b[K" for line in lines) + "\r\n" + CLEAR_BELOW


def parse_key_bytes(data: bytes) -> list[str]:
    """Decode raw stdin bytes into normalized key tokens."""
    tokens: list[str] = []
    i = 0
    n = len(data)
    while i < n:
        b = data[i]
        if b == 0x03:  # Ctrl+C
            tokens.append("QUIT")
            i += 1
        elif b == 0x1B:  # ESC or CSI arrow sequence
            if i + 2 < n and data[i + 1] in (ord("["), ord("O")):
                code = chr(data[i + 2])
                arrow_map = {"A": "UP", "B": "DOWN", "C": "RIGHT", "D": "LEFT"}
                if code in arrow_map:
                    tokens.append(arrow_map[code])
                i += 3
            else:
                tokens.append("QUIT")
                i += 1
        else:
            ch = chr(b)
            if ch in ("w", "W"):
                tokens.append("UP")
            elif ch in ("d", "D"):
                tokens.append("RIGHT")
            elif ch in ("s", "S"):
                tokens.append("DOWN")
            elif ch in ("a", "A"):
                tokens.append("LEFT")
            elif ch == " ":
                tokens.append("PAUSE")
            elif ch in ("r", "R"):
                tokens.append("RESTART")
            elif ch in ("+", "="):
                tokens.append("FASTER")
            elif ch in ("-", "_"):
                tokens.append("SLOWER")
            elif ch in ("q", "Q"):
                tokens.append("QUIT")
            i += 1
    return tokens


def run_tui(
    *,
    width: int = 12,
    height: int = 12,
    fps: float = 10.0,
    seed: int | None = None,
    symmetry: int = 0,
    starvation_limit: bool = False,
) -> None:
    """Run the interactive HD Half-Block TrueColor Terminal Snake game."""
    from sapera.play import InputBuffer

    if not sys.stdin.isatty():
        raise RuntimeError(
            "TUI mode requires an interactive TTY. Use `--ui web` for browser play."
        )

    config = GameConfig(
        width=width,
        height=height,
        initial_length=min(3, width),
        symmetry=symmetry,
        action_mode="absolute",
        reverse_action_policy="ignore",
        max_steps_without_food="auto" if starvation_limit else None,
    )
    game = SnakeGame(config=config, seed=seed)
    buf = InputBuffer(max_len=2)

    token_to_dir = {
        "UP": Direction.UP,
        "RIGHT": Direction.RIGHT,
        "DOWN": Direction.DOWN,
        "LEFT": Direction.LEFT,
    }

    best_score = 0
    paused = False
    running = True
    current_fps = max(2.0, min(30.0, fps))
    bursts: list[BurstEffect] = []

    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)

    try:
        tty.setraw(fd)
        sys.stdout.write(ALT_SCREEN_ON + HIDE_CURSOR)
        t0 = time.monotonic()
        next_tick = t0 + (1.0 / current_fps)
        next_render = t0
        render_interval = 1.0 / 24.0  # smooth 24 FPS visual animations (glow & sparkles)

        sys.stdout.write(
            render_tui_frame(
                game,
                best_score=best_score,
                fps=current_fps,
                paused=paused,
                phase=0.0,
                bursts=bursts,
                now=t0,
            )
        )
        sys.stdout.flush()

        while running:
            now = time.monotonic()
            next_wakeup = min(next_tick, next_render)
            timeout = max(0.004, min(0.04, next_wakeup - now))
            rlist, _, _ = select.select([fd], [], [], timeout)

            dirty = False
            if rlist:
                raw = os.read(fd, 64)
                for tok in parse_key_bytes(raw):
                    if tok == "QUIT":
                        running = False
                        break
                    elif tok == "PAUSE" and not game.done:
                        paused = not paused
                        dirty = True
                    elif tok == "RESTART":
                        game.reset()
                        buf.clear()
                        bursts.clear()
                        paused = False
                        next_tick = time.monotonic() + (1.0 / current_fps)
                        dirty = True
                    elif tok == "FASTER":
                        current_fps = min(30.0, current_fps + 2.0)
                        dirty = True
                    elif tok == "SLOWER":
                        current_fps = max(2.0, current_fps - 2.0)
                        dirty = True
                    elif tok in token_to_dir and not paused and not game.done:
                        buf.push(token_to_dir[tok], game.direction, game.length)

            if not running:
                break

            now = time.monotonic()
            if not paused and not game.done and now >= next_tick:
                prev_be = game.big_egg
                action = buf.pop_action(game.direction, game.length)
                res = game.step(int(action))
                if res.ate_food:
                    hr, hc = game.head
                    bursts.append(BurstEffect(row=float(hr), col=float(hc), started_at=now))
                if res.ate_big_egg and prev_be is not None:
                    bursts.append(
                        BurstEffect(
                            row=prev_be[0] + 0.5,
                            col=prev_be[1] + 0.5,
                            started_at=now,
                            duration=0.48,
                            scale=1.65,
                        )
                    )
                if res.score > best_score:
                    best_score = res.score
                next_tick = now + (1.0 / current_fps)
                dirty = True
            elif paused or game.done:
                next_tick = now + (1.0 / current_fps)

            # Expire finished burst animations
            if bursts:
                bursts = [b for b in bursts if (now - b.started_at) < b.duration]

            if dirty or now >= next_render:
                next_render = now + render_interval
                sys.stdout.write(
                    render_tui_frame(
                        game,
                        best_score=best_score,
                        fps=current_fps,
                        paused=paused,
                        phase=now - t0,
                        bursts=bursts,
                        now=now,
                    )
                )
                sys.stdout.flush()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
        sys.stdout.write(SHOW_CURSOR + ALT_SCREEN_OFF + RESET)
        sys.stdout.flush()
