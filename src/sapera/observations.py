"""Observation builders and Gymnasium space factories for Sapera Snake."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from gymnasium import spaces

from sapera.render import render_rgb_array
from sapera.types import DIR_DELTAS, Direction, GameConfig, ObsMode

if TYPE_CHECKING:
    from sapera.core import SnakeGame

FEATURE_DIM = 28
GRID_CHANNELS = 5


def build_observation_space(
    config: GameConfig,
    obs_mode: ObsMode,
    *,
    rgb_cell_size: int = 16,
) -> spaces.Space[Any]:
    """Construct the exact Gymnasium observation space for ``obs_mode``."""
    if obs_mode == "grid":
        return spaces.Box(
            low=0.0,
            high=1.0,
            shape=(GRID_CHANNELS, config.height, config.width),
            dtype=np.float32,
        )
    if obs_mode == "features":
        return spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(FEATURE_DIM,),
            dtype=np.float32,
        )
    if obs_mode == "rgb":
        if rgb_cell_size < 4:
            raise ValueError(f"rgb_cell_size must be >= 4, got {rgb_cell_size}.")
        return spaces.Box(
            low=0,
            high=255,
            shape=(config.height * rgb_cell_size, config.width * rgb_cell_size, 3),
            dtype=np.uint8,
        )
    if obs_mode == "dict":
        return spaces.Dict(
            {
                "grid": build_observation_space(config, "grid"),
                "features": build_observation_space(config, "features"),
                "action_mask": spaces.Box(
                    low=0,
                    high=1,
                    shape=(config.num_actions,),
                    dtype=np.int8,
                ),
            }
        )
    raise ValueError(f"Unsupported obs_mode: {obs_mode!r}.")


def encode_grid(game: SnakeGame) -> np.ndarray:
    """Encode the board as a ``(5, H, W)`` float32 tensor in ``[0.0, 1.0]``.

    Channels:
      - 0: Head (1.0 at head)
      - 1: Body order gradient (1.0 at head linearly down to 1/L at tail)
      - 2: Tail (1.0 at tail tip)
      - 3: Normal egg (1.0 at food, all zeros if won / no food)
      - 4: 2x2 Big egg (remaining timer fraction ``timer / duration`` in (0, 1]
           on all 4 cells of the active big egg, 0.0 elsewhere)
    """
    h, w = game.height, game.width
    grid = np.zeros((GRID_CHANNELS, h, w), dtype=np.float32)

    cells = game.snake_cells
    length = len(cells)
    if length > 0:
        hr, hc = divmod(cells[0], w)
        grid[0, hr, hc] = 1.0

        inv_len = 1.0 / float(length)
        for idx, cell in enumerate(cells):
            r, c = divmod(cell, w)
            grid[1, r, c] = (length - idx) * inv_len

        tr, tc = divmod(cells[-1], w)
        grid[2, tr, tc] = 1.0

    if game.food_cell is not None:
        fr, fc = divmod(game.food_cell, w)
        grid[3, fr, fc] = 1.0

    if game.big_egg is not None and game.big_egg_timer > 0:
        br, bc = game.big_egg
        timer_val = min(1.0, game.big_egg_timer / float(game.config.big_egg_duration_steps))
        grid[4, br : br + 2, bc : bc + 2] = timer_val

    return grid


def _cardinal_clearance(game: SnakeGame, direction: Direction) -> float:
    """Normalized free-step distance in ``direction`` in ``[0.0, 1.0]``."""
    h, w = game.height, game.width
    hr, hc = game.head
    dr, dc = DIR_DELTAS[direction]
    max_span = (h - 1) if dr != 0 else (w - 1)
    if max_span <= 0:
        return 0.0

    if game.is_direction_dangerous(direction):
        return 0.0

    steps_free = 1
    r = hr + dr
    c = hc + dc
    while True:
        r += dr
        c += dc
        if r < 0 or r >= h or c < 0 or c >= w:
            break
        if game.is_occupied(r, c):
            break
        steps_free += 1
    return float(steps_free) / float(max_span)


def encode_features(game: SnakeGame) -> np.ndarray:
    """Encode a compact 28-dim float32 feature vector in ``[-1.0, 1.0]``.

    Layout:
      - ``[0..2]``   Immediate relative danger (straight, right, left) [0/1]
      - ``[3..6]``   Current heading one-hot (UP, RIGHT, DOWN, LEFT) [0/1]
      - ``[7..10]``  Normal egg cardinal direction indicators (up, right, down, left) [0/1]
      - ``[11..12]`` Signed normalized normal egg delta (drow/H, dcol/W) [-1, 1]
      - ``[13..14]`` Signed normalized tail delta (drow/H, dcol/W) [-1, 1]
      - ``[15..18]`` Cardinal clearances (UP, RIGHT, DOWN, LEFT) [0, 1]
      - ``[19..21]`` Relative clearances (STRAIGHT, RIGHT, LEFT) [0, 1]
      - ``[22]``     Board fill ratio (length / area) [0, 1]
      - ``[23]``     Starvation progress (steps_since_food / max_no_food) [0, 1]
      - ``[24]``     Big egg active flag (0 or 1)
      - ``[25]``     Big egg remaining timer ratio (timer / duration) [0, 1]
      - ``[26..27]`` Signed normalized delta to 2x2 big egg center (drow/H, dcol/W) [-1, 1]
    """
    feat = np.zeros(FEATURE_DIM, dtype=np.float32)
    d = game.direction
    h, w = game.height, game.width
    hr, hc = game.head
    tr, tc = game.tail

    # 0..2: immediate relative danger
    d_straight = d
    d_right = d.turn_right
    d_left = d.turn_left
    feat[0] = 1.0 if game.is_direction_dangerous(d_straight) else 0.0
    feat[1] = 1.0 if game.is_direction_dangerous(d_right) else 0.0
    feat[2] = 1.0 if game.is_direction_dangerous(d_left) else 0.0

    # 3..6: heading one-hot
    feat[3 + int(d)] = 1.0

    # 7..12: normal egg indicators and signed offset
    if game.food is not None:
        fr, fc = game.food
        feat[7] = 1.0 if fr < hr else 0.0
        feat[8] = 1.0 if fc > hc else 0.0
        feat[9] = 1.0 if fr > hr else 0.0
        feat[10] = 1.0 if fc < hc else 0.0
        feat[11] = (fr - hr) / float(h)
        feat[12] = (fc - hc) / float(w)

    # 13..14: signed tail offset
    feat[13] = (tr - hr) / float(h)
    feat[14] = (tc - hc) / float(w)

    # 15..18: cardinal clearances
    clearances = (
        _cardinal_clearance(game, Direction.UP),
        _cardinal_clearance(game, Direction.RIGHT),
        _cardinal_clearance(game, Direction.DOWN),
        _cardinal_clearance(game, Direction.LEFT),
    )
    feat[15] = clearances[0]
    feat[16] = clearances[1]
    feat[17] = clearances[2]
    feat[18] = clearances[3]

    # 19..21: relative clearances
    feat[19] = clearances[int(d_straight)]
    feat[20] = clearances[int(d_right)]
    feat[21] = clearances[int(d_left)]

    # 22: board fill ratio
    feat[22] = game.length / float(game.area)

    # 23: starvation ratio
    max_nf = game.config.resolved_max_steps_without_food
    if max_nf is not None and max_nf > 0:
        feat[23] = min(1.0, game.steps_since_food / float(max_nf))

    # 24..27: 2x2 big egg features
    if game.big_egg is not None and game.big_egg_timer > 0:
        br, bc = game.big_egg
        feat[24] = 1.0
        feat[25] = min(1.0, game.big_egg_timer / float(game.config.big_egg_duration_steps))
        feat[26] = ((br + 0.5) - hr) / float(h)
        feat[27] = ((bc + 0.5) - hc) / float(w)

    return feat


def encode_observation(
    game: SnakeGame,
    obs_mode: ObsMode,
    *,
    rgb_cell_size: int = 16,
) -> Any:
    """Build the observation corresponding to ``obs_mode``."""
    if obs_mode == "grid":
        return encode_grid(game)
    if obs_mode == "features":
        return encode_features(game)
    if obs_mode == "rgb":
        return render_rgb_array(game, cell_size=rgb_cell_size)
    if obs_mode == "dict":
        return {
            "grid": encode_grid(game),
            "features": encode_features(game),
            "action_mask": game.action_mask().astype(np.int8),
        }
    raise ValueError(f"Unsupported obs_mode: {obs_mode!r}.")
