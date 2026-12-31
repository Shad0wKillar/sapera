"""3-channel (3, H, W) input encoder and D4 symmetry augmentation for Sapera v1.

Channel layout (float32 in [0.0, 1.0]):
  - Ch 0 (Big Egg):    remaining timer fraction ``timer / duration`` (1.0 -> 0.0) on
                       all 4 cells of the active 2x2 big egg, 0.0 elsewhere.
  - Ch 1 (Snake Body): 1.0 at head, linearly decreasing to 0.05 at tail, 0.0 on empty.
  - Ch 2 (Small Egg):  1.0 at the small egg cell, 0.0 elsewhere.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from sapera.core import SnakeGame
from sapera.symmetry import Symmetry, transform_grid, transform_policy

TAIL_MIN_VALUE = 0.05


def encode_v1(game: SnakeGame) -> np.ndarray:
    """Encode a ``SnakeGame`` into the v1 ``(3, H, W)`` float32 input tensor."""
    h, w = game.height, game.width
    obs = np.zeros((3, h, w), dtype=np.float32)

    # Channel 0: 2x2 Big Egg remaining duration (1.0 -> 0.0)
    if game.big_egg is not None and game.big_egg_timer > 0:
        br, bc = game.big_egg
        timer_val = min(
            1.0,
            float(game.big_egg_timer) / float(game.config.big_egg_duration_steps),
        )
        obs[0, br : br + 2, bc : bc + 2] = timer_val

    # Channel 1: Snake Body (1.0 head linearly down to 0.05 tail, 0.0 empty)
    cells = game.snake_cells
    length = len(cells)
    if length == 1:
        r, c = divmod(cells[0], w)
        obs[1, r, c] = 1.0
    elif length > 1:
        denom = float(length - 1)
        span = 1.0 - TAIL_MIN_VALUE
        for idx, cell in enumerate(cells):
            r, c = divmod(cell, w)
            obs[1, r, c] = 1.0 - (idx / denom) * span

    # Channel 2: Small Egg (1.0 or 0.0)
    if game.food_cell is not None:
        fr, fc = divmod(game.food_cell, w)
        obs[2, fr, fc] = 1.0

    return obs


def encode_batch(games: Sequence[SnakeGame]) -> np.ndarray:
    """Stack encoded ``(3, H, W)`` tensors for a batch of ``SnakeGame`` instances."""
    if not games:
        raise ValueError("games must be non-empty.")
    h, w = games[0].height, games[0].width
    batch = np.empty((len(games), 3, h, w), dtype=np.float32)
    for i, g in enumerate(games):
        batch[i] = encode_v1(g)
    return batch


def augment_d4_sample(
    obs: np.ndarray,
    pi: np.ndarray,
    symmetry: int | Symmetry,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply a D4 symmetry to a single ``(obs, pi)`` pair in relative 3-action mode."""
    sym = Symmetry(int(symmetry))
    t_obs = transform_grid(obs, sym)
    t_pi = transform_policy(pi, sym, action_mode="relative")
    return t_obs, t_pi


def augment_d4_batch(
    obs_batch: np.ndarray,
    pi_batch: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply an independent random D4 symmetry to every sample in a batch."""
    n = obs_batch.shape[0]
    syms = rng.integers(0, 8, size=n)
    out_obs = np.empty_like(obs_batch)
    out_pi = np.empty_like(pi_batch)
    for sym_val in range(8):
        idx = np.flatnonzero(syms == sym_val)
        if idx.size == 0:
            continue
        sym = Symmetry(sym_val)
        out_obs[idx] = transform_grid(obs_batch[idx], sym)
        out_pi[idx] = transform_policy(pi_batch[idx], sym, action_mode="relative")
    return out_obs, out_pi
