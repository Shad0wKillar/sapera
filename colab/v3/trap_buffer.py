"""Circular Value-Head buffer storing MCTS-discovered trapped states with D4 augmentation."""

from __future__ import annotations

import numpy as np

from sapera.symmetry import Symmetry, transform_grid


class TrapValueBuffer:
    """Stores ``(obs, z_target)`` for sealed-pocket states discovered during MCTS search.

    Only updates the Value Head (and shared trunk) — never touches Policy targets —
    so SaperaNet learns to assign negative values ``v(s) ≈ -8.0`` to sealed pockets
    even when MCTS avoids stepping into them in real self-play games.
    """

    def __init__(
        self,
        capacity: int = 60_000,
        board_size: int = 8,
        in_channels: int = 3,
    ) -> None:
        if capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {capacity}.")
        self.capacity = capacity
        self.obs = np.zeros((capacity, in_channels, board_size, board_size), dtype=np.float32)
        self.z = np.zeros(capacity, dtype=np.float32)
        self._ptr = 0
        self._size = 0
        self._total_added = 0

    def __len__(self) -> int:
        return self._size

    @property
    def total_added(self) -> int:
        return self._total_added

    def add(self, obs: np.ndarray, z_target: float) -> None:
        """Insert a single trapped state observation and negative value target."""
        self.obs[self._ptr] = obs
        self.z[self._ptr] = float(z_target)
        self._ptr = (self._ptr + 1) % self.capacity
        self._size = min(self.capacity, self._size + 1)
        self._total_added += 1

    def sample(
        self,
        batch_size: int,
        rng: np.random.Generator,
        *,
        augment_d4: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sample ``(obs_batch, z_batch)`` with random 8x D4 rotation/flip augmentation."""
        if self._size == 0:
            raise RuntimeError("Cannot sample from an empty TrapValueBuffer.")
        idx = rng.integers(0, self._size, size=batch_size)
        obs_b = self.obs[idx].copy()
        z_b = self.z[idx].copy()

        if augment_d4:
            syms = rng.integers(0, 8, size=batch_size)
            out_obs = np.empty_like(obs_b)
            for sym_val in range(8):
                mask_idx = np.flatnonzero(syms == sym_val)
                if mask_idx.size > 0:
                    out_obs[mask_idx] = transform_grid(obs_b[mask_idx], Symmetry(sym_val))
            obs_b = out_obs

        return obs_b, z_b
