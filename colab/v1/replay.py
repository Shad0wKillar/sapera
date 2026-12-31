"""Circular replay buffer storing (obs, mcts_pi, discounted_return_z) with D4 augmentation."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from colab.v1.encoder import augment_d4_batch


def compute_discounted_returns(rewards: Sequence[float], gamma: float) -> np.ndarray:
    """Compute exact discounted return ``z_t = r_t + gamma * z_{t+1}`` for an episode."""
    n = len(rewards)
    returns = np.empty(n, dtype=np.float32)
    running = 0.0
    for t in range(n - 1, -1, -1):
        running = float(rewards[t]) + gamma * running
        returns[t] = running
    return returns


class ReplayBuffer:
    """Fixed-capacity circular buffer for AlphaZero self-play transitions."""

    def __init__(
        self,
        capacity: int = 100_000,
        board_size: int = 8,
        in_channels: int = 3,
        num_actions: int = 3,
    ) -> None:
        if capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {capacity}.")
        self.capacity = capacity
        self.board_size = board_size
        self.in_channels = in_channels
        self.num_actions = num_actions

        self.obs = np.zeros((capacity, in_channels, board_size, board_size), dtype=np.float32)
        self.pi = np.zeros((capacity, num_actions), dtype=np.float32)
        self.z = np.zeros(capacity, dtype=np.float32)

        self._ptr = 0
        self._size = 0
        self._total_added = 0

    def __len__(self) -> int:
        return self._size

    @property
    def total_added(self) -> int:
        return self._total_added

    def add_episode(
        self,
        obs_list: Sequence[np.ndarray],
        pi_list: Sequence[np.ndarray],
        rewards: Sequence[float],
        *,
        gamma: float = 0.99,
    ) -> int:
        """Compute discounted returns for a finished episode and insert all steps."""
        n = len(obs_list)
        if n == 0:
            return 0
        if len(pi_list) != n or len(rewards) != n:
            raise ValueError("obs_list, pi_list, and rewards must have identical length.")

        returns = compute_discounted_returns(rewards, gamma)
        obs_arr = np.asarray(obs_list, dtype=np.float32)
        pi_arr = np.asarray(pi_list, dtype=np.float32)

        if n >= self.capacity:
            # Keep the most recent `capacity` steps if an episode somehow exceeds capacity
            self.obs[:] = obs_arr[-self.capacity :]
            self.pi[:] = pi_arr[-self.capacity :]
            self.z[:] = returns[-self.capacity :]
            self._ptr = 0
            self._size = self.capacity
            self._total_added += n
            return n

        end = self._ptr + n
        if end <= self.capacity:
            self.obs[self._ptr : end] = obs_arr
            self.pi[self._ptr : end] = pi_arr
            self.z[self._ptr : end] = returns
        else:
            first = self.capacity - self._ptr
            second = n - first
            self.obs[self._ptr :] = obs_arr[:first]
            self.pi[self._ptr :] = pi_arr[:first]
            self.z[self._ptr :] = returns[:first]
            self.obs[:second] = obs_arr[first:]
            self.pi[:second] = pi_arr[first:]
            self.z[:second] = returns[first:]

        self._ptr = end % self.capacity
        self._size = min(self.capacity, self._size + n)
        self._total_added += n
        return n

    def sample(
        self,
        batch_size: int,
        rng: np.random.Generator,
        *,
        augment_d4: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample a minibatch of ``(obs, pi, z)`` with optional random D4 augmentation."""
        if self._size == 0:
            raise RuntimeError("Cannot sample from an empty ReplayBuffer.")
        idx = rng.integers(0, self._size, size=batch_size)
        obs_b = self.obs[idx].copy()
        pi_b = self.pi[idx].copy()
        z_b = self.z[idx].copy()
        if augment_d4:
            obs_b, pi_b = augment_d4_batch(obs_b, pi_b, rng)
        return obs_b, pi_b, z_b
