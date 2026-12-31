"""Deterministic 64-bit SplitMix64 PRNG shared identically by scalar and vectorized engines.

Using identical uint64 arithmetic in both Python scalar ``SnakeGame`` and NumPy
vectorized ``VectorSnakeEnv`` guarantees:
  - Per-environment independent seeds (one env's food spawn never shifts another env's RNG)
  - Exact bit-for-bit reproducibility across single-env, forked rollouts, and batched envs
  - Single-integer state serialization (trivial for MCTS checkpoints and GPU ports)
"""

from __future__ import annotations

import numpy as np

_MASK64 = 0xFFFFFFFFFFFFFFFF
_ADD = 0x9E3779B97F4A7C15
_MUL1 = 0xBF58476D1CE4E5B9
_MUL2 = 0x94D049BB133111EB

_NP_ADD = np.uint64(_ADD)
_NP_MUL1 = np.uint64(_MUL1)
_NP_MUL2 = np.uint64(_MUL2)
_NP_30 = np.uint64(30)
_NP_27 = np.uint64(27)
_NP_31 = np.uint64(31)


def init_seed(seed: int | None) -> int:
    """Normalize an arbitrary user seed (or None) into a uint64 PRNG state."""
    if seed is None:
        return int(np.random.SeedSequence().generate_state(1, dtype=np.uint64)[0])
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed must be an integer or None, got {type(seed).__name__}.")
    # Mix once so small adjacent seeds (0, 1, 2) start well separated
    s = (int(seed) + _ADD) & _MASK64
    z = s
    z = ((z ^ (z >> 30)) * _MUL1) & _MASK64
    z = ((z ^ (z >> 27)) * _MUL2) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


def next_u64(state: int) -> tuple[int, int]:
    """Advance scalar SplitMix64 state and return ``(new_state, value_u64)``."""
    new_state = (state + _ADD) & _MASK64
    z = new_state
    z = ((z ^ (z >> 30)) * _MUL1) & _MASK64
    z = ((z ^ (z >> 27)) * _MUL2) & _MASK64
    z = (z ^ (z >> 31)) & _MASK64
    return new_state, z


def rand_below(state: int, bound: int) -> tuple[int, int]:
    """Draw a deterministic integer in ``[0, bound)`` using Lemire's multiply-high method."""
    if bound <= 1:
        new_state, _ = next_u64(state)
        return new_state, 0
    new_state, u = next_u64(state)
    # Use top 32 bits * bound >> 32 — exact match with vectorized uint64 math
    val = ((u >> 32) * bound) >> 32
    return new_state, val


def vec_init_seeds(seeds: int | np.ndarray | list[int] | None, n: int) -> np.ndarray:
    """Create a ``uint64[n]`` array of initial PRNG states."""
    if seeds is None:
        raw = np.random.SeedSequence().generate_state(n, dtype=np.uint64)
        return raw.copy()
    if isinstance(seeds, (int, np.integer)) and not isinstance(seeds, bool):
        return np.full(n, init_seed(int(seeds)), dtype=np.uint64)
    arr = np.asarray(seeds)
    if arr.shape != (n,):
        raise ValueError(f"Expected {n} seeds, got shape {arr.shape}.")
    return np.array([init_seed(int(s)) for s in arr], dtype=np.uint64)


def vec_rand_below(
    states: np.ndarray, bounds: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized exact match to :func:`rand_below` over ``uint64`` states and ``int32`` bounds."""
    with np.errstate(over="ignore"):
        new_states = states + _NP_ADD
        z = new_states
        z = (z ^ (z >> _NP_30)) * _NP_MUL1
        z = (z ^ (z >> _NP_27)) * _NP_MUL2
        z = z ^ (z >> _NP_31)
        b64 = bounds.astype(np.uint64)
        vals = ((z >> np.uint64(32)) * b64) >> np.uint64(32)
    return new_states, vals.astype(np.int32)
