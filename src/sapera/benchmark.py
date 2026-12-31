"""Rollout throughput benchmark for Sapera engines.

Run via:
    python -m sapera.benchmark
    sapera-bench --steps 50000
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from sapera.core import SnakeGame
from sapera.env import SnakeEnv
from sapera.types import GameConfig, ObsMode
from sapera.vec_env import VectorSnakeEnv


def benchmark_core(config: GameConfig, total_steps: int, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    actions = rng.integers(0, config.num_actions, size=total_steps)
    game = SnakeGame(config=config, seed=seed)

    t0 = time.perf_counter()
    for i in range(total_steps):
        res = game.step(int(actions[i]))
        if res.done:
            game.reset()
    elapsed = time.perf_counter() - t0
    return total_steps / elapsed


def benchmark_gym(config: GameConfig, obs_mode: ObsMode, total_steps: int, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    actions = rng.integers(0, config.num_actions, size=total_steps)
    env = SnakeEnv(config=config, obs_mode=obs_mode)
    env.reset(seed=seed)

    t0 = time.perf_counter()
    for i in range(total_steps):
        _, _, term, trunc, _ = env.step(int(actions[i]))
        if term or trunc:
            env.reset()
    elapsed = time.perf_counter() - t0
    env.close()
    return total_steps / elapsed


def benchmark_vec(
    config: GameConfig,
    num_envs: int,
    obs_mode: ObsMode,
    total_env_steps: int,
    seed: int = 0,
) -> float:
    rng = np.random.default_rng(seed)
    num_iters = max(1, total_env_steps // num_envs)
    actual_steps = num_iters * num_envs
    actions = rng.integers(0, config.num_actions, size=(num_iters, num_envs), dtype=np.int32)

    vec = VectorSnakeEnv(num_envs=num_envs, config=config, obs_mode=obs_mode, seed=seed)
    vec.reset(seed=seed)

    t0 = time.perf_counter()
    for i in range(num_iters):
        vec.step(actions[i])
    elapsed = time.perf_counter() - t0
    return actual_steps / elapsed


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Benchmark Sapera rollout throughput.")
    parser.add_argument("--width", type=int, default=10)
    parser.add_argument("--height", type=int, default=10)
    parser.add_argument("--steps", type=int, default=50_000)
    args = parser.parse_args(argv)

    cfg = GameConfig(width=args.width, height=args.height)
    print(f"Sapera Rollout Benchmark ({cfg.width}x{cfg.height} board, {args.steps:,} env-steps each)")
    print("-" * 64)

    core_sps = benchmark_core(cfg, args.steps)
    print(f"{'SnakeGame (core only)':<36} {core_sps:>12,.0f} steps/sec")

    for mode in ("grid", "features"):
        gym_sps = benchmark_gym(cfg, mode, min(args.steps, 20_000))
        print(f"{f'SnakeEnv (Gym, {mode})':<36} {gym_sps:>12,.0f} steps/sec")

    for mode in ("grid", "features"):
        for n in (64, 256, 1024):
            vec_sps = benchmark_vec(cfg, n, mode, max(args.steps, n * 100))
            print(f"{f'VectorSnakeEnv (N={n}, {mode})':<36} {vec_sps:>12,.0f} steps/sec")


if __name__ == "__main__":
    main()
