"""Midgame state harvester and curriculum sampler for Sapera v2.

Harvests real, non-trapped midgame ``GameState`` snapshots (length 25..55) from
rollouts of the copied v1 weights, then spawns v2 training episodes from random
D4-transformed midgame states (75%) mixed with fresh length-3 games (25%).
"""

from __future__ import annotations

import pickle
import time
from pathlib import Path
from typing import Sequence

import numpy as np

from colab.v1.mcts import BatchedMCTS, EvalFn
from colab.v2.config import V2TrainConfig
from colab.v2.trap import is_trapped_no_escape
from sapera.core import SnakeGame
from sapera.symmetry import Symmetry
from sapera.types import GameConfig, GameState


def harvest_midgame_states(
    eval_fn: EvalFn,
    cfg: V2TrainConfig,
    *,
    rng: np.random.Generator,
) -> list[GameState]:
    """Roll out games using the copied v1 model and collect diverse, non-trapped midgame states."""
    t0 = time.perf_counter()
    game_cfg = cfg.build_eval_game_config()
    mcts = BatchedMCTS(
        eval_fn,
        c_puct=cfg.c_puct,
        gamma=cfg.gamma,
        max_depth=cfg.max_depth,
        dirichlet_alpha=cfg.dirichlet_alpha,
        dirichlet_epsilon=cfg.dirichlet_epsilon,
        use_d4_eval=cfg.use_d4_eval,
        seed=int(rng.integers(1, 2**62)),
    )

    n_games = cfg.harvest_games
    games = [
        SnakeGame(game_cfg, seed=int(rng.integers(1, 2**62))) for _ in range(n_games)
    ]
    trees = mcts.create_trees(games)
    active = [True] * n_games
    pool: list[GameState] = []

    # Sample roughly every 4 steps inside the target length window so states aren't near-duplicates
    sample_stride = 4

    while any(active):
        active_idx = [i for i, a in enumerate(active) if a]
        mcts.run_simulations([trees[i] for i in active_idx], cfg.harvest_sims, add_noise=True)

        for i in active_idx:
            g = games[i]
            tree = trees[i]

            if (
                cfg.midgame_min_len <= g.length <= cfg.midgame_max_len
                and (g.steps % sample_stride == 0)
                and not is_trapped_no_escape(g)
            ):
                pool.append(g.get_state())

            counts = tree.visit_counts().astype(np.float64)
            total = counts.sum()
            if total > 0.0 and g.steps < 25:
                action = int(rng.choice(3, p=(counts / total)))
            elif total > 0.0:
                best = np.flatnonzero(counts == counts.max())
                action = int(best[0]) if best.size == 1 else int(rng.choice(best))
            else:
                action = 0

            res = g.step(action)
            if res.done:
                active[i] = False
            else:
                mcts.advance_tree(
                    tree,
                    action,
                    g,
                    ate_any_egg=(res.ate_food or res.ate_big_egg),
                )

    if len(pool) > cfg.harvest_max_states:
        chosen_idx = rng.choice(len(pool), size=cfg.harvest_max_states, replace=False)
        pool = [pool[int(j)] for j in chosen_idx]

    elapsed = time.perf_counter() - t0
    lens = [len(s.snake) for s in pool] if pool else [0]
    print(
        f"[Harvest] Collected {len(pool)} non-trapped midgame states "
        f"(len {min(lens)}..{max(lens)}, avg {np.mean(lens):.1f}) "
        f"from {n_games} games in {elapsed:.1f}s",
        flush=True,
    )
    return pool


def save_midgame_pool(states: Sequence[GameState], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(list(states), fh, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(out)
    return out


def load_midgame_pool(path: str | Path) -> list[GameState]:
    with open(path, "rb") as fh:
        states = pickle.load(fh)
    return list(states)


def sample_curriculum_game(
    train_game_cfg: GameConfig,
    midgame_pool: Sequence[GameState],
    *,
    midgame_ratio: float,
    rng: np.random.Generator,
) -> tuple[SnakeGame, bool]:
    """Spawn either a D4-augmented midgame state (``is_midgame=True``) or a fresh game."""
    new_seed = int(rng.integers(1, 2**62))
    if midgame_pool and float(rng.random()) < midgame_ratio:
        state = midgame_pool[int(rng.integers(0, len(midgame_pool)))]
        base = SnakeGame(train_game_cfg, seed=new_seed)
        base.set_state(state, seed=new_seed)
        sym = Symmetry(int(rng.integers(0, 8)))
        if sym != Symmetry.IDENTITY:
            base = base.transformed(sym, seed=new_seed)
        # Ensure training reward config (e.g. stronger death_reward) is active
        base.config = train_game_cfg
        return base, True

    return SnakeGame(train_game_cfg, seed=new_seed), False
