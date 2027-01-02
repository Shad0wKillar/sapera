"""Three-stage provably-solvable curriculum sampler for Sapera v5.

Maintains two live FIFO rolling pools populated STRICTLY from completed
``won == True`` (64/64) games:
  - ``endgame_pool``: lengths ``54..62`` (only 2 to 10 empty squares left!)
  - ``midgame_pool``: lengths ``25..53``

Every sampled endgame/midgame board is 100% mathematically guaranteed solvable
because a real game from that exact board just reached 64/64. Random D4
rotations/flips are applied on spawn so the network never memorizes orientation.
"""

from __future__ import annotations

import pickle
from collections import deque
from pathlib import Path
from typing import Iterable, Literal

import numpy as np

from colab.v4.rolling_pool import RollingMidgamePool
from sapera.core import SnakeGame
from sapera.types import GameConfig, GameState

StartKind = Literal["endgame", "midgame", "fresh"]


class ThreeStageCurriculumSampler:
    """Samples endgame (len 54-62), midgame (len 25-53), or fresh (len 3) games."""

    def __init__(
        self,
        *,
        endgame_capacity: int = 2_000,
        midgame_capacity: int = 2_000,
    ) -> None:
        self.endgame_pool = RollingMidgamePool(capacity=endgame_capacity)
        self.midgame_pool = RollingMidgamePool(capacity=midgame_capacity)

    def add_winning_endgame_states(self, states: Iterable[GameState]) -> int:
        return self.endgame_pool.add_winning_states(states)

    def add_winning_midgame_states(self, states: Iterable[GameState]) -> int:
        return self.midgame_pool.add_winning_states(states)

    def sample_game(
        self,
        train_game_cfg: GameConfig,
        *,
        endgame_ratio: float,
        midgame_ratio: float,
        rng: np.random.Generator,
    ) -> tuple[SnakeGame, StartKind]:
        """Spawn an endgame, midgame, or fresh game with D4 symmetry augmentation."""
        u = float(rng.random())
        if len(self.endgame_pool) > 0 and u < endgame_ratio:
            g, _ = self.endgame_pool.sample_game(train_game_cfg, midgame_ratio=1.0, rng=rng)
            return g, "endgame"
        if len(self.midgame_pool) > 0 and u < (endgame_ratio + midgame_ratio):
            g, _ = self.midgame_pool.sample_game(train_game_cfg, midgame_ratio=1.0, rng=rng)
            return g, "midgame"

        new_seed = int(rng.integers(1, 2**62))
        return SnakeGame(train_game_cfg, seed=new_seed), "fresh"

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".tmp")
        payload = {
            "endgame_capacity": self.endgame_pool.capacity,
            "endgame_total_added": self.endgame_pool.total_added,
            "endgame_states": list(self.endgame_pool._states),
            "midgame_capacity": self.midgame_pool.capacity,
            "midgame_total_added": self.midgame_pool.total_added,
            "midgame_states": list(self.midgame_pool._states),
        }
        with open(tmp, "wb") as fh:
            pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(out)
        return out

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        endgame_capacity: int | None = None,
        midgame_capacity: int | None = None,
    ) -> ThreeStageCurriculumSampler:
        with open(path, "rb") as fh:
            data = pickle.load(fh)
        eg_cap = endgame_capacity if endgame_capacity is not None else int(data["endgame_capacity"])
        mg_cap = midgame_capacity if midgame_capacity is not None else int(data["midgame_capacity"])
        sampler = cls(endgame_capacity=eg_cap, midgame_capacity=mg_cap)
        sampler.endgame_pool._states = deque(data["endgame_states"], maxlen=eg_cap)
        sampler.endgame_pool._total_added = int(
            data.get("endgame_total_added", len(sampler.endgame_pool))
        )
        sampler.midgame_pool._states = deque(data["midgame_states"], maxlen=mg_cap)
        sampler.midgame_pool._total_added = int(
            data.get("midgame_total_added", len(sampler.midgame_pool))
        )
        return sampler
