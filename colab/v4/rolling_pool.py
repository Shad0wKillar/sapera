"""Live rolling FIFO pool of 100% provably-solvable midgame states for Sapera v4.

Every state stored in ``RollingMidgamePool`` comes STRICTLY from a completed game
that achieved ``won == True`` (full 64/64 board clear), guaranteeing mathematical
solvability. Old states are continuously evicted as new winning games finish each
iteration so the model never memorizes a frozen set of starting boards.
"""

from __future__ import annotations

import pickle
from collections import deque
from pathlib import Path
from typing import Iterable

import numpy as np

from colab.v3.trap_buffer import TrapValueBuffer
from sapera.core import SnakeGame
from sapera.symmetry import Symmetry
from sapera.types import GameConfig, GameState


class SplitTrapBuffer:
    """Routes harvested traps into train ``TrapValueBuffer`` (95%) or held-out val buffer (5%)."""

    def __init__(
        self,
        train_buf: TrapValueBuffer,
        val_buf: TrapValueBuffer,
        *,
        val_frac: float = 0.05,
        seed: int = 0,
    ) -> None:
        self.train_buf = train_buf
        self.val_buf = val_buf
        self.val_frac = float(val_frac)
        self._rng = np.random.default_rng(seed)

    def add(self, obs: np.ndarray, z_target: float) -> None:
        if float(self._rng.random()) < self.val_frac:
            self.val_buf.add(obs, z_target)
        else:
            self.train_buf.add(obs, z_target)


class RollingMidgamePool:
    """Fixed-capacity FIFO rolling buffer of winning-game midgame ``GameState``s."""

    def __init__(self, capacity: int = 2_000) -> None:
        if capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {capacity}.")
        self.capacity = capacity
        self._states: deque[GameState] = deque(maxlen=capacity)
        self._total_added: int = 0

    def __len__(self) -> int:
        return len(self._states)

    @property
    def total_added(self) -> int:
        return self._total_added

    def add_winning_states(self, states: Iterable[GameState]) -> int:
        """Append midgame states harvested from a ``won == True`` game."""
        count = 0
        for st in states:
            self._states.append(st)
            count += 1
        self._total_added += count
        return count

    def sample_game(
        self,
        train_game_cfg: GameConfig,
        *,
        midgame_ratio: float,
        rng: np.random.Generator,
    ) -> tuple[SnakeGame, bool]:
        """Spawn either a D4-transformed rolling midgame state or a fresh length-3 game."""
        new_seed = int(rng.integers(1, 2**62))
        if len(self._states) > 0 and float(rng.random()) < midgame_ratio:
            state = self._states[int(rng.integers(0, len(self._states)))]
            base = SnakeGame(train_game_cfg, seed=new_seed)
            base.set_state(state, seed=new_seed)
            sym = Symmetry(int(rng.integers(0, 8)))
            if sym != Symmetry.IDENTITY:
                base = base.transformed(sym, seed=new_seed)
            base.config = train_game_cfg
            return base, True

        return SnakeGame(train_game_cfg, seed=new_seed), False

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".tmp")
        with open(tmp, "wb") as fh:
            pickle.dump(
                {"capacity": self.capacity, "total_added": self._total_added, "states": list(self._states)},
                fh,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        tmp.replace(out)
        return out

    @classmethod
    def load(cls, path: str | Path, *, capacity: int | None = None) -> RollingMidgamePool:
        with open(path, "rb") as fh:
            data = pickle.load(fh)
        cap = capacity if capacity is not None else int(data["capacity"])
        pool = cls(capacity=cap)
        pool._states = deque(data["states"], maxlen=cap)
        pool._total_added = int(data.get("total_added", len(pool._states)))
        return pool
