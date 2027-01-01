"""Unit tests for Sapera v4 (terminal trap MCTS, RollingMidgamePool, SplitTrapBuffer, safety guard)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from colab.v3.trap_buffer import TrapValueBuffer
from colab.v4.config import V4TrainConfig, get_v4_preset_config
from colab.v4.mcts import V4TerminalTrapMCTS, is_terminal_trap
from colab.v4.rolling_pool import RollingMidgamePool, SplitTrapBuffer
from sapera.core import SnakeGame
from sapera.types import Direction, GameConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
V4_DIR = REPO_ROOT / "colab" / "v4"


def test_rolling_midgame_pool_fifo_sampling_and_persistence(tmp_path: Path) -> None:
    cfg = GameConfig(width=8, height=8, action_mode="relative", enable_big_egg=True)
    pool = RollingMidgamePool(capacity=3)

    states = []
    for s in range(5):
        g = SnakeGame(cfg, seed=100 + s)
        states.append(g.get_state())

    added = pool.add_winning_states(states)
    assert added == 5
    assert len(pool) == 3  # FIFO evicted the oldest 2
    assert pool.total_added == 5

    rng = np.random.default_rng(7)
    g_mid, is_mid = pool.sample_game(cfg, midgame_ratio=1.0, rng=rng)
    assert is_mid is True
    assert g_mid.length == 3

    g_fresh, is_mid2 = pool.sample_game(cfg, midgame_ratio=0.0, rng=rng)
    assert is_mid2 is False
    assert g_fresh.length == 3

    saved = pool.save(tmp_path / "rolling_pool.pkl")
    loaded = RollingMidgamePool.load(saved)
    assert len(loaded) == 3
    assert loaded.total_added == 5


def test_split_trap_buffer_routes_train_and_heldout_val() -> None:
    tr = TrapValueBuffer(capacity=200, board_size=8, in_channels=3)
    va = TrapValueBuffer(capacity=200, board_size=8, in_channels=3)
    router = SplitTrapBuffer(tr, va, val_frac=0.20, seed=123)

    obs = np.zeros((3, 8, 8), dtype=np.float32)
    for _ in range(100):
        router.add(obs, -10.0)

    assert len(tr) + len(va) == 100
    assert len(tr) >= 65
    assert len(va) >= 8


def test_v4_mcts_marks_trapped_child_terminal_with_negative_reward() -> None:
    cfg = GameConfig(width=6, height=6, action_mode="relative", enable_big_egg=False)
    # Straight (0) = wall (-1), Right (1) = open board (safe), Left (2) = sealed 5-cell pocket (TRAPPED!)
    g = SnakeGame(cfg, seed=7)
    g.set_custom_state(
        snake=[
            (0, 2), (1, 2), (2, 2), (3, 2), (3, 1), (3, 0),
            (4, 0), (4, 1), (4, 2), (4, 3), (4, 4), (4, 5),
        ],
        direction=Direction.UP,
        food=(0, 0),
    )
    assert not is_terminal_trap(g)

    def super_optimistic_eval(obs_batch: np.ndarray):
        n = obs_batch.shape[0]
        # Even if NN delusionally thinks every state is worth +50, terminal trap MUST override it to -10!
        return np.full((n, 3), 1.0 / 3.0, dtype=np.float32), np.full(n, 50.0, dtype=np.float32)

    trap_buf = TrapValueBuffer(capacity=100, board_size=6, in_channels=3)
    mcts = V4TerminalTrapMCTS(
        super_optimistic_eval,
        trap_buffer=trap_buf,
        trap_value_target=-10.0,
        trap_harvest_prob=1.0,
        trap_is_terminal=True,
        use_trap_penalty=True,
        trap_penalty=-10.0,
        use_d4_eval=False,
        seed=42,
    )
    trees = mcts.create_trees([g])
    mcts.run_simulations(trees, num_sims=40, add_noise=False)

    root = trees[0].root
    assert root.children is not None
    left_trap_child = root.children[2]
    assert left_trap_child.is_trapped is True
    assert left_trap_child.done is True  # Immediately terminal!
    assert left_trap_child.children is None  # Never expanded further!
    assert left_trap_child.reward == pytest.approx(-10.0)
    assert left_trap_child.q == pytest.approx(-10.0)  # Exact -10, NOT -10 + 0.99 * 50!
    assert len(trap_buf) >= 1
    assert mcts.terminal_traps_hit >= 1

    counts = trees[0].visit_counts()
    assert counts[1] > counts[2] and counts[1] > counts[0]


def test_v4_safety_guard_blocks_v1_v2_v3_folders() -> None:
    cfg = get_v4_preset_config("train")
    cfg.validate_prior_versions_untouched()

    for bad_dir in (
        "checkpoints/v1_train",
        "checkpoints/v2_train",
        "checkpoints/v2_init",
        "checkpoints/v3_train",
        "checkpoints/v3_init",
    ):
        with pytest.raises(ValueError, match="Safety guard"):
            V4TrainConfig(checkpoint_dir=bad_dir).validate_prior_versions_untouched()


def test_v4_syntax_and_notebook_valid() -> None:
    for py_file in sorted(V4_DIR.glob("*.py")):
        ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))

    nb_path = V4_DIR / "Sapera_v4_Colab.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    for idx, cell in enumerate(c for c in nb["cells"] if c["cell_type"] == "code"):
        src_lines = [line for line in cell["source"] if not line.lstrip().startswith("!")]
        ast.parse("".join(src_lines), filename=f"Sapera_v4_Colab.ipynb#cell_{idx}")
