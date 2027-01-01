"""Unit tests for Sapera v3 (TrapValueBuffer, V3TrapHarvestingMCTS, safety guard, notebook)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from colab.v3.config import V3TrainConfig, get_v3_preset_config
from colab.v3.mcts import V3TrapHarvestingMCTS
from colab.v3.trap_buffer import TrapValueBuffer
from sapera.core import SnakeGame
from sapera.types import Direction, GameConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
V3_DIR = REPO_ROOT / "colab" / "v3"


def test_trap_value_buffer_wraparound_and_d4_augmentation() -> None:
    buf = TrapValueBuffer(capacity=4, board_size=8, in_channels=3)
    for i in range(6):
        obs = np.zeros((3, 8, 8), dtype=np.float32)
        obs[1, 0, i % 8] = 1.0
        buf.add(obs, z_target=-8.0)

    assert len(buf) == 4
    assert buf.total_added == 6

    rng = np.random.default_rng(42)
    b_obs, b_z = buf.sample(16, rng, augment_d4=True)
    assert b_obs.shape == (16, 3, 8, 8)
    assert b_z.shape == (16,)
    assert np.allclose(b_z, -8.0)
    # Every sample must preserve exactly 1 head pixel of value 1.0 in channel 1 under D4
    assert np.all(b_obs[:, 1].sum(axis=(1, 2)) == pytest.approx(1.0))


def test_v3_mcts_harvests_rejected_trap_children_while_avoiding_them() -> None:
    cfg = GameConfig(width=6, height=6, action_mode="relative", enable_big_egg=False)
    # Exact 1-move choice from test_colab_v2:
    #   Straight (0) = wall (-1)
    #   Right    (1) = open board (safe, no trap)
    #   Left     (2) = sealed 5-cell pocket (TRAPPED! -> rejected by MCTS AND harvested!)
    g = SnakeGame(cfg, seed=7)
    g.set_custom_state(
        snake=[
            (0, 2), (1, 2), (2, 2), (3, 2), (3, 1), (3, 0),
            (4, 0), (4, 1), (4, 2), (4, 3), (4, 4), (4, 5),
        ],
        direction=Direction.UP,
        food=(0, 0),
    )

    def optimistic_eval(obs_batch: np.ndarray):
        n = obs_batch.shape[0]
        return np.full((n, 3), 1.0 / 3.0, dtype=np.float32), np.full(n, 16.0, dtype=np.float32)

    trap_buf = TrapValueBuffer(capacity=100, board_size=6, in_channels=3)
    mcts = V3TrapHarvestingMCTS(
        optimistic_eval,
        trap_buffer=trap_buf,
        trap_value_target=-8.0,
        trap_harvest_prob=1.0,
        use_trap_penalty=True,
        trap_penalty=-10.0,
        use_d4_eval=False,
        seed=42,
    )
    trees = mcts.create_trees([g])
    mcts.run_simulations(trees, num_sims=40, add_noise=False)

    counts = trees[0].visit_counts()
    # MCTS avoids the trap (picks Right over Left & Straight)
    assert counts[1] > counts[2] and counts[1] > counts[0]
    # AND MCTS harvested the rejected trapped child board(s) into trap_buf!
    assert len(trap_buf) >= 1
    assert mcts.harvested_this_call >= 1
    assert float(trap_buf.z[0]) == pytest.approx(-8.0)


def test_v3_safety_guard_blocks_v1_and_v2_folders() -> None:
    cfg = get_v3_preset_config("train")
    cfg.validate_prior_versions_untouched()

    for bad_dir in ("checkpoints/v1_train", "checkpoints/v2_train", "checkpoints/v2_init"):
        with pytest.raises(ValueError, match="Safety guard"):
            V3TrainConfig(checkpoint_dir=bad_dir).validate_prior_versions_untouched()


def test_v3_syntax_and_notebook_valid() -> None:
    for py_file in sorted(V3_DIR.glob("*.py")):
        ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))

    nb_path = V3_DIR / "Sapera_v3_Colab.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    for idx, cell in enumerate(c for c in nb["cells"] if c["cell_type"] == "code"):
        src_lines = [line for line in cell["source"] if not line.lstrip().startswith("!")]
        ast.parse("".join(src_lines), filename=f"Sapera_v3_Colab.ipynb#cell_{idx}")
