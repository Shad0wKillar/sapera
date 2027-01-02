"""Unit tests for Sapera v5 (ThreeStageCurriculumSampler, endgame bounds, safety guard, notebook)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from colab.v5.config import V5TrainConfig, get_v5_preset_config
from colab.v5.endgame_pool import ThreeStageCurriculumSampler
from sapera.core import SnakeGame
from sapera.types import Direction, GameConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
V5_DIR = REPO_ROOT / "colab" / "v5"


def _make_snake_state(cfg: GameConfig, target_len: int, seed: int = 1):
    """Build a valid snake state of exact ``target_len`` along a serpentine path on 8x8."""
    coords = []
    for r in range(8):
        cols = range(8) if r % 2 == 0 else range(7, -1, -1)
        for c in cols:
            coords.append((r, c))
    snake = list(reversed(coords[:target_len]))  # head at end of prefix
    hr, hc = snake[0]
    nr, nc = snake[1]
    dr, dc = hr - nr, hc - nc
    direction = {
        (-1, 0): Direction.UP,
        (1, 0): Direction.DOWN,
        (0, -1): Direction.LEFT,
        (0, 1): Direction.RIGHT,
    }[(dr, dc)]
    food = coords[target_len] if target_len < 64 else None
    g = SnakeGame(cfg, seed=seed)
    g.set_custom_state(snake=snake, direction=direction, food=food)
    return g.get_state()


def test_three_stage_curriculum_sampler_and_persistence(tmp_path: Path) -> None:
    cfg = GameConfig(width=8, height=8, action_mode="relative", enable_big_egg=True)
    sampler = ThreeStageCurriculumSampler(endgame_capacity=4, midgame_capacity=4)

    # Empty pools always fall back cleanly to fresh length-3 games
    rng = np.random.default_rng(11)
    g0, kind0 = sampler.sample_game(cfg, endgame_ratio=0.5, midgame_ratio=0.2, rng=rng)
    assert kind0 == "fresh"
    assert g0.length == 3

    # Add provably-solvable endgame (len 54..62 = 2..10 empty squares) and midgame states
    eg_states = [_make_snake_state(cfg, L, seed=L) for L in (54, 55, 58, 60, 62)]
    mg_states = [_make_snake_state(cfg, L, seed=L) for L in (30, 35, 40)]
    assert sampler.add_winning_endgame_states(eg_states) == 5
    assert sampler.add_winning_midgame_states(mg_states) == 3
    assert len(sampler.endgame_pool) == 4  # FIFO cap=4
    assert len(sampler.midgame_pool) == 3

    counts = {"endgame": 0, "midgame": 0, "fresh": 0}
    for _ in range(200):
        g, kind = sampler.sample_game(cfg, endgame_ratio=0.5, midgame_ratio=0.2, rng=rng)
        counts[kind] += 1
        if kind == "endgame":
            assert 54 <= g.length <= 62
            assert 2 <= g.empty_count <= 10
        elif kind == "midgame":
            assert 25 <= g.length <= 53
        else:
            assert g.length == 3

    assert counts["endgame"] >= 70
    assert counts["midgame"] >= 20
    assert counts["fresh"] >= 35

    saved = sampler.save(tmp_path / "curriculum_pools.pkl")
    loaded = ThreeStageCurriculumSampler.load(saved)
    assert len(loaded.endgame_pool) == 4
    assert len(loaded.midgame_pool) == 3


def test_v5_safety_guard_blocks_v1_through_v4_folders() -> None:
    cfg = get_v5_preset_config("train")
    cfg.validate_prior_versions_untouched()
    assert cfg.endgame_min_len == 54  # 10 empty squares left
    assert cfg.endgame_max_len == 62  #  2 empty squares left

    for bad_dir in (
        "checkpoints/v1_train",
        "checkpoints/v2_train",
        "checkpoints/v3_train",
        "checkpoints/v4_train",
        "checkpoints/v4_init",
    ):
        with pytest.raises(ValueError, match="Safety guard"):
            V5TrainConfig(checkpoint_dir=bad_dir).validate_prior_versions_untouched()


def test_v5_syntax_and_notebook_valid() -> None:
    for py_file in sorted(V5_DIR.glob("*.py")):
        ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))

    nb_path = V5_DIR / "Sapera_v5_Colab.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    for idx, cell in enumerate(c for c in nb["cells"] if c["cell_type"] == "code"):
        src_lines = [line for line in cell["source"] if not line.lstrip().startswith("!")]
        ast.parse("".join(src_lines), filename=f"Sapera_v5_Colab.ipynb#cell_{idx}")
