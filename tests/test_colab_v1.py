"""Unit tests for colab/v1 (encoder, D4 augmentation, replay buffer, 3-branch MCTS, notebook)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from colab.v1.config import TrainConfig, get_preset_config
from colab.v1.encoder import TAIL_MIN_VALUE, augment_d4_sample, encode_batch, encode_v1
from colab.v1.mcts import BatchedMCTS
from colab.v1.replay import ReplayBuffer, compute_discounted_returns
from sapera.core import SnakeGame
from sapera.symmetry import Symmetry, transform_grid
from sapera.types import Direction

REPO_ROOT = Path(__file__).resolve().parents[1]
V1_DIR = REPO_ROOT / "colab" / "v1"


def test_presets_and_game_config() -> None:
    smoke = get_preset_config("smoke")
    test_cfg = get_preset_config("test")
    train_cfg = get_preset_config("train")

    assert smoke.num_sims == 16
    assert test_cfg.num_sims == 50
    assert train_cfg.num_sims == 100

    gcfg = test_cfg.build_game_config()
    assert gcfg.width == 8 and gcfg.height == 8
    assert gcfg.action_mode == "relative"
    assert gcfg.num_actions == 3
    assert gcfg.enable_big_egg is True

    roundtrip = TrainConfig.from_dict(test_cfg.to_dict())
    assert roundtrip == test_cfg


def test_encoder_exact_3_channels() -> None:
    cfg = get_preset_config("test").build_game_config()
    game = SnakeGame(cfg, seed=7)
    game.set_custom_state(
        snake=[(3, 4), (3, 3), (3, 2), (4, 2), (5, 2)],
        direction=Direction.RIGHT,
        food=(6, 1),
        big_egg=(1, 5),
        big_egg_timer=25,
    )

    obs = encode_v1(game)
    assert obs.shape == (3, 8, 8)
    assert obs.dtype == np.float32

    # Channel 0: Big egg timer = 25 / 50 = 0.5 on 2x2 block, 0 elsewhere
    assert np.allclose(obs[0, 1:3, 5:7], 0.5)
    assert np.count_nonzero(obs[0]) == 4

    # Channel 1: Snake body 1.0 (head) linearly down to 0.05 (tail), 0 elsewhere
    expected_vals = np.linspace(1.0, TAIL_MIN_VALUE, 5, dtype=np.float32)
    for (r, c), expected in zip(game.snake, expected_vals):
        assert obs[1, r, c] == pytest.approx(float(expected), abs=1e-6)
    assert np.count_nonzero(obs[1]) == 5

    # Channel 2: Small egg binary 1.0 at (6, 1)
    assert obs[2, 6, 1] == 1.0
    assert np.count_nonzero(obs[2]) == 1

    # Batch encoding matches single encoding
    batch = encode_batch([game, game])
    assert batch.shape == (2, 3, 8, 8)
    assert np.array_equal(batch[0], obs)


def test_encoder_d4_equivariance() -> None:
    cfg = get_preset_config("test").build_game_config()
    game = SnakeGame(cfg, seed=11)
    game.set_custom_state(
        snake=[(2, 3), (2, 2), (3, 2), (4, 2)],
        direction=Direction.RIGHT,
        food=(7, 0),
        big_egg=(5, 5),
        big_egg_timer=30,
    )
    base_obs = encode_v1(game)
    base_pi = np.array([0.2, 0.7, 0.1], dtype=np.float32)

    for sym in Symmetry:
        t_game = game.transformed(sym)
        t_obs_game = encode_v1(t_game)
        t_obs_fn, t_pi = augment_d4_sample(base_obs, base_pi, sym)

        assert np.allclose(t_obs_game, t_obs_fn, atol=1e-6)
        assert np.allclose(transform_grid(base_obs, sym), t_obs_fn)
        if sym.is_reflection:
            assert np.allclose(t_pi, [0.2, 0.1, 0.7])
        else:
            assert np.allclose(t_pi, [0.2, 0.7, 0.1])


def test_replay_buffer_returns_and_wraparound() -> None:
    returns = compute_discounted_returns([0.0, 1.0, 0.0, 5.0], gamma=0.9)
    assert returns[3] == pytest.approx(5.0)
    assert returns[2] == pytest.approx(4.5)
    assert returns[1] == pytest.approx(1.0 + 0.9 * 4.5)
    assert returns[0] == pytest.approx(0.9 * (1.0 + 0.9 * 4.5))

    buf = ReplayBuffer(capacity=5, board_size=8)
    obs = [np.full((3, 8, 8), float(i), dtype=np.float32) for i in range(4)]
    pis = [np.array([0.5, 0.3, 0.2], dtype=np.float32) for _ in range(4)]
    buf.add_episode(obs, pis, [0.0, 0.0, 1.0, -1.0], gamma=0.99)
    assert len(buf) == 4

    # Add 3 more -> triggers wraparound, keeping capacity=5
    buf.add_episode(obs[:3], pis[:3], [1.0, 0.0, 5.0], gamma=0.99)
    assert len(buf) == 5
    assert buf.total_added == 7

    rng = np.random.default_rng(123)
    b_obs, b_pi, b_z = buf.sample(16, rng, augment_d4=True)
    assert b_obs.shape == (16, 3, 8, 8)
    assert b_pi.shape == (16, 3)
    assert b_z.shape == (16,)
    assert np.allclose(b_pi.sum(axis=1), 1.0, atol=1e-6)


def test_batched_mcts_avoids_wall_and_finds_egg() -> None:
    cfg = get_preset_config("test").build_game_config()
    game = SnakeGame(cfg, seed=99)
    # Head at top-right corner (0, 7) moving UP:
    #   action 0 (Straight = UP)    -> WALL DEATH (-1.0)
    #   action 1 (Right = RIGHT)    -> WALL DEATH (-1.0)
    #   action 2 (Left = LEFT)      -> SMALL EGG (+1.0) at (0, 6)!
    game.set_custom_state(
        snake=[(0, 7), (1, 7), (2, 7)],
        direction=Direction.UP,
        food=(0, 6),
    )

    def uniform_eval(obs_batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = obs_batch.shape[0]
        probs = np.full((n, 3), 1.0 / 3.0, dtype=np.float32)
        vals = np.zeros(n, dtype=np.float32)
        return probs, vals

    mcts = BatchedMCTS(uniform_eval, c_puct=1.5, gamma=0.99, max_depth=16, seed=42)
    trees = mcts.create_trees([game])

    # Verify MCTS clone has an isolated RNG seed
    assert trees[0].root.game is not None
    assert trees[0].root.game._rng_state != game._rng_state

    mcts.run_simulations(trees, num_sims=50, add_noise=False)
    counts = trees[0].visit_counts()
    assert int(counts.sum()) == 50
    # Action 2 (Left -> eats egg + survives) must dominate wall deaths (0, 1)
    assert counts[2] > counts[0] and counts[2] > counts[1]

    rng = np.random.default_rng(0)
    pi_greedy = trees[0].search_policy(temperature=0.0, rng=rng)
    assert int(np.argmax(pi_greedy)) == 2
    assert np.allclose(pi_greedy, [0.0, 0.0, 1.0])

    # Step real game and verify subtree resets cleanly when egg is eaten
    res = game.step(2)
    assert res.ate_food is True
    mcts.advance_tree(trees[0], 2, game, ate_any_egg=True)
    assert trees[0].root.children is None
    assert trees[0].root.visits == 0


def test_batched_mcts_subtree_reuse_on_deterministic_step() -> None:
    cfg = get_preset_config("test").build_game_config()
    game = SnakeGame(cfg, seed=55)
    game.set_custom_state(
        snake=[(4, 3), (4, 2), (4, 1)],
        direction=Direction.RIGHT,
        food=(0, 0),
    )

    def uniform_eval(obs_batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = obs_batch.shape[0]
        return np.full((n, 3), 1.0 / 3.0, dtype=np.float32), np.zeros(n, dtype=np.float32)

    mcts = BatchedMCTS(uniform_eval, seed=7)
    trees = mcts.create_trees([game])
    mcts.run_simulations(trees, num_sims=30, add_noise=False)
    pre_child_visits = int(trees[0].visit_counts()[0])
    assert pre_child_visits > 0

    res = game.step(0)  # Straight into empty (4, 4), no egg eaten
    assert not res.ate_food and not res.ate_big_egg
    mcts.advance_tree(trees[0], 0, game, ate_any_egg=False)
    # Surviving child becomes the new root keeping its prior visits
    assert trees[0].root.visits == pre_child_visits


def test_python_files_and_colab_notebook_valid_syntax() -> None:
    for py_file in sorted(V1_DIR.glob("*.py")):
        ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))

    nb_path = V1_DIR / "Sapera_v1_Colab.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 6

    for idx, cell in enumerate(code_cells):
        src_lines = [
            line for line in cell["source"] if not line.lstrip().startswith("!")
        ]
        ast.parse("".join(src_lines), filename=f"Sapera_v1_Colab.ipynb#cell_{idx}")


def test_sapera_net_if_torch_installed() -> None:
    torch = pytest.importorskip("torch")
    from colab.v1.model import build_model, load_checkpoint, save_checkpoint

    cfg = get_preset_config("test")
    model = build_model(cfg)
    assert model.count_parameters() == 450_570

    x = torch.zeros((4, 3, 8, 8), dtype=torch.float32)
    logits, val = model(x)
    assert logits.shape == (4, 3)
    assert val.shape == (4,)

    probs, vals = model.predict_np(np.zeros((4, 3, 8, 8), dtype=np.float32), "cpu")
    assert probs.shape == (4, 3)
    assert vals.shape == (4,)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)

    # Verify save/load checkpoint round-trip
    tmp = V1_DIR / "_tmp_test_ckpt.pt"
    try:
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
        save_checkpoint(tmp, model, opt, iteration=3, cfg=cfg, metrics=[{"iteration": 3}])
        m2, cfg2, it2, hist2, opt_state = load_checkpoint(tmp, device="cpu")
        assert it2 == 3
        assert cfg2.num_sims == 50
        assert hist2 == [{"iteration": 3}]
        assert opt_state is not None
        assert m2.count_parameters() == 450_570
    finally:
        if tmp.exists():
            tmp.unlink()
