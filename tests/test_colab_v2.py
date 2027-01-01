"""Unit tests for Sapera v2 (exact trap detector, midgame curriculum, trap-aware MCTS, notebook)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from colab.v2.config import V2TrainConfig, get_v2_preset_config
from colab.v2.harvest import load_midgame_pool, sample_curriculum_game, save_midgame_pool
from colab.v2.mcts import TrapAwareBatchedMCTS
from colab.v2.trap import analyze_pocket, is_trapped_no_escape
from sapera.core import SnakeGame
from sapera.types import Direction, GameConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
V2_DIR = REPO_ROOT / "colab" / "v2"


def test_trap_detector_escapable_vs_trapped_case1_case2() -> None:
    cfg = GameConfig(width=6, height=6, action_mode="relative", enable_big_egg=False)

    # Case 1 (Escapable): Tail is OUTSIDE the 5-cell pocket, BUT door (3,0) has ttv=3 <= |R|=5!
    g_safe = SnakeGame(cfg, seed=1)
    g_safe.set_custom_state(
        snake=[
            (0, 1), (0, 2), (0, 3), (0, 4), (1, 4), (1, 3),
            (1, 2), (2, 2), (3, 2), (3, 1), (3, 0), (4, 0), (4, 1),
        ],
        direction=Direction.LEFT,
        food=(5, 5),
    )
    a_safe = analyze_pocket(g_safe)
    assert a_safe.is_split is True
    assert a_safe.tail_adjacent is False
    assert a_safe.reachable_empty == 5
    assert a_safe.min_boundary_ttv == 3
    assert a_safe.trapped is False

    # Case 2 (Truly trapped): Same 5-cell pocket, tail outside, fastest wall has ttv=6 > |R|=5!
    g_trap = SnakeGame(cfg, seed=1)
    g_trap.set_custom_state(
        snake=[
            (0, 1), (0, 2), (1, 2), (2, 2), (3, 2), (3, 1),
            (3, 0), (4, 0), (4, 1), (4, 2), (4, 3), (4, 4),
        ],
        direction=Direction.LEFT,
        food=(5, 5),
    )
    a_trap = analyze_pocket(g_trap)
    assert a_trap.is_split is True
    assert a_trap.tail_adjacent is False
    assert a_trap.reachable_empty == 5
    assert a_trap.min_boundary_ttv == 6
    assert a_trap.trapped is True
    assert is_trapped_no_escape(g_trap) is True


def test_trap_detector_vacating_tail_at_zero_empty() -> None:
    # Head has 0 adjacent empty cells, but tail is directly adjacent and vacates (L > 2, pending=0) -> NOT trapped!
    cfg = GameConfig(width=4, height=4, action_mode="relative", enable_big_egg=False)
    g = SnakeGame(cfg, seed=1)
    # 2x2 closed loop in top-left corner: head (0,0), (0,1), (1,1), tail (1,0) -> adjacent to head!
    g.set_custom_state(
        snake=[(0, 0), (0, 1), (1, 1), (1, 0)],
        direction=Direction.UP,
        food=(3, 3),
    )
    # Still has empty cells outside (0,0) isn't blocked on (0,2)? Wait: (0,0) neighbors are (0,1) and (1,0) — BOTH occupied!
    a = analyze_pocket(g)
    assert a.reachable_empty == 0
    assert a.tail_adjacent is True
    assert a.trapped is False

    # Same loop with pending_growth=1 -> tail does NOT vacate -> TRAPPED!
    g.set_custom_state(
        snake=[(0, 0), (0, 1), (1, 1), (1, 0)],
        direction=Direction.UP,
        food=(3, 3),
        pending_growth=1,
    )
    assert is_trapped_no_escape(g) is True


def test_trap_detector_catches_all_v1_failure_cases_early() -> None:
    diag_path = REPO_ROOT / "checkpoints" / "v1_train" / "eval_diagnostics.json"
    if not diag_path.exists():
        pytest.skip("v1 eval_diagnostics.json not present locally")

    diag = json.loads(diag_path.read_text(encoding="utf-8"))
    cfg = get_v2_preset_config("train").build_eval_game_config()
    failures = diag["mcts_k100"]["failures"]
    assert len(failures) == 9

    for f in failures:
        trapped_flags = []
        for snap in f["trace"]:
            g = SnakeGame(cfg, seed=1)
            g.set_custom_state(
                snake=[tuple(rc) for rc in snap["snake"]],
                direction=Direction(snap["direction"]),
                food=tuple(snap["food"]) if snap["food"] is not None else None,
                big_egg=tuple(snap["big_egg"]) if snap["big_egg"] is not None else None,
                big_egg_timer=snap["big_egg_timer"],
            )
            trapped_flags.append(is_trapped_no_escape(g))
        # Every single v1 failure must be flagged trapped at least 5+ steps before death!
        assert trapped_flags[-1] is True
        assert sum(trapped_flags) >= 8, f"Seed {f['seed']} flags={trapped_flags}"


def test_trap_aware_mcts_avoids_sealed_pocket() -> None:
    cfg = GameConfig(width=6, height=6, action_mode="relative", enable_big_egg=False)
    # Snake head at (0, 2) moving UP? Better: head at (1, 2) moving UP toward (0, 2):
    #   - Going LEFT (action 2) into (1, 1) seals it into a doomed 5-cell pocket? Let's make an exact 1-move choice:
    #   Put head at (0, 2) facing LEFT ->
    #     Straight (0) = (0, 1) enters doomed 5-cell pocket (Case 2)!
    #     Left     (2) = (1, 2) blocked by body
    #     Wait: let's have Straight (0) enter doomed pocket and Right (1) go to wide open space!
    # Head (1,2) facing LEFT:
    #   Straight (0) -> (1,1) [sealed pocket of 4 cells!]
    #   Right    (1) -> (0,2) [open board of 18+ cells!]
    #   Left     (2) -> (2,2) [body death]
    # Body: (1,2)->(2,2)->(2,1)->(2,0)->(3,0)->(3,1)->(3,2)->(3,3)->(3,4)->(3,5)->(4,5)->(5,5)
    # Wait: if head moves to (1,1), (0,2) is still empty so pocket isn't sealed unless (0,2) is open vs (0,1)...
    # Even simpler: place head at (0,2) facing DOWN? No, head at (0,1) facing RIGHT:
    #   body at (1,1)? No, use Case 2 shifted 1 step earlier!
    #   Start head at (0,2) facing LEFT, body (1,2),(2,2),(3,2),(3,1),(3,0),(4,0),(4,1),(4,2),(4,3),(4,4),(4,5)
    #   Then from (0,2) facing LEFT:
    #     action 0 (Straight -> (0,1)): seals top-left 5-cell pocket (min_ttv=7 > 5 -> TRAPPED!)
    #     action 1 (Right    -> wall):  WALL DEATH (-1)
    #     Wait: put head at (1,2) facing LEFT? No, put head at (0,2) facing UP? No, (0,2) facing DOWN is into body.
    #   Put head at (0,3) facing LEFT? No, put head at (0,2) with body starting at (1,2) and head facing UP ->
    #     Straight = wall (-1), Left = (0,1) [TRAPPED -10!], Right = (0,3) [OPEN BOARD! 0 penalty!]
    g = SnakeGame(cfg, seed=7)
    g.set_custom_state(
        snake=[
            (0, 2), (1, 2), (2, 2), (3, 2), (3, 1), (3, 0),
            (4, 0), (4, 1), (4, 2), (4, 3), (4, 4), (4, 5),
        ],
        direction=Direction.UP,
        food=(0, 0),  # Bait food inside the trap!
    )
    assert is_trapped_no_escape(g) is False
    g_left = g.clone()
    g_left.step(2)  # Left -> (0, 1) seals 5-cell pocket!
    assert is_trapped_no_escape(g_left) is True
    g_right = g.clone()
    g_right.step(1)  # Right -> (0, 3) stays open!
    assert is_trapped_no_escape(g_right) is False

    # Optimistic dummy NN (just like v1's blind Value Head predicting +16 everywhere!)
    def optimistic_eval(obs_batch: np.ndarray):
        n = obs_batch.shape[0]
        return np.full((n, 3), 1.0 / 3.0, dtype=np.float32), np.full(n, 16.0, dtype=np.float32)

    mcts_trap = TrapAwareBatchedMCTS(
        optimistic_eval,
        use_trap_penalty=True,
        trap_penalty=-10.0,
        use_d4_eval=False,
        seed=42,
    )
    trees = mcts_trap.create_trees([g])
    mcts_trap.run_simulations(trees, num_sims=40, add_noise=False)
    counts = trees[0].visit_counts()
    # Right (open board, action 1) MUST beat Left (trapped pocket, action 2) and Straight (wall, action 0)!
    assert counts[1] > counts[2] and counts[1] > counts[0]


def test_curriculum_sampler_and_v1_guard(tmp_path: Path) -> None:
    cfg = get_v2_preset_config("smoke")
    train_cfg = cfg.build_train_game_config()
    g0 = SnakeGame(cfg.build_eval_game_config(), seed=12)
    pool = [g0.get_state()]
    pool_path = save_midgame_pool(pool, tmp_path / "pool.pkl")
    loaded = load_midgame_pool(pool_path)
    assert len(loaded) == 1

    rng = np.random.default_rng(0)
    mid_count = 0
    for _ in range(40):
        sg, is_mid = sample_curriculum_game(train_cfg, loaded, midgame_ratio=0.75, rng=rng)
        assert sg.config.reward.death_reward == cfg.train_death_reward
        if is_mid:
            mid_count += 1
    assert 15 <= mid_count <= 38

    # Safety guard must refuse writing to v1 folders
    bad_cfg = V2TrainConfig(checkpoint_dir="checkpoints/v1_train")
    with pytest.raises(ValueError, match="never write to a v1 folder"):
        bad_cfg.validate_v1_untouched()


def test_v2_syntax_and_notebook_valid() -> None:
    for py_file in sorted(V2_DIR.glob("*.py")):
        ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))

    nb_path = V2_DIR / "Sapera_v2_Colab.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    for idx, cell in enumerate(c for c in nb["cells"] if c["cell_type"] == "code"):
        src_lines = [line for line in cell["source"] if not line.lstrip().startswith("!")]
        ast.parse("".join(src_lines), filename=f"Sapera_v2_Colab.ipynb#cell_{idx}")
