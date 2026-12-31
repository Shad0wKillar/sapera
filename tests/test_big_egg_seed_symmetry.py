"""Comprehensive tests for 2x2 timed Big Egg, seeded rollouts, and D4 equivariance."""

from __future__ import annotations

import numpy as np
import pytest

from sapera import (
    Direction,
    FEATURE_DIM,
    GRID_CHANNELS,
    GameConfig,
    RewardConfig,
    SnakeEnv,
    SnakeGame,
    Symmetry,
    VectorSnakeEnv,
    compose_symmetry,
    encode_features,
    encode_grid,
    render_rgb_array,
    transform_action,
    transform_box_2x2,
    transform_coord,
    transform_direction,
    transform_grid,
    transform_policy,
)
from sapera.tui import render_tui_canvas, render_tui_frame


def test_big_egg_spawns_on_5th_normal_egg_and_gives_5_points() -> None:
    """After eating 4 normal eggs, 5th egg spawns alongside a 2x2 big egg (+5 pts)."""
    cfg = GameConfig(
        width=8,
        height=8,
        initial_length=3,
        enable_big_egg=True,
        big_egg_every=4,
        big_egg_duration_steps=10,
        big_egg_points=5,
        reward=RewardConfig(food_reward=1.0, big_egg_reward=5.0),
    )
    g = SnakeGame(cfg, seed=42)

    # Eat eggs 1, 2, 3 -> NO big egg yet
    for eat_i in range(1, 4):
        g.set_custom_state(
            snake=[(4, 3), (4, 2), (4, 1)],
            direction=Direction.RIGHT,
            food=(4, 4),
            normal_eggs_eaten=eat_i - 1,
            score=eat_i - 1,
            seed=42 + eat_i,
        )
        res = g.step(int(Direction.RIGHT))
        assert res.ate_food is True
        assert res.score == eat_i
        assert res.normal_eggs_eaten == eat_i
        assert g.big_egg is None
        assert g.big_egg_timer == 0

    # Eat egg 4 -> 5th normal egg spawns AND 2x2 big egg spawns at the exact same time!
    g.set_custom_state(
        snake=[(4, 3), (4, 2), (4, 1)],
        direction=Direction.RIGHT,
        food=(4, 4),
        normal_eggs_eaten=3,
        score=3,
        seed=99,
    )
    res4 = g.step(int(Direction.RIGHT))
    assert res4.ate_food is True
    assert res4.normal_eggs_eaten == 4
    assert res4.score == 4
    assert g.food is not None
    assert g.big_egg is not None
    assert g.big_egg_timer == 10
    assert len(g.big_egg_cells) == 4
    # Big egg must not overlap snake or normal egg
    snake_set = set(g.snake)
    for cell_rc in g.big_egg_cells:
        assert cell_rc not in snake_set
        assert cell_rc != g.food

    # Grid & feature observations expose big egg and timer ratio == 1.0
    grid = encode_grid(g)
    assert grid.shape == (GRID_CHANNELS, 8, 8)
    br, bc = g.big_egg
    assert np.allclose(grid[4, br : br + 2, bc : bc + 2], 1.0)
    assert float(grid[4].sum()) == pytest.approx(4.0)

    feat = encode_features(g)
    assert feat.shape == (FEATURE_DIM,)
    assert feat[24] == pytest.approx(1.0)
    assert feat[25] == pytest.approx(1.0)


@pytest.mark.parametrize("corner_offset", [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_eating_any_of_the_4_big_egg_cells_awards_5_points(
    corner_offset: tuple[int, int],
) -> None:
    """Entering any of the 4 cells of the 2x2 big egg eats it and awards +5 points & reward."""
    cfg = GameConfig(
        width=8,
        height=8,
        big_egg_duration_steps=10,
        big_egg_points=5,
        big_egg_growth=0,
        reward=RewardConfig(food_reward=1.0, big_egg_reward=5.0),
    )
    g = SnakeGame(cfg, seed=0)
    br, bc = 3, 3
    target_r, target_c = br + corner_offset[0], bc + corner_offset[1]

    # Position snake head one cell to the left (for left column) or right (for right column)
    if corner_offset[1] == 0:
        snake = [(target_r, target_c - 1), (target_r, target_c - 2), (target_r, target_c - 3)]
        action = Direction.RIGHT
    else:
        snake = [(target_r, target_c + 1), (target_r, target_c + 2), (target_r, target_c + 3)]
        action = Direction.LEFT

    g.set_custom_state(
        snake=snake,
        direction=action,
        food=(0, 0),
        big_egg=(br, bc),
        big_egg_timer=1,  # even on the VERY LAST tick, eating it succeeds!
        score=4,
    )
    res = g.step(int(action))
    assert res.ate_big_egg is True
    assert res.ate_food is False
    assert res.score == 9  # 4 + 5
    assert res.reward == pytest.approx(5.0)
    assert res.length == 3  # big_egg_growth=0
    assert g.big_egg is None
    assert g.big_egg_timer == 0


def test_big_egg_expires_after_timer() -> None:
    """Big egg disappears once its tick timer reaches 0."""
    cfg = GameConfig(width=8, height=8, big_egg_duration_steps=3)
    g = SnakeGame(cfg, seed=0)
    g.set_custom_state(
        snake=[(0, 2), (0, 1), (0, 0)],
        direction=Direction.RIGHT,
        food=(7, 7),
        big_egg=(4, 4),
        big_egg_timer=3,
    )
    res1 = g.step(int(Direction.RIGHT))
    assert g.big_egg == (4, 4) and res1.big_egg_timer == 2
    res2 = g.step(int(Direction.RIGHT))
    assert g.big_egg == (4, 4) and res2.big_egg_timer == 1
    res3 = g.step(int(Direction.RIGHT))
    assert g.big_egg is None and res3.big_egg_timer == 0
    assert encode_features(g)[24] == 0.0
    assert float(encode_grid(g)[4].sum()) == 0.0


def test_big_egg_skips_when_no_2x2_space_and_spawns_later_when_space_opens() -> None:
    """Endgame: no 2x2 free space -> skip cleanly; later turn with 2x2 space -> spawn again!"""
    cfg = GameConfig(width=4, height=4, big_egg_every=4, big_egg_duration_steps=10)
    g = SnakeGame(cfg, seed=5)

    # Occupy every cell except (0, 3) (food) and (2, 0), (3, 3) -> ZERO 2x2 empty squares!
    snake_packed = [
        (0, 2), (0, 1), (0, 0),
        (1, 0), (1, 1), (1, 2), (1, 3),
        (2, 3), (2, 2), (2, 1),
        (3, 1), (3, 2),
    ]
    g.set_custom_state(
        snake=snake_packed,
        direction=Direction.RIGHT,
        food=(0, 3),
        normal_eggs_eaten=3,
        score=3,
    )
    res_skip = g.step(int(Direction.RIGHT))  # eats 4th egg -> 5th spawns, NO 2x2 space
    assert res_skip.ate_food is True
    assert res_skip.normal_eggs_eaten == 4
    assert g.big_egg is None  # gracefully skipped!

    # Now simulate a later big-egg turn (7 -> 8) where a 2x2 free block IS open at (2,2)-(3,3)
    g.set_custom_state(
        snake=[(0, 2), (0, 1), (0, 0)],
        direction=Direction.RIGHT,
        food=(0, 3),
        normal_eggs_eaten=7,
        score=7,
    )
    res_spawn = g.step(int(Direction.RIGHT))
    assert res_spawn.ate_food is True
    assert res_spawn.normal_eggs_eaten == 8
    assert g.big_egg is not None  # spawns again once 2x2 space exists!
    assert g.big_egg_timer == 10


def test_endgame_normal_egg_despawns_big_egg_if_only_4_cells_left() -> None:
    """If only the 4 big-egg cells remain empty when normal egg must spawn, despawn big egg."""
    cfg = GameConfig(width=3, height=3, big_egg_every=4, big_egg_duration_steps=20)
    g = SnakeGame(cfg, seed=0)
    # 3x3 board: snake occupies 4 cells, food at (2, 0), big egg at (0, 1)-(1, 2) (4 cells)
    g.set_custom_state(
        snake=[(1, 0), (0, 0), (2, 1), (2, 2)],
        direction=Direction.DOWN,
        food=(2, 0),
        big_egg=(0, 1),
        big_egg_timer=15,
        normal_eggs_eaten=1,
    )
    res = g.step(int(Direction.DOWN))
    assert res.ate_food is True
    assert not res.won
    assert g.big_egg is None  # despawned to make room for normal egg
    assert g.food in {(0, 1), (0, 2), (1, 1), (1, 2)}


def test_seeded_fork_and_vector_load_state_to_all_10_rollouts() -> None:
    """Branching 10 games from a mid-game checkpoint with the same seed gives exact CRN rollouts."""
    cfg = GameConfig(width=8, height=8, big_egg_every=2, big_egg_duration_steps=15)
    base = SnakeGame(cfg, seed=101)
    # Advance to a mid-game state
    for a in [Direction.RIGHT, Direction.DOWN, Direction.LEFT]:
        base.step(int(a))
    checkpoint = base.get_state()

    # 1. Scalar fork: 10 games branched from checkpoint with same seed=777
    branches = base.fork(10, seed=777)
    assert len(branches) == 10
    rng = np.random.default_rng(1)
    actions = [int(a) for a in rng.integers(0, 4, size=30)]
    for a in actions:
        results = [b.step(a) for b in branches if not b.done]
        if not results:
            break
        assert all(r == results[0] for r in results)
        assert all(b.food == branches[0].food and b.big_egg == branches[0].big_egg for b in branches)

    # 2. VectorSnakeEnv: 10 parallel envs loaded from checkpoint with same seed=777
    vec = VectorSnakeEnv(num_envs=10, config=cfg, obs_mode="grid", seed=0)
    obs0, _ = vec.load_state_to_all(checkpoint, seed=777)
    ref = base.clone(seed=777)
    for i in range(10):
        np.testing.assert_allclose(obs0[i], encode_grid(ref), atol=1e-6)

    # Env 0..4 take same action sequence as ref; Env 5..9 take DIFFERENT actions.
    # Because each env has an independent SplitMix64 PRNG, env 5..9 eating food
    # MUST NOT perturb env 0..4's deterministic trajectory!
    for step_i, a in enumerate(actions):
        if ref.done:
            break
        vec_acts = [a] * 5 + [(a + 1 + step_i) % 4] * 5
        obs, rew, term, trunc, infos = vec.step(vec_acts)
        res = ref.step(a)
        for i in range(5):
            assert float(rew[i]) == pytest.approx(res.reward, abs=1e-5)
            assert bool(term[i]) == res.terminated
            assert bool(trunc[i]) == res.truncated
            if not res.done:
                np.testing.assert_allclose(obs[i], encode_grid(ref), atol=1e-6)
    vec.close()


@pytest.mark.parametrize("sym", list(Symmetry))
@pytest.mark.parametrize("action_mode", ["absolute", "relative"])
def test_full_d4_symmetry_equivariance_with_same_seed(
    sym: Symmetry, action_mode: str
) -> None:
    """Running a flipped/rotated game with the SAME seed is 100% equivariant across all spawns!"""
    cfg_base = GameConfig(
        width=7,
        height=7,
        initial_length=3,
        enable_big_egg=True,
        big_egg_every=2,  # trigger big eggs frequently!
        big_egg_duration_steps=12,
        action_mode=action_mode,
        randomize_start=True,
    )
    cfg_sym = GameConfig(
        width=7,
        height=7,
        initial_length=3,
        enable_big_egg=True,
        big_egg_every=2,
        big_egg_duration_steps=12,
        symmetry=int(sym),
        action_mode=action_mode,
        randomize_start=True,
    )
    g0 = SnakeGame(cfg_base, seed=2026)
    gk = SnakeGame(cfg_sym, seed=2026)

    def _assert_equivariant(a: SnakeGame, b: SnakeGame, s: Symmetry) -> None:
        h, w = a.height, a.width
        assert b.snake == tuple(transform_coord(r, c, h, w, s) for r, c in a.snake)
        assert b.direction == transform_direction(a.direction, s)
        if a.food is None:
            assert b.food is None
        else:
            assert b.food == transform_coord(a.food[0], a.food[1], h, w, s)
        if a.big_egg is None:
            assert b.big_egg is None
        else:
            assert b.big_egg == transform_box_2x2(a.big_egg[0], a.big_egg[1], h, w, s)
        assert b.big_egg_timer == a.big_egg_timer
        assert b.score == a.score
        np.testing.assert_allclose(
            encode_grid(b), transform_grid(encode_grid(a), s), atol=1e-6
        )

    _assert_equivariant(g0, gk, sym)

    # Play a smart greedy-to-food policy for 80 steps so MULTIPLE normal eggs & big eggs spawn!
    for _ in range(80):
        if g0.done:
            break
        # Pick safe action closest to food in g0
        safe = np.flatnonzero(g0.safe_action_mask())
        if safe.size == 0:
            act0 = 0
        else:
            best_a = int(safe[0])
            best_d = 999
            fr, fc = g0.food or (0, 0)
            for a_cand in safe:
                d_eff = g0.resolve_direction(int(a_cand))
                dr, dc = [(-1, 0), (0, 1), (1, 0), (0, -1)][int(d_eff)]
                nr, nc = g0.head[0] + dr, g0.head[1] + dc
                dist = abs(nr - fr) + abs(nc - fc)
                if dist < best_d:
                    best_d = dist
                    best_a = int(a_cand)
            act0 = best_a

        act_k = transform_action(act0, sym, action_mode)
        r0 = g0.step(act0)
        rk = gk.step(act_k)
        assert r0 == rk
        _assert_equivariant(g0, gk, sym)

    # Also test mid-game transformed() + chained composition!
    g_mid = SnakeGame(cfg_base, seed=333)
    for _ in range(5):
        safe = np.flatnonzero(g_mid.safe_action_mask())
        if safe.size == 0 or g_mid.done:
            break
        g_mid.step(int(safe[0]))
    if not g_mid.done:
        g_mid_t = g_mid.transformed(sym)
        _assert_equivariant(g_mid, g_mid_t, sym)
        for _ in range(15):
            if g_mid.done:
                break
            safe = np.flatnonzero(g_mid.safe_action_mask())
            a0 = int(safe[0]) if safe.size > 0 else 0
            ak = transform_action(a0, sym, action_mode)
            assert g_mid.step(a0) == g_mid_t.step(ak)
            _assert_equivariant(g_mid, g_mid_t, sym)


def test_transform_policy_and_compose_symmetry() -> None:
    probs_abs = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
    probs_rel = np.array([0.5, 0.3, 0.2], dtype=np.float32)
    for sym in Symmetry:
        # Round-trip via inverse must recover original policy exactly
        p_t = transform_policy(probs_abs, sym, "absolute")
        np.testing.assert_allclose(
            transform_policy(p_t, sym.inverse, "absolute"), probs_abs
        )
        for a in range(4):
            a_t = transform_action(a, sym, "absolute")
            assert p_t[a_t] == pytest.approx(probs_abs[a])

        pr_t = transform_policy(probs_rel, sym, "relative")
        np.testing.assert_allclose(
            transform_policy(pr_t, sym.inverse, "relative"), probs_rel
        )
        assert compose_symmetry(sym.inverse, sym) == Symmetry.IDENTITY


def test_vector_env_bit_for_bit_parity_with_big_egg_and_symmetries() -> None:
    """VectorSnakeEnv with per-env symmetries & big eggs matches SnakeGame bit-for-bit."""
    cfg = GameConfig(
        width=6,
        height=6,
        initial_length=3,
        enable_big_egg=True,
        big_egg_every=2,
        big_egg_duration_steps=8,
        randomize_start=True,
    )
    syms = list(range(8))
    seeds = [100 + i for i in range(8)]
    vec = VectorSnakeEnv(num_envs=8, config=cfg, obs_mode="dict", seed=0)
    obs, _ = vec.reset(seed=seeds, symmetries=syms)

    refs = [
        SnakeGame(
            GameConfig(
                width=6,
                height=6,
                initial_length=3,
                enable_big_egg=True,
                big_egg_every=2,
                big_egg_duration_steps=8,
                symmetry=s,
                randomize_start=True,
            ),
            seed=sd,
        )
        for s, sd in zip(syms, seeds)
    ]

    for i, g in enumerate(refs):
        np.testing.assert_allclose(obs["grid"][i], encode_grid(g), atol=1e-6)
        np.testing.assert_allclose(obs["features"][i], encode_features(g), atol=1e-6)

    rng = np.random.default_rng(55)
    for _ in range(120):
        acts = []
        for g in refs:
            safe = np.flatnonzero(g.safe_action_mask())
            if safe.size > 0 and rng.random() < 0.9:
                acts.append(int(safe[rng.integers(0, safe.size)]))
            else:
                acts.append(int(rng.integers(0, 4)))

        obs, rew, term, trunc, infos = vec.step(acts)
        for i, g in enumerate(refs):
            res = g.step(acts[i])
            assert float(rew[i]) == pytest.approx(res.reward, abs=1e-5)
            assert bool(term[i]) == res.terminated
            assert bool(trunc[i]) == res.truncated
            assert int(infos["score"][i]) == res.score
            assert bool(infos["ate_big_egg"][i]) == res.ate_big_egg
            assert int(infos["big_egg_timer"][i]) == res.big_egg_timer
            if res.done:
                # Reset ref without passing seed so it continues the EXACT same PRNG stream!
                g.reset()
            np.testing.assert_allclose(obs["grid"][i], encode_grid(g), atol=1e-6)
            np.testing.assert_allclose(obs["features"][i], encode_features(g), atol=1e-6)
    vec.close()


def test_renderers_draw_active_big_egg_cleanly() -> None:
    cfg = GameConfig(width=8, height=8, big_egg_duration_steps=20)
    g = SnakeGame(cfg, seed=0)
    g.set_custom_state(
        snake=[(1, 3), (1, 2), (1, 1)],
        direction=Direction.RIGHT,
        food=(0, 7),
        big_egg=(4, 4),
        big_egg_timer=12,
    )
    rgb = render_rgb_array(g, cell_size=16)
    assert rgb.shape == (128, 128, 3) and rgb.dtype == np.uint8

    tui_canvas = render_tui_canvas(g, cell_px=6, phase=0.2)
    assert tui_canvas.shape == (48, 48, 3)
    tui_frame = render_tui_frame(g, best_score=5, fps=10.0, term_size=(90, 40))
    assert "BIG EGG +5" in tui_frame
    assert "1.2s" in tui_frame

    ascii_art = g.render_ascii()
    assert "B" in ascii_art and "BigEgg: 12t" in ascii_art

    env = SnakeEnv(cfg, obs_mode="grid")
    env.reset(seed=0, options={"symmetry": int(Symmetry.FLIP_H)})
    assert env.game.symmetry == Symmetry.FLIP_H
    env.close()
