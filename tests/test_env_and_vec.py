"""Tests for observations, Gymnasium SnakeEnv compliance, VectorSnakeEnv parity, and rendering."""

from __future__ import annotations

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from sapera import (
    DeathReason,
    Direction,
    FEATURE_DIM,
    GRID_CHANNELS,
    GameConfig,
    InputBuffer,
    RewardConfig,
    SnakeEnv,
    SnakeGame,
    VectorSnakeEnv,
    encode_features,
    encode_grid,
    render_rgb_array,
)


@pytest.mark.parametrize("obs_mode", ["grid", "features", "dict", "rgb"])
@pytest.mark.parametrize("action_mode", ["absolute", "relative"])
def test_gymnasium_check_env_passes(obs_mode: str, action_mode: str) -> None:
    cfg = GameConfig(width=6, height=6, action_mode=action_mode)
    env = SnakeEnv(config=cfg, obs_mode=obs_mode, rgb_cell_size=8)
    check_env(env, skip_render_check=True)
    env.close()


def test_observations_valid_on_win_when_food_is_none() -> None:
    """Grid, features, dict, and RGB render must not crash when food is None (100% full)."""
    cfg = GameConfig(width=2, height=2, initial_length=2)
    game = SnakeGame(cfg, seed=0)
    game.set_custom_state(
        snake=[(0, 0), (0, 1), (1, 1)],
        direction=Direction.LEFT,
        food=(1, 0),
    )
    res = game.step(int(Direction.DOWN))
    assert res.won and game.food is None

    grid = encode_grid(game)
    assert grid.shape == (GRID_CHANNELS, 2, 2)
    assert np.all(grid[3] == 0.0)
    assert np.isfinite(grid).all()

    feat = encode_features(game)
    assert feat.shape == (FEATURE_DIM,)
    assert np.isfinite(feat).all()
    assert np.all(feat >= -1.0) and np.all(feat <= 1.0)
    assert feat[22] == pytest.approx(1.0)  # 100% board fill
    assert np.all(feat[7:13] == 0.0)  # food features gracefully zeroed

    rgb = render_rgb_array(game, cell_size=12)
    assert rgb.shape == (24, 24, 3) and rgb.dtype == np.uint8


def test_feature_danger_and_clearance_vacating_tail_accuracy() -> None:
    cfg = GameConfig(width=4, height=4)
    g = SnakeGame(cfg, seed=0)
    # Head at (1,1) facing LEFT; tail at (2,1) is to the LEFT of heading!
    # With heading=LEFT: straight=(1,0) empty, right=(0,1) empty, left=(2,1)=vacating tail (SAFE!)
    g.set_custom_state(
        snake=[(1, 1), (1, 2), (2, 2), (2, 1)],
        direction=Direction.LEFT,
        food=(0, 0),
    )
    feat = encode_features(g)
    assert feat[0] == 0.0  # straight safe
    assert feat[1] == 0.0  # right safe
    assert feat[2] == 0.0  # left (vacating tail!) MUST be reported SAFE
    assert feat[21] > 0.0  # relative left clearance > 0

    # With pending_growth=1, tail does NOT vacate -> left MUST be reported DANGEROUS
    g.set_custom_state(
        snake=[(1, 1), (1, 2), (2, 2), (2, 1)],
        direction=Direction.LEFT,
        food=(0, 0),
        pending_growth=1,
    )
    feat_grow = encode_features(g)
    assert feat_grow[2] == 1.0
    assert feat_grow[21] == 0.0


@pytest.mark.parametrize("action_mode", ["absolute", "relative"])
@pytest.mark.parametrize("obs_mode", ["grid", "features", "dict"])
def test_vector_env_exact_parity_with_core_game(action_mode: str, obs_mode: str) -> None:
    """Verify VectorSnakeEnv matches SnakeGame step-for-step across rewards, obs, and resets."""
    rcfg = RewardConfig(
        food_reward=1.5,
        death_reward=-1.0,
        win_reward=4.0,
        step_penalty=-0.02,
        distance_shaping_scale=0.5,
    )
    cfg = GameConfig(
        width=6,
        height=5,
        initial_length=3,
        growth_per_food=2,
        action_mode=action_mode,
        max_steps_without_food=25,
        reward=rcfg,
    )
    n = 8
    vec = VectorSnakeEnv(num_envs=n, config=cfg, obs_mode=obs_mode, seed=42)
    obs, infos = vec.reset(seed=42)

    # Create reference SnakeGame instances initialized identically to each vector env
    refs: list[SnakeGame] = []
    for i in range(n):
        g = SnakeGame(cfg, seed=0)
        # Reconstruct exact snake head->tail from vec state
        w = cfg.width
        L = int(vec._lengths[i])
        hp = int(vec._head_ptr[i])
        area = cfg.area
        snake = [divmod(int(vec._body_ring[i, (hp - k) % area]), w) for k in range(L)]
        food = divmod(int(vec._food[i]), w)
        g.set_custom_state(snake=snake, direction=Direction(int(vec._direction[i])), food=food)
        refs.append(g)

    def _compare_obs(v_obs: object, env_i: int, ref_game: SnakeGame) -> None:
        if obs_mode == "grid":
            np.testing.assert_allclose(v_obs[env_i], encode_grid(ref_game), atol=1e-6)
        elif obs_mode == "features":
            np.testing.assert_allclose(v_obs[env_i], encode_features(ref_game), atol=1e-6)
        else:
            np.testing.assert_allclose(v_obs["grid"][env_i], encode_grid(ref_game), atol=1e-6)
            np.testing.assert_allclose(
                v_obs["features"][env_i], encode_features(ref_game), atol=1e-6
            )
            np.testing.assert_array_equal(
                v_obs["action_mask"][env_i], ref_game.action_mask().astype(np.int8)
            )

    for i in range(n):
        _compare_obs(obs, i, refs[i])

    rng = np.random.default_rng(123)
    for _ in range(150):
        actions = rng.integers(0, cfg.num_actions, size=n, dtype=np.int32)
        obs, rewards, term, trunc, infos = vec.step(actions)
        done = term | trunc

        final_map: dict[int, int] = {}
        if "final_observation_indices" in infos:
            for pos, env_i in enumerate(infos["final_observation_indices"]):
                final_map[int(env_i)] = pos

        for i in range(n):
            res = refs[i].step(int(actions[i]))
            assert float(rewards[i]) == pytest.approx(res.reward, abs=1e-5)
            assert bool(term[i]) == res.terminated
            assert bool(trunc[i]) == res.truncated
            assert int(infos["score"][i]) == res.score
            assert int(infos["length"][i]) == res.length
            assert int(infos["steps"][i]) == res.steps
            assert bool(infos["won"][i]) == res.won
            assert int(infos["death_reason"][i]) == int(res.death_reason)

            if res.done:
                assert i in final_map
                # Sync food isn't needed on done; verify final_observation matches terminal ref
                _compare_obs(infos["final_observation"], final_map[i], refs[i])
                # Resync ref[i] to the newly auto-reset vec env[i]
                w, area = cfg.width, cfg.area
                L = int(vec._lengths[i])
                hp = int(vec._head_ptr[i])
                snake = [
                    divmod(int(vec._body_ring[i, (hp - k) % area]), w) for k in range(L)
                ]
                food = divmod(int(vec._food[i]), w)
                refs[i].set_custom_state(
                    snake=snake, direction=Direction(int(vec._direction[i])), food=food
                )
            else:
                # If ate food, sync randomly spawned food cell from vec to ref
                if res.ate_food and vec._food[i] >= 0:
                    w = cfg.width
                    refs[i].set_custom_state(
                        snake=refs[i].snake,
                        direction=refs[i].direction,
                        food=divmod(int(vec._food[i]), w),
                        score=refs[i].score,
                        steps=refs[i].steps,
                        steps_since_food=refs[i].steps_since_food,
                        pending_growth=refs[i].pending_growth,
                    )
            _compare_obs(obs, i, refs[i])


def test_vector_env_board_full_win_and_auto_reset() -> None:
    cfg = GameConfig(width=2, height=2, initial_length=2)
    vec = VectorSnakeEnv(num_envs=2, config=cfg, obs_mode="features", seed=0)
    vec.set_env_state(
        0,
        snake=[(0, 0), (0, 1), (1, 1)],
        direction=Direction.LEFT,
        food=(1, 0),
        score=1,
    )
    obs, rewards, term, trunc, infos = vec.step([int(Direction.DOWN), int(Direction.RIGHT)])
    assert bool(term[0]) is True
    assert bool(trunc[0]) is False
    assert bool(infos["won"][0]) is True
    assert int(infos["length"][0]) == 4
    assert float(rewards[0]) == pytest.approx(cfg.reward.food_reward + cfg.reward.win_reward)
    # Final observation captured winning state (100% fill)
    final_obs = infos["final_observation"]
    assert final_obs[0, 22] == pytest.approx(1.0)
    # Env 0 has been cleanly auto-reset to initial_length=2
    assert int(vec._lengths[0]) == 2
    assert obs[0, 22] == pytest.approx(2.0 / 4.0)


def test_vector_env_high_batch_stress_rollout() -> None:
    """Stress-test 256 parallel envs across 200 steps (~51,200 transitions) checking invariants."""
    cfg = GameConfig(width=8, height=8, randomize_start=True, max_steps_without_food=60)
    vec = VectorSnakeEnv(num_envs=256, config=cfg, obs_mode="grid", seed=7)
    rng = np.random.default_rng(7)
    total_dones = 0
    for _ in range(200):
        masks = vec.action_masks()
        assert masks.shape == (256, 4)
        actions = rng.integers(0, 4, size=256, dtype=np.int32)
        obs, rewards, term, trunc, infos = vec.step(actions)
        assert obs.shape == (256, GRID_CHANNELS, 8, 8)
        assert np.isfinite(obs).all()
        assert np.isfinite(rewards).all()
        assert np.all(vec._lengths + vec._empty_count == 64)
        total_dones += int((term | trunc).sum())
    assert total_dones > 100


def test_input_buffer_prevents_fast_double_tap_suicide() -> None:
    """Moving RIGHT, rapid UP then LEFT queues [UP, LEFT] cleanly across 2 ticks."""
    buf = InputBuffer(max_len=2)
    assert buf.push(Direction.UP, current_heading=Direction.RIGHT, snake_length=4) is True
    assert buf.push(Direction.LEFT, current_heading=Direction.RIGHT, snake_length=4) is True
    # Third key dropped while buffer full
    assert buf.push(Direction.DOWN, current_heading=Direction.RIGHT, snake_length=4) is False

    # Tick 1 executes UP (valid turn from RIGHT)
    assert buf.pop_action(Direction.RIGHT) == Direction.UP
    # Tick 2 executes LEFT (valid turn from UP — no neck collision!)
    assert buf.pop_action(Direction.UP) == Direction.LEFT
    # Tick 3 continues LEFT
    assert buf.pop_action(Direction.LEFT) == Direction.LEFT

    # Direct opposite when empty is rejected
    assert buf.push(Direction.RIGHT, current_heading=Direction.LEFT, snake_length=4) is False
    # Duplicate of current heading when empty is rejected
    assert buf.push(Direction.LEFT, current_heading=Direction.LEFT, snake_length=4) is False


def test_env_ansi_and_rgb_array_render() -> None:
    env = SnakeEnv(GameConfig(width=6, height=5), render_mode="ansi")
    env.reset(seed=0)
    ascii_out = env.render()
    assert isinstance(ascii_out, str) and "Score: 0" in ascii_out
    env.close()

    env_rgb = SnakeEnv(GameConfig(width=6, height=5), render_mode="rgb_array", render_cell_size=12)
    env_rgb.reset(seed=0)
    frame = env_rgb.render()
    assert isinstance(frame, np.ndarray) and frame.shape == (60, 72, 3) and frame.dtype == np.uint8
    env_rgb.close()
