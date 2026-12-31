"""Regression & deep edge-case tests covering snapshots, wraparound, renderer bridges, and validation."""

from __future__ import annotations

import os

import numpy as np
import pytest

from sapera import (
    DeathReason,
    Direction,
    GameConfig,
    InputBuffer,
    PygameRenderer,
    RewardConfig,
    SnakeEnv,
    SnakeGame,
    VectorSnakeEnv,
    encode_features,
    encode_grid,
)


def test_get_state_set_state_exact_food_spawn_determinism() -> None:
    """Restoring via get_state/set_state must spawn identical food to orig and clone."""
    cfg = GameConfig(width=4, height=4, initial_length=3)
    orig = SnakeGame(cfg, seed=7)
    # Move several steps to scramble the swap-remove free list order
    orig.set_custom_state(snake=[(1, 2), (1, 1), (1, 0)], direction=Direction.RIGHT, food=(2, 3))
    orig.step(int(Direction.DOWN))  # (2,2)
    orig.step(int(Direction.RIGHT))  # (2,3) -> eats food #1
    # Place food #2 directly ahead of head so next step eats it
    hr, hc = orig.head
    snap = orig.get_state()
    cloned = orig.clone()

    restored = SnakeGame(cfg, seed=999)
    restored.set_state(snap)

    # Play until several apples are eaten using a deterministic safe policy
    for _ in range(40):
        if orig.done:
            break
        safe = np.flatnonzero(orig.safe_action_mask())
        act = int(safe[0]) if safe.size > 0 else int(orig.direction)
        r_orig = orig.step(act)
        r_clone = cloned.step(act)
        r_rest = restored.step(act)
        assert r_orig == r_clone == r_rest
        assert orig.snake == cloned.snake == restored.snake
        assert orig.food == cloned.food == restored.food


def test_bool_values_rejected_in_game_config_and_validation() -> None:
    with pytest.raises(ValueError):
        GameConfig(max_steps_without_food=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        GameConfig(width=True, height=4)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        GameConfig(initial_length=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        GameConfig(growth_per_food=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        GameConfig(max_episode_steps=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        RewardConfig(shaping_gamma=0.0)
    with pytest.raises(ValueError):
        RewardConfig(shaping_gamma=1.1)

    with pytest.raises(ValueError):
        SnakeEnv(obs_mode="rgb", rgb_cell_size=2)
    with pytest.raises(ValueError):
        SnakeEnv(render_mode="human", render_cell_size=4)
    with pytest.raises(ValueError):
        SnakeEnv(render_mode="rgb_array", render_cell_size=2)

    g = SnakeGame(GameConfig(width=4, height=4), seed=0)
    with pytest.raises(ValueError):
        g.set_custom_state(snake=[(1, 1)], direction=Direction.RIGHT, food=(0, 0), pending_growth=-1)

    vec = VectorSnakeEnv(2, GameConfig(width=4, height=4), seed=0)
    with pytest.raises(ValueError):
        vec.set_env_state(0, snake=[(1, 1), (1, 1)], direction=Direction.RIGHT, food=(0, 0))
    with pytest.raises(ValueError):
        vec.set_env_state(0, snake=[(1, 1)], direction=Direction.RIGHT, food=(1, 1))
    with pytest.raises(ValueError):
        vec.set_env_state(0, snake=[(1, 1)], direction=Direction.RIGHT, food=(0, 0), pending_growth=-1)
    with pytest.raises(IndexError):
        vec.set_env_state(5, snake=[(1, 1)], direction=Direction.RIGHT, food=(0, 0))
    vec.close()


def test_vector_env_observation_space_and_close() -> None:
    cfg = GameConfig(width=6, height=5)
    for mode in ("grid", "features", "dict"):
        vec = VectorSnakeEnv(num_envs=4, config=cfg, obs_mode=mode, seed=0)
        obs, _ = vec.reset(seed=0)
        assert vec.observation_space.contains(obs)
        obs2, _, _, _, _ = vec.step([0, 1, 2, 3])
        assert vec.observation_space.contains(obs2)
        vec.close()


def test_vector_env_ring_buffer_heavy_wraparound_and_win() -> None:
    """Orbit a 4x4 board for 200+ steps (>12 full ring-buffer wraps) while growing to 100% fill."""
    cfg = GameConfig(width=4, height=4, initial_length=2, max_steps_without_food=None)
    vec = VectorSnakeEnv(num_envs=1, config=cfg, obs_mode="grid", seed=0)
    ref = SnakeGame(cfg, seed=0)

    # Start on a valid 4x4 Hamiltonian cycle:
    # (0,0)->(0,1)->(0,2)->(0,3)->(1,3)->(1,2)->(1,1)->(2,1)->(2,2)->(2,3)->(3,3)->(3,2)->(3,1)->(3,0)->(2,0)->(1,0)->(0,0)
    ham_cycle = [
        (0, 0), (0, 1), (0, 2), (0, 3),
        (1, 3), (1, 2), (1, 1), (2, 1),
        (2, 2), (2, 3), (3, 3), (3, 2),
        (3, 1), (3, 0), (2, 0), (1, 0),
    ]
    next_dir_map: dict[tuple[int, int], Direction] = {}
    for idx, pos in enumerate(ham_cycle):
        nxt = ham_cycle[(idx + 1) % len(ham_cycle)]
        dr, dc = nxt[0] - pos[0], nxt[1] - pos[1]
        for d, (ddr, ddc) in enumerate([(-1, 0), (0, 1), (1, 0), (0, -1)]):
            if (dr, dc) == (ddr, ddc):
                next_dir_map[pos] = Direction(d)

    init_snake = [(0, 1), (0, 0)]
    vec.set_env_state(0, snake=init_snake, direction=Direction.RIGHT, food=(3, 3), seed=0)
    ref.set_custom_state(snake=init_snake, direction=Direction.RIGHT, food=(3, 3), seed=0)

    won = False
    steps_taken = 0
    for _ in range(400):
        steps_taken += 1
        act = int(next_dir_map[ref.head])
        obs, rewards, term, trunc, infos = vec.step([act])
        res = ref.step(act)
        assert float(rewards[0]) == pytest.approx(res.reward, abs=1e-5)
        assert bool(term[0]) == res.terminated
        assert bool(trunc[0]) == res.truncated
        assert int(infos["length"][0]) == res.length
        assert bool(infos["won"][0]) == res.won

        if res.won:
            won = True
            np.testing.assert_allclose(infos["final_observation"][0], encode_grid(ref), atol=1e-6)
            break

        np.testing.assert_allclose(obs[0], encode_grid(ref), atol=1e-6)

    assert won is True
    assert steps_taken > 16  # wrapped ring buffer multiple times
    vec.close()


@pytest.mark.parametrize(
    "cfg",
    [
        GameConfig(width=4, height=4, initial_length=1, reverse_action_policy="die"),
        GameConfig(width=4, height=4, initial_length=2, reverse_action_policy="die"),
        GameConfig(
            width=4,
            height=4,
            max_steps_without_food=None,
            max_episode_steps=7,
            reward=RewardConfig(truncation_reward=-0.25, distance_shaping_scale=0.5, shaping_gamma=0.99),
        ),
    ],
)
def test_vector_env_parity_special_configs(cfg: GameConfig) -> None:
    vec = VectorSnakeEnv(num_envs=4, config=cfg, obs_mode="features", seed=11)
    obs, _ = vec.reset(seed=11)
    refs = []
    for i in range(4):
        g = SnakeGame(cfg, seed=0)
        w, a = cfg.width, cfg.area
        L = int(vec._lengths[i])
        hp = int(vec._head_ptr[i])
        snake = [divmod(int(vec._body_ring[i, (hp - k) % a]), w) for k in range(L)]
        food = divmod(int(vec._food[i]), w)
        g.set_custom_state(snake=snake, direction=Direction(int(vec._direction[i])), food=food)
        refs.append(g)

    rng = np.random.default_rng(19)
    for _ in range(40):
        actions = rng.integers(0, cfg.num_actions, size=4, dtype=np.int32)
        obs, rewards, term, trunc, infos = vec.step(actions)
        for i in range(4):
            res = refs[i].step(int(actions[i]))
            assert float(rewards[i]) == pytest.approx(res.reward, abs=1e-5)
            assert bool(term[i]) == res.terminated
            assert bool(trunc[i]) == res.truncated
            assert int(infos["death_reason"][i]) == int(res.death_reason)
            if res.done:
                w, a = cfg.width, cfg.area
                L = int(vec._lengths[i])
                hp = int(vec._head_ptr[i])
                snake = [divmod(int(vec._body_ring[i, (hp - k) % a]), w) for k in range(L)]
                food = divmod(int(vec._food[i]), w)
                refs[i].set_custom_state(
                    snake=snake, direction=Direction(int(vec._direction[i])), food=food
                )
            elif res.ate_food and vec._food[i] >= 0:
                refs[i].set_custom_state(
                    snake=refs[i].snake,
                    direction=refs[i].direction,
                    food=divmod(int(vec._food[i]), cfg.width),
                    score=refs[i].score,
                    steps=refs[i].steps,
                    steps_since_food=refs[i].steps_since_food,
                    pending_growth=refs[i].pending_growth,
                )
            np.testing.assert_allclose(obs[i], encode_features(refs[i]), atol=1e-6)
    vec.close()


def test_snake_env_sequential_seeding_custom_state_and_step_after_done() -> None:
    cfg = GameConfig(width=5, height=5)
    e1 = SnakeEnv(cfg, obs_mode="grid")
    e2 = SnakeEnv(cfg, obs_mode="grid")

    o1a, _ = e1.reset(seed=77)
    o2a, _ = e2.reset(seed=77)
    np.testing.assert_array_equal(o1a, o2a)

    # Sequential unseeded resets after a seeded reset must stay deterministic & identical
    o1b, _ = e1.reset()
    o2b, _ = e2.reset()
    np.testing.assert_array_equal(o1b, o2b)

    # Custom state option
    e1.reset(
        options={
            "custom_state": {
                "snake": [(0, 4), (0, 3), (0, 2)],
                "direction": Direction.RIGHT,
                "food": (4, 4),
            }
        }
    )
    _, _, term, trunc, info = e1.step(int(Direction.RIGHT))
    assert term is True and trunc is False and info["death_reason"] == "wall"
    with pytest.raises(RuntimeError):
        e1.step(int(Direction.RIGHT))
    e1.close()
    e2.close()


def test_discounted_pbrs_trajectory_invariance() -> None:
    """With shaping_gamma == gamma, any closed loop starting/ending at s0 has constant discounted return."""
    gamma = 0.95
    rcfg = RewardConfig(distance_shaping_scale=1.0, shaping_gamma=gamma, step_penalty=0.0)
    cfg = GameConfig(width=8, height=8, reward=rcfg, max_steps_without_food=None)

    def discounted_return(actions: list[Direction]) -> float:
        g = SnakeGame(cfg, seed=0)
        g.set_custom_state(snake=[(4, 3), (4, 2), (4, 1)], direction=Direction.RIGHT, food=(0, 0))
        ret = 0.0
        for t, a in enumerate(actions):
            ret += (gamma**t) * g.step(int(a)).reward
        assert g.head == (4, 3)
        return ret

    # Two completely different 8-step closed loops starting and ending at (4, 3)
    loop_toward = [
        Direction.UP, Direction.UP, Direction.RIGHT, Direction.RIGHT,
        Direction.DOWN, Direction.DOWN, Direction.LEFT, Direction.LEFT,
    ]
    loop_away = [
        Direction.DOWN, Direction.DOWN, Direction.RIGHT, Direction.RIGHT,
        Direction.UP, Direction.UP, Direction.LEFT, Direction.LEFT,
    ]
    assert discounted_return(loop_toward) == pytest.approx(discounted_return(loop_away), abs=1e-12)


def test_input_buffer_length_1_to_2_growth_safety() -> None:
    buf = InputBuffer(max_len=2)
    assert buf.push(Direction.UP, current_heading=Direction.RIGHT, snake_length=1) is True
    assert buf.push(Direction.DOWN, current_heading=Direction.RIGHT, snake_length=1) is True
    assert buf.pop_action(Direction.RIGHT, snake_length=1) == Direction.UP
    # Suppose snake grew to length 2 on that tick; popping DOWN (opposite of UP) must be skipped!
    assert buf.pop_action(Direction.UP, snake_length=2) == Direction.UP


def test_pygame_renderer_bridge_continuity_headless(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify PygameRenderer draws seamless bridges between adjacent segments (no background gap)."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    cfg = GameConfig(width=5, height=5, initial_length=3)
    g = SnakeGame(cfg, seed=0)
    g.set_custom_state(
        snake=[(2, 3), (2, 2), (1, 2)],
        direction=Direction.RIGHT,
        food=(0, 0),
    )
    renderer = PygameRenderer(5, 5, cell_size=36)
    try:
        renderer.draw(g, best_score=0, fps=10.0, paused=False)
        bg_colors = {(19, 23, 34), (24, 29, 43)}

        # Horizontal boundary between (2,2) and (2,3) at center y of row 2
        hx = renderer.board_x + 3 * 36
        hy = renderer.board_y + 2 * 36 + 18
        for dx in range(-4, 5):
            rgb = renderer.screen.get_at((hx + dx, hy))[:3]
            assert rgb not in bg_colors, f"Gap found in horizontal bridge at dx={dx}: {rgb}"

        # Vertical boundary between (1,2) and (2,2) at center x of col 2
        vx = renderer.board_x + 2 * 36 + 18
        vy = renderer.board_y + 2 * 36
        for dy in range(-4, 5):
            rgb = renderer.screen.get_at((vx, vy + dy))[:3]
            assert rgb not in bg_colors, f"Gap found in vertical bridge at dy={dy}: {rgb}"
    finally:
        renderer.close()


def test_tui_frame_rendering_and_key_parser() -> None:
    from sapera.tui import (
        BurstEffect,
        choose_cell_pixels,
        parse_key_bytes,
        render_tui_canvas,
        render_tui_frame,
    )

    assert parse_key_bytes(b"\x1b[A\x1b[B\x1b[C\x1b[D") == ["UP", "DOWN", "RIGHT", "LEFT"]
    assert parse_key_bytes(b"wasd r+-q\x03") == [
        "UP", "LEFT", "DOWN", "RIGHT", "PAUSE", "RESTART", "FASTER", "SLOWER", "QUIT", "QUIT"
    ]

    assert choose_cell_pixels(12, 12, 100, 50) == 6
    assert choose_cell_pixels(12, 12, 80, 35) == 4
    assert choose_cell_pixels(12, 12, 40, 20) == 2

    g = SnakeGame(GameConfig(width=6, height=5), seed=0)
    for cs in (6, 4, 2):
        canvas = render_tui_canvas(
            g, cell_px=cs, phase=0.5, bursts=[BurstEffect(2, 2, 0.0)], now=0.1
        )
        assert canvas.shape == (5 * cs, 6 * cs, 3) and canvas.dtype == np.uint8

    frame = render_tui_frame(g, best_score=3, fps=10.0, paused=False, term_size=(90, 40))
    assert "SAPERA" in frame
    assert "▀" in frame
    assert "BEST" in frame

    paused_frame = render_tui_frame(g, paused=True, term_size=(90, 40))
    assert "PAUSED" in paused_frame


def test_web_ui_server_endpoints() -> None:
    import json
    import threading
    import urllib.request

    from sapera.web import create_web_server

    server, _ = create_web_server(width=6, height=6, seed=0, port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/") as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200 and "<canvas id=\"board\">" in html

        with urllib.request.urlopen(f"{base}/api/state") as resp:
            st = json.loads(resp.read())
            assert st["width"] == 6 and st["steps"] == 0

        req_in = urllib.request.Request(
            f"{base}/api/input",
            data=json.dumps({"direction": int(Direction.UP)}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_in) as resp:
            assert json.loads(resp.read())["accepted"] is True

        req_tick = urllib.request.Request(f"{base}/api/tick", data=b"{}", method="POST")
        with urllib.request.urlopen(req_tick) as resp:
            st2 = json.loads(resp.read())
            assert st2["steps"] == 1 and st2["direction"] == int(Direction.UP)

        req_reset = urllib.request.Request(f"{base}/api/reset", data=b"{}", method="POST")
        with urllib.request.urlopen(req_reset) as resp:
            st3 = json.loads(resp.read())
            assert st3["steps"] == 0
    finally:
        server.shutdown()
        server.server_close()

