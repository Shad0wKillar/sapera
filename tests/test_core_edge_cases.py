"""Exhaustive edge-case tests for sapera.core.SnakeGame."""

from __future__ import annotations

import numpy as np
import pytest

from sapera import DeathReason, Direction, GameConfig, RelativeAction, RewardConfig, SnakeGame


def _assert_invariants(game: SnakeGame) -> None:
    """Verify internal data structure invariants after every transition."""
    cells = game.snake_cells
    assert len(cells) == len(set(cells)), "Duplicate cells in snake body!"
    assert game.length + game.empty_count == game.area
    for c in cells:
        assert 0 <= c < game.area
        assert game._cell_to_empty[c] == -1
    empty_set = set(game._empty_cells[: game.empty_count])
    assert len(empty_set) == game.empty_count
    assert empty_set.isdisjoint(cells)
    for idx in range(game.empty_count):
        c = game._empty_cells[idx]
        assert game._cell_to_empty[c] == idx
    if game.food_cell is not None:
        assert game.food_cell in empty_set
        assert not game.won
    else:
        assert game.won and game.terminated and game.empty_count == 0


def test_config_validation() -> None:
    with pytest.raises(ValueError):
        GameConfig(width=1, height=5)
    with pytest.raises(ValueError):
        GameConfig(width=5, height=1)
    with pytest.raises(ValueError):
        GameConfig(width=3, height=3, initial_length=0)
    with pytest.raises(ValueError):
        GameConfig(width=3, height=3, initial_length=9)
    with pytest.raises(ValueError):
        GameConfig(width=3, height=5, initial_length=4, randomize_start=False)
    with pytest.raises(ValueError):
        GameConfig(growth_per_food=0)
    with pytest.raises(ValueError):
        GameConfig(max_steps_without_food=0)
    with pytest.raises(ValueError):
        GameConfig(max_episode_steps=0)
    with pytest.raises(ValueError):
        RewardConfig(distance_shaping_scale=-0.1)

    # Valid tiny and rectangular boards
    cfg = GameConfig(width=2, height=2, initial_length=2)
    g = SnakeGame(cfg, seed=1)
    _assert_invariants(g)


def test_vacating_tail_chasing_is_legal_for_length_ge_4() -> None:
    """A 2x2 closed loop of length 4 must be able to chase its own tail indefinitely."""
    cfg = GameConfig(width=4, height=4, max_steps_without_food=None)
    game = SnakeGame(cfg, seed=0)
    # 2x2 square loop: head (1,1) -> (1,2) -> (2,2) -> tail (2,1), moving DOWN into (2,1)
    game.set_custom_state(
        snake=[(1, 1), (1, 2), (2, 2), (2, 1)],
        direction=Direction.LEFT,
        food=(0, 0),
    )
    _assert_invariants(game)
    assert not game.is_direction_dangerous(Direction.DOWN)

    # Orbit the 2x2 loop 12 full steps (3 complete revolutions)
    cycle = [Direction.DOWN, Direction.RIGHT, Direction.UP, Direction.LEFT]
    for step_i in range(12):
        res = game.step(int(cycle[step_i % 4]))
        assert not res.terminated
        assert not res.truncated
        assert res.length == 4
        _assert_invariants(game)


def test_entering_tail_is_illegal_when_pending_growth_gt_0() -> None:
    """When pending_growth > 0, tail does NOT vacate so moving into tail must collide."""
    cfg = GameConfig(width=4, height=4, growth_per_food=2)
    game = SnakeGame(cfg, seed=0)
    game.set_custom_state(
        snake=[(1, 1), (1, 2), (2, 2), (2, 1)],
        direction=Direction.LEFT,
        food=(0, 0),
        pending_growth=1,
    )
    assert game.is_direction_dangerous(Direction.DOWN)
    res = game.step(int(Direction.DOWN))
    assert res.terminated
    assert res.death_reason == DeathReason.SELF
    _assert_invariants(game)


def test_length_2_reverse_policy_ignore_vs_die() -> None:
    """Length-2 180-degree reversal must never illegally swap head and tail."""
    # Ignore policy: continues straight safely
    cfg_ign = GameConfig(width=5, height=5, initial_length=2, reverse_action_policy="ignore")
    g_ign = SnakeGame(cfg_ign, seed=0)
    g_ign.set_custom_state(snake=[(2, 2), (2, 1)], direction=Direction.RIGHT, food=(0, 0))
    res = g_ign.step(int(Direction.LEFT))
    assert not res.terminated
    assert g_ign.head == (2, 3)
    assert g_ign.direction == Direction.RIGHT
    _assert_invariants(g_ign)

    # Die policy: reversing into neck/tail at length 2 MUST die (not swap head/tail!)
    cfg_die = GameConfig(width=5, height=5, initial_length=2, reverse_action_policy="die")
    g_die = SnakeGame(cfg_die, seed=0)
    g_die.set_custom_state(snake=[(2, 2), (2, 1)], direction=Direction.RIGHT, food=(0, 0))
    assert g_die.is_direction_dangerous(Direction.LEFT)
    res = g_die.step(int(Direction.LEFT))
    assert res.terminated
    assert res.death_reason == DeathReason.SELF
    # Snake state stays uncorrupted at last valid position
    assert g_die.snake == ((2, 2), (2, 1))
    _assert_invariants(g_die)


def test_length_1_can_move_any_direction() -> None:
    cfg = GameConfig(width=4, height=4, initial_length=1, reverse_action_policy="ignore")
    g = SnakeGame(cfg, seed=0)
    g.set_custom_state(snake=[(2, 2)], direction=Direction.RIGHT, food=(0, 0))
    assert np.all(g.action_mask())
    res = g.step(int(Direction.LEFT))
    assert not res.terminated
    assert g.head == (2, 1)
    assert g.direction == Direction.LEFT
    _assert_invariants(g)


def test_board_full_win_condition() -> None:
    """Eating the final apple that fills 100% of the grid ends cleanly with won=True."""
    rcfg = RewardConfig(food_reward=1.0, win_reward=5.0, step_penalty=-0.01)
    cfg = GameConfig(width=2, height=2, initial_length=2, reward=rcfg)
    g = SnakeGame(cfg, seed=0)
    # 3 of 4 cells occupied, food at the sole remaining cell (1, 0)
    g.set_custom_state(
        snake=[(0, 0), (0, 1), (1, 1)],
        direction=Direction.LEFT,
        food=(1, 0),
        score=1,
    )
    res = g.step(int(Direction.DOWN))
    assert res.won is True
    assert res.terminated is True
    assert res.truncated is False
    assert res.ate_food is True
    assert res.death_reason == DeathReason.NONE
    assert res.score == 2
    assert res.length == 4
    assert g.food is None
    assert res.reward == pytest.approx(1.0 + 5.0 - 0.01)
    _assert_invariants(g)

    # Stepping after episode end raises RuntimeError
    with pytest.raises(RuntimeError):
        g.step(int(Direction.RIGHT))


def test_growth_per_food_multiple_segments() -> None:
    cfg = GameConfig(width=6, height=6, initial_length=2, growth_per_food=3)
    g = SnakeGame(cfg, seed=0)
    g.set_custom_state(snake=[(2, 2), (2, 1)], direction=Direction.RIGHT, food=(2, 3))
    res1 = g.step(int(Direction.RIGHT))
    assert res1.ate_food
    assert g.length == 3
    assert g.pending_growth == 2
    _assert_invariants(g)

    # Place food far away to observe pending growth over next 2 steps
    g.set_custom_state(
        snake=g.snake,
        direction=g.direction,
        food=(0, 0),
        score=g.score,
        steps=g.steps,
        steps_since_food=g.steps_since_food,
        pending_growth=g.pending_growth,
    )
    g.step(int(Direction.RIGHT))
    assert g.length == 4 and g.pending_growth == 1
    g.step(int(Direction.DOWN))
    assert g.length == 5 and g.pending_growth == 0
    g.step(int(Direction.DOWN))
    assert g.length == 5 and g.pending_growth == 0
    _assert_invariants(g)


def test_wall_collision_keeps_observation_valid_in_bounds() -> None:
    cfg = GameConfig(width=4, height=4)
    g = SnakeGame(cfg, seed=0)
    g.set_custom_state(snake=[(0, 3), (0, 2), (0, 1)], direction=Direction.RIGHT, food=(3, 3))
    res = g.step(int(Direction.RIGHT))
    assert res.terminated and not res.truncated
    assert res.death_reason == DeathReason.WALL
    assert g.head == (0, 3)  # stays in bounds!
    _assert_invariants(g)


def test_starvation_and_max_episode_steps_are_truncated_not_terminated() -> None:
    cfg = GameConfig(width=6, height=6, max_steps_without_food=4)
    g = SnakeGame(cfg, seed=0)
    g.set_custom_state(snake=[(3, 1), (3, 0)], direction=Direction.RIGHT, food=(0, 0))
    for i in range(3):
        res = g.step(int(Direction.RIGHT))
        assert not res.done, f"Ended early at step {i + 1}"
    res = g.step(int(Direction.RIGHT))
    assert res.truncated is True
    assert res.terminated is False
    assert res.death_reason == DeathReason.STARVATION

    # Hard max_episode_steps triggers even on a food-eating non-win step!
    cfg2 = GameConfig(width=5, height=5, max_steps_without_food=None, max_episode_steps=2)
    g2 = SnakeGame(cfg2, seed=0)
    g2.set_custom_state(snake=[(2, 1), (2, 0)], direction=Direction.RIGHT, food=(2, 3))
    res1 = g2.step(int(Direction.RIGHT))
    assert not res1.done
    res2 = g2.step(int(Direction.RIGHT))
    assert res2.ate_food is True
    assert res2.truncated is True
    assert res2.terminated is False
    assert res2.death_reason == DeathReason.MAX_STEPS


def test_relative_action_mode() -> None:
    cfg = GameConfig(width=6, height=6, action_mode="relative")
    g = SnakeGame(cfg, seed=0)
    g.set_custom_state(snake=[(3, 2), (3, 1), (3, 0)], direction=Direction.RIGHT, food=(0, 0))
    assert np.array_equal(g.action_mask(), [True, True, True])

    g.step(int(RelativeAction.STRAIGHT))
    assert g.direction == Direction.RIGHT and g.head == (3, 3)

    g.step(int(RelativeAction.RIGHT))
    assert g.direction == Direction.DOWN and g.head == (4, 3)

    g.step(int(RelativeAction.LEFT))
    assert g.direction == Direction.RIGHT and g.head == (4, 4)
    _assert_invariants(g)


def test_potential_based_shaping_closed_loop_is_zero() -> None:
    """Closed loops without eating food must sum to exact 0.0 shaping reward."""
    rcfg = RewardConfig(distance_shaping_scale=1.0, step_penalty=0.0)
    cfg = GameConfig(width=8, height=8, reward=rcfg, max_steps_without_food=None)
    g = SnakeGame(cfg, seed=0)
    g.set_custom_state(snake=[(4, 3), (4, 2), (4, 1)], direction=Direction.RIGHT, food=(0, 0))

    loop_actions = [
        Direction.RIGHT,
        Direction.DOWN,
        Direction.DOWN,
        Direction.LEFT,
        Direction.LEFT,
        Direction.UP,
        Direction.UP,
        Direction.RIGHT,
    ]
    total_reward = sum(g.step(int(a)).reward for a in loop_actions)
    assert g.head == (4, 3)
    assert total_reward == pytest.approx(0.0, abs=1e-12)


def test_determinism_clone_and_state_snapshot() -> None:
    cfg = GameConfig(width=8, height=8, randomize_start=True)
    g1 = SnakeGame(cfg, seed=12345)
    g2 = SnakeGame(cfg, seed=12345)
    assert g1.snake == g2.snake and g1.food == g2.food and g1.direction == g2.direction

    rng = np.random.default_rng(99)
    actions = [int(a) for a in rng.integers(0, 4, size=25)]

    snap = None
    cloned = None
    for i, a in enumerate(actions):
        if i == 5:
            snap = g1.get_state()
            cloned = g1.clone()
        r1 = g1.step(a)
        r2 = g2.step(a)
        assert r1 == r2
        assert g1.snake == g2.snake and g1.food == g2.food
        if r1.done:
            break

    # Replaying from clone and snapshot must match g1 exactly
    assert snap is not None and cloned is not None
    g_restored = SnakeGame(cfg, seed=0)
    g_restored.set_state(snap)
    for a in actions[5:]:
        if cloned.done:
            break
        rc = cloned.step(a)
        rr = g_restored.step(a)
        assert rc == rr
        assert cloned.snake == g_restored.snake and cloned.food == g_restored.food


def test_randomized_start_covers_valid_bounds_on_rectangular_board() -> None:
    cfg = GameConfig(width=5, height=3, initial_length=3, randomize_start=True)
    g = SnakeGame(cfg, seed=7)
    for _ in range(100):
        g.reset()
        _assert_invariants(g)
        assert g.length == 3
        # Straight move should be safe since horizontal placements with ahead cell exist
        assert not g.is_direction_dangerous(g.direction)
