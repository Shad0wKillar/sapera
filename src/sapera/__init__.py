"""Sapera: Edge-case-free, RL-ready Python Snake game and rollout engine."""

from sapera.core import SnakeGame
from sapera.env import SnakeEnv
from sapera.observations import (
    FEATURE_DIM,
    GRID_CHANNELS,
    build_observation_space,
    encode_features,
    encode_grid,
    encode_observation,
)
from sapera.play import InputBuffer
from sapera.render import PygameRenderer, render_rgb_array
from sapera.symmetry import (
    Symmetry,
    compose_symmetry,
    transform_action,
    transform_box_2x2,
    transform_cell,
    transform_coord,
    transform_direction,
    transform_grid,
    transform_policy,
    valid_symmetries_for_shape,
)
from sapera.types import (
    ActionMode,
    DeathReason,
    Direction,
    GameConfig,
    GameState,
    ObsMode,
    RelativeAction,
    ReversePolicy,
    RewardConfig,
    StepResult,
)
from sapera.vec_env import VectorSnakeEnv

__all__ = [
    "ActionMode",
    "DeathReason",
    "Direction",
    "FEATURE_DIM",
    "GRID_CHANNELS",
    "GameConfig",
    "GameState",
    "InputBuffer",
    "ObsMode",
    "PygameRenderer",
    "RelativeAction",
    "ReversePolicy",
    "RewardConfig",
    "SnakeEnv",
    "SnakeGame",
    "StepResult",
    "Symmetry",
    "VectorSnakeEnv",
    "build_observation_space",
    "compose_symmetry",
    "encode_features",
    "encode_grid",
    "encode_observation",
    "render_rgb_array",
    "transform_action",
    "transform_box_2x2",
    "transform_cell",
    "transform_coord",
    "transform_direction",
    "transform_grid",
    "transform_policy",
    "valid_symmetries_for_shape",
]
