"""Core types, enums, and configuration dataclasses for Sapera Snake."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Literal

ActionMode = Literal["absolute", "relative"]
ReversePolicy = Literal["ignore", "die"]
ObsMode = Literal["grid", "features", "dict", "rgb"]


class Direction(IntEnum):
    """Cardinal movement directions in clockwise order.

    Clockwise ordering gives O(1) direction math:
      - opposite: (d ^ 2)
      - turn right: (d + 1) & 3
      - turn left: (d + 3) & 3
    """

    UP = 0
    RIGHT = 1
    DOWN = 2
    LEFT = 3

    @property
    def opposite(self) -> Direction:
        return Direction(self.value ^ 2)

    @property
    def turn_right(self) -> Direction:
        return Direction((self.value + 1) & 3)

    @property
    def turn_left(self) -> Direction:
        return Direction((self.value + 3) & 3)


class RelativeAction(IntEnum):
    """Heading-relative actions (180-degree reversal is impossible by construction)."""

    STRAIGHT = 0
    RIGHT = 1
    LEFT = 2


class DeathReason(IntEnum):
    """Reason an episode ended (NONE while alive or upon winning)."""

    NONE = 0
    WALL = 1
    SELF = 2
    STARVATION = 3
    MAX_STEPS = 4


# (drow, dcol) indexed by Direction.value (0=UP, 1=RIGHT, 2=DOWN, 3=LEFT)
DIR_DELTAS: tuple[tuple[int, int], ...] = (
    (-1, 0),
    (0, 1),
    (1, 0),
    (0, -1),
)


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True, slots=True)
class RewardConfig:
    """Reward shaping configuration.

    Defaults use well-scaled sparse rewards suitable for PPO/DQN/AlphaZero without
    exploitable shaping loops. Normal eggs award ``food_reward`` (+1.0) and timed
    2x2 big eggs award ``big_egg_reward`` (+5.0).
    """

    food_reward: float = 1.0
    big_egg_reward: float = 5.0
    death_reward: float = -1.0
    win_reward: float = 5.0
    step_penalty: float = 0.0
    truncation_reward: float = 0.0
    distance_shaping_scale: float = 0.0
    shaping_gamma: float = 1.0

    def __post_init__(self) -> None:
        if self.distance_shaping_scale < 0.0:
            raise ValueError("distance_shaping_scale must be >= 0.0")
        if not (0.0 < self.shaping_gamma <= 1.0):
            raise ValueError(
                f"shaping_gamma must be in (0.0, 1.0], got {self.shaping_gamma}."
            )


@dataclass(frozen=True, slots=True)
class GameConfig:
    """Immutable configuration for a Snake game / RL environment.

    Attributes:
        width: Board width (number of columns), must be >= 2.
        height: Board height (number of rows), must be >= 2.
        initial_length: Starting snake length.
        growth_per_food: Segments grown per normal egg eaten (>= 1).
        enable_big_egg: Enable the timed 2x2 bonus big egg mechanic.
        big_egg_every: Spawn a 2x2 big egg alongside the next normal egg after
            every ``big_egg_every`` normal eggs eaten (default 4: spawns with
            the 5th, 9th, 13th, ... normal egg whenever a 2x2 free space exists).
        big_egg_duration_steps: Lifetime of a big egg in game ticks before it
            disappears (default 50 ticks = 5.0 seconds at 10 FPS).
        big_egg_points: Score points awarded for eating a big egg (default 5;
            normal egg awards 1).
        big_egg_growth: Extra snake segments grown when eating a big egg
            (default 0, matching classic Nokia Snake bonus food).
        symmetry: Dihedral board symmetry index (0..7) applied equivariantly to
            spawns and RNG candidate ordering so flipped/rotated games with the
            same seed stay 100% equivariant.
        action_mode: ``"absolute"`` (4 actions) or ``"relative"`` (3 actions).
        reverse_action_policy: ``"ignore"`` continues straight, ``"die"`` hits neck.
        max_steps_without_food: Starvation truncation limit (int, ``"auto"``, or None).
        max_episode_steps: Optional hard episode step cap (truncated=True).
        randomize_start: Randomly sample valid straight start position & heading.
        reward: Reward configuration.
    """

    width: int = 10
    height: int = 10
    initial_length: int = 3
    growth_per_food: int = 1
    enable_big_egg: bool = True
    big_egg_every: int = 4
    big_egg_duration_steps: int = 50
    big_egg_points: int = 5
    big_egg_growth: int = 0
    symmetry: int = 0
    action_mode: ActionMode = "absolute"
    reverse_action_policy: ReversePolicy = "ignore"
    max_steps_without_food: int | Literal["auto"] | None = "auto"
    max_episode_steps: int | None = None
    randomize_start: bool = False
    reward: RewardConfig = field(default_factory=RewardConfig)

    def __post_init__(self) -> None:
        if not _is_strict_int(self.width) or not _is_strict_int(self.height):
            raise ValueError("width and height must be integers.")
        if self.width < 2 or self.height < 2:
            raise ValueError(
                f"Board dimensions must be >= 2x2, got {self.width}x{self.height}."
            )
        area = self.width * self.height
        if (
            not _is_strict_int(self.initial_length)
            or self.initial_length < 1
            or self.initial_length >= area
        ):
            raise ValueError(
                f"initial_length must satisfy 1 <= initial_length < width*height ({area}), "
                f"got {self.initial_length}."
            )
        max_straight = max(self.width, self.height) if self.randomize_start else self.width
        if self.initial_length > max_straight:
            raise ValueError(
                f"initial_length ({self.initial_length}) exceeds available straight spawn span "
                f"({max_straight})."
            )
        if not _is_strict_int(self.growth_per_food) or self.growth_per_food < 1:
            raise ValueError(
                f"growth_per_food must be an int >= 1, got {self.growth_per_food}."
            )
        if not isinstance(self.enable_big_egg, bool):
            raise ValueError("enable_big_egg must be a bool.")
        if not _is_strict_int(self.big_egg_every) or self.big_egg_every < 1:
            raise ValueError(f"big_egg_every must be an int >= 1, got {self.big_egg_every}.")
        if not _is_strict_int(self.big_egg_duration_steps) or self.big_egg_duration_steps < 1:
            raise ValueError(
                f"big_egg_duration_steps must be an int >= 1, got {self.big_egg_duration_steps}."
            )
        if not _is_strict_int(self.big_egg_points) or self.big_egg_points < 0:
            raise ValueError(
                f"big_egg_points must be an int >= 0, got {self.big_egg_points}."
            )
        if not _is_strict_int(self.big_egg_growth) or self.big_egg_growth < 0:
            raise ValueError(
                f"big_egg_growth must be an int >= 0, got {self.big_egg_growth}."
            )
        if not _is_strict_int(self.symmetry) or not (0 <= self.symmetry <= 7):
            raise ValueError(f"symmetry must be an int in 0..7, got {self.symmetry}.")
        if self.symmetry in (1, 3, 5, 7) and self.width != self.height:
            raise ValueError(
                f"Symmetry {self.symmetry} swaps axes and requires a square board, "
                f"got {self.height}x{self.width}."
            )
        if self.action_mode not in ("absolute", "relative"):
            raise ValueError(f"Invalid action_mode: {self.action_mode!r}.")
        if self.reverse_action_policy not in ("ignore", "die"):
            raise ValueError(
                f"Invalid reverse_action_policy: {self.reverse_action_policy!r}."
            )
        if self.max_steps_without_food not in (None, "auto"):
            if (
                not _is_strict_int(self.max_steps_without_food)
                or self.max_steps_without_food < 1
            ):
                raise ValueError(
                    "max_steps_without_food must be a positive int, 'auto', or None."
                )
        if self.max_episode_steps is not None:
            if not _is_strict_int(self.max_episode_steps) or self.max_episode_steps < 1:
                raise ValueError("max_episode_steps must be a positive int or None.")

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def num_actions(self) -> int:
        return 4 if self.action_mode == "absolute" else 3

    @property
    def resolved_max_steps_without_food(self) -> int | None:
        if self.max_steps_without_food == "auto":
            return max(100, 2 * self.width * self.height)
        return self.max_steps_without_food


@dataclass(frozen=True, slots=True)
class StepResult:
    """Structured result of a single core engine step."""

    reward: float
    terminated: bool
    truncated: bool
    ate_food: bool
    ate_big_egg: bool
    won: bool
    death_reason: DeathReason
    score: int
    length: int
    steps: int
    steps_since_food: int
    normal_eggs_eaten: int
    big_egg_timer: int

    @property
    def done(self) -> bool:
        return self.terminated or self.truncated

    def to_info(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "length": self.length,
            "steps": self.steps,
            "steps_since_food": self.steps_since_food,
            "normal_eggs_eaten": self.normal_eggs_eaten,
            "ate_food": self.ate_food,
            "ate_big_egg": self.ate_big_egg,
            "big_egg_timer": self.big_egg_timer,
            "won": self.won,
            "death_reason": self.death_reason.name.lower(),
        }


@dataclass(frozen=True, slots=True)
class GameState:
    """Serializable immutable snapshot of a SnakeGame instance.

    Supports exact state saving/restoring, deterministic seeded branching,
    and symmetry-equivariant replay.
    """

    config: GameConfig
    snake: tuple[int, ...]         # flat cell indices ordered head -> tail
    empty_cells: tuple[int, ...]   # exact active free-list order for deterministic food spawns
    direction: Direction
    food: int | None
    big_egg: tuple[int, int] | None  # top-left (row, col) of 2x2 big egg, or None
    big_egg_timer: int
    normal_eggs_eaten: int
    symmetry: int
    score: int
    steps: int
    steps_since_food: int
    pending_growth: int
    terminated: bool
    truncated: bool
    won: bool
    death_reason: DeathReason
    rng_state: int                 # exact 64-bit SplitMix64 PRNG state
