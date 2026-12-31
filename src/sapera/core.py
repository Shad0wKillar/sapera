"""Pure headless Snake game engine with 2x2 timed Big Egg, seeded rollouts, and D4 equivariance.

Features:
  - O(1) collision checking, vacating-tail legality, and swap-remove food spawning
  - Timed 2x2 Big Egg (+5 pts, expires after ``big_egg_duration_steps`` ticks, spawns
    alongside the 5th/9th/13th... normal egg whenever a 2x2 free area exists)
  - Exact deterministic SplitMix64 PRNG shared with ``VectorSnakeEnv``
  - Seeded mid-game branching: ``clone(seed=...)`` and ``fork(n, seed=...)``
  - Exact D4 symmetry equivariance (mirror / flip / rotate) preserving seeded food & big-egg spawns
"""

from __future__ import annotations

from collections import deque
from dataclasses import replace
from typing import Sequence

import numpy as np

from sapera.prng import init_seed, rand_below
from sapera.symmetry import (
    Symmetry,
    compose_symmetry,
    transform_box_2x2,
    transform_cell,
    transform_coord,
    transform_direction,
    validate_symmetry_for_shape,
)
from sapera.types import (
    DIR_DELTAS,
    DeathReason,
    Direction,
    GameConfig,
    GameState,
    StepResult,
)


class SnakeGame:
    """Headless single-instance Snake game engine."""

    __slots__ = (
        "config",
        "_width",
        "_height",
        "_area",
        "_max_no_food",
        "_rng_state",
        "_symmetry",
        "_snake",
        "_empty_cells",
        "_cell_to_empty",
        "_empty_count",
        "_direction",
        "_food",
        "_big_egg",
        "_big_egg_cells",
        "_big_egg_timer",
        "_normal_eggs_eaten",
        "_score",
        "_steps",
        "_steps_since_food",
        "_pending_growth",
        "_terminated",
        "_truncated",
        "_won",
        "_death_reason",
    )

    def __init__(
        self,
        config: GameConfig | None = None,
        seed: int | None = None,
        *,
        symmetry: int | Symmetry | None = None,
    ) -> None:
        self.config: GameConfig = config if config is not None else GameConfig()
        self._width: int = self.config.width
        self._height: int = self.config.height
        self._area: int = self.config.area
        self._max_no_food: int | None = self.config.resolved_max_steps_without_food
        self._rng_state: int = init_seed(seed)

        init_sym = Symmetry(self.config.symmetry if symmetry is None else symmetry)
        validate_symmetry_for_shape(init_sym, self._height, self._width)
        self._symmetry: Symmetry = init_sym

        self._snake: deque[int] = deque()
        self._empty_cells: list[int] = list(range(self._area))
        self._cell_to_empty: list[int] = list(range(self._area))
        self._empty_count: int = self._area

        self._direction: Direction = Direction.RIGHT
        self._food: int | None = None
        self._big_egg: tuple[int, int] | None = None
        self._big_egg_cells: frozenset[int] = frozenset()
        self._big_egg_timer: int = 0
        self._normal_eggs_eaten: int = 0
        self._score: int = 0
        self._steps: int = 0
        self._steps_since_food: int = 0
        self._pending_growth: int = 0
        self._terminated: bool = False
        self._truncated: bool = False
        self._won: bool = False
        self._death_reason: DeathReason = DeathReason.NONE

        self.reset(seed=seed, symmetry=self._symmetry)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    @property
    def area(self) -> int:
        return self._area

    @property
    def symmetry(self) -> Symmetry:
        return self._symmetry

    @property
    def direction(self) -> Direction:
        return self._direction

    @property
    def head_cell(self) -> int:
        return self._snake[0]

    @property
    def tail_cell(self) -> int:
        return self._snake[-1]

    @property
    def head(self) -> tuple[int, int]:
        """Head coordinate as ``(row, col)``."""
        return divmod(self._snake[0], self._width)

    @property
    def tail(self) -> tuple[int, int]:
        """Tail coordinate as ``(row, col)``."""
        return divmod(self._snake[-1], self._width)

    @property
    def food_cell(self) -> int | None:
        return self._food

    @property
    def food(self) -> tuple[int, int] | None:
        """Normal egg coordinate as ``(row, col)``, or ``None`` if board is full."""
        if self._food is None:
            return None
        return divmod(self._food, self._width)

    @property
    def big_egg(self) -> tuple[int, int] | None:
        """Top-left ``(row, col)`` of active 2x2 big egg, or ``None``."""
        return self._big_egg

    @property
    def big_egg_cells(self) -> tuple[tuple[int, int], ...]:
        """All 4 ``(row, col)`` cells occupied by the active big egg (empty tuple if none)."""
        if self._big_egg is None:
            return ()
        r, c = self._big_egg
        return ((r, c), (r, c + 1), (r + 1, c), (r + 1, c + 1))

    @property
    def big_egg_timer(self) -> int:
        """Remaining ticks before active big egg disappears (0 if inactive)."""
        return self._big_egg_timer

    @property
    def normal_eggs_eaten(self) -> int:
        return self._normal_eggs_eaten

    @property
    def snake_cells(self) -> tuple[int, ...]:
        """Flat cell indices ordered from head to tail."""
        return tuple(self._snake)

    @property
    def snake(self) -> tuple[tuple[int, int], ...]:
        """Snake coordinates as ``(row, col)`` ordered from head to tail."""
        w = self._width
        return tuple(divmod(c, w) for c in self._snake)

    @property
    def length(self) -> int:
        return len(self._snake)

    @property
    def empty_count(self) -> int:
        return self._empty_count

    @property
    def score(self) -> int:
        return self._score

    @property
    def steps(self) -> int:
        return self._steps

    @property
    def steps_since_food(self) -> int:
        return self._steps_since_food

    @property
    def pending_growth(self) -> int:
        return self._pending_growth

    @property
    def terminated(self) -> bool:
        return self._terminated

    @property
    def truncated(self) -> bool:
        return self._truncated

    @property
    def done(self) -> bool:
        return self._terminated or self._truncated

    @property
    def won(self) -> bool:
        return self._won

    @property
    def death_reason(self) -> DeathReason:
        return self._death_reason

    def is_occupied(self, row: int, col: int) -> bool:
        """Return True if ``(row, col)`` is currently occupied by the snake."""
        if row < 0 or row >= self._height or col < 0 or col >= self._width:
            return False
        return self._cell_to_empty[row * self._width + col] == -1

    # ------------------------------------------------------------------
    # PRNG & Free-list helpers (O(1) + symmetry-equivariant)
    # ------------------------------------------------------------------

    def _rand_below(self, bound: int) -> int:
        self._rng_state, val = rand_below(self._rng_state, bound)
        return val

    def _set_big_egg(self, top_left: tuple[int, int] | None, timer: int) -> None:
        if top_left is None or timer <= 0:
            self._big_egg = None
            self._big_egg_cells = frozenset()
            self._big_egg_timer = 0
            return
        r, c = top_left
        w = self._width
        self._big_egg = (r, c)
        self._big_egg_cells = frozenset(
            (r * w + c, r * w + c + 1, (r + 1) * w + c, (r + 1) * w + c + 1)
        )
        self._big_egg_timer = timer

    def _reset_free_list(self, symmetry: Symmetry) -> None:
        """Initialize free list in ``T_symmetry`` order of canonical ``0..area-1``."""
        area, h, w = self._area, self._height, self._width
        if symmetry == Symmetry.IDENTITY:
            self._empty_cells = list(range(area))
            self._cell_to_empty = list(range(area))
        else:
            empty = [transform_cell(c, h, w, symmetry) for c in range(area)]
            inv = [0] * area
            for idx, cell in enumerate(empty):
                inv[cell] = idx
            self._empty_cells = empty
            self._cell_to_empty = inv
        self._empty_count = area

    def _remove_empty(self, cell: int) -> None:
        idx = self._cell_to_empty[cell]
        last_idx = self._empty_count - 1
        last_cell = self._empty_cells[last_idx]
        self._empty_cells[idx] = last_cell
        self._cell_to_empty[last_cell] = idx
        self._cell_to_empty[cell] = -1
        self._empty_count = last_idx

    def _add_empty(self, cell: int) -> None:
        idx = self._empty_count
        self._empty_cells[idx] = cell
        self._cell_to_empty[cell] = idx
        self._empty_count = idx + 1

    def _spawn_food(self) -> None:
        """Spawn normal egg uniformly on an empty cell not occupied by any active big egg."""
        if self._empty_count == 0:
            self._food = None
            return

        if not self._big_egg_cells:
            idx = self._rand_below(self._empty_count)
            self._food = self._empty_cells[idx]
            return

        # Exclude the 4 active big-egg cells while preserving equivariant free-list order
        candidates = [
            self._empty_cells[i]
            for i in range(self._empty_count)
            if self._empty_cells[i] not in self._big_egg_cells
        ]
        if not candidates:
            # Endgame safety: only remaining empty cells are the big egg itself.
            # Despawn big egg so normal egg spawns cleanly and board can be completed.
            self._set_big_egg(None, 0)
            idx = self._rand_below(self._empty_count)
            self._food = self._empty_cells[idx]
            return

        idx = self._rand_below(len(candidates))
        self._food = candidates[idx]

    def _try_spawn_big_egg(self) -> None:
        """Spawn a 2x2 big egg on a valid free 2x2 square if one exists (equivariant order)."""
        h, w = self._height, self._width
        if h < 2 or w < 2:
            self._set_big_egg(None, 0)
            return

        sym = self._symmetry
        food_cell = self._food
        c2e = self._cell_to_empty
        candidates: list[tuple[int, int]] = []

        # Enumerate in canonical (0..H-2, 0..W-2) order mapped through self._symmetry
        # so mirrored/rotated games with the same seed pick the exact transformed 2x2 box!
        for cr in range(h - 1):
            for cc in range(w - 1):
                tr, tc = (
                    (cr, cc)
                    if sym == Symmetry.IDENTITY
                    else transform_box_2x2(cr, cc, h, w, sym)
                )
                c0 = tr * w + tc
                c1 = c0 + 1
                c2 = c0 + w
                c3 = c2 + 1
                if (
                    c2e[c0] != -1
                    and c2e[c1] != -1
                    and c2e[c2] != -1
                    and c2e[c3] != -1
                    and c0 != food_cell
                    and c1 != food_cell
                    and c2 != food_cell
                    and c3 != food_cell
                ):
                    candidates.append((tr, tc))

        if not candidates:
            self._set_big_egg(None, 0)
            return

        idx = self._rand_below(len(candidates))
        self._set_big_egg(candidates[idx], self.config.big_egg_duration_steps)

    # ------------------------------------------------------------------
    # Reset & custom state loading
    # ------------------------------------------------------------------

    def _sample_random_start_canonical(self) -> tuple[list[tuple[int, int]], Direction]:
        """Uniformly sample a valid straight initial placement in canonical coordinates."""
        w, h, length = self._width, self._height, self.config.initial_length

        def collect_placements(require_ahead: bool) -> list[tuple[int, int, Direction]]:
            extra = 1 if require_ahead else 0
            placements: list[tuple[int, int, Direction]] = []
            if length + extra <= w:
                for r in range(h):
                    for c in range(length - 1, w - extra):
                        placements.append((r, c, Direction.RIGHT))
                    for c in range(extra, w - length + 1):
                        placements.append((r, c, Direction.LEFT))
            if length + extra <= h:
                for c in range(w):
                    for r in range(length - 1, h - extra):
                        placements.append((r, c, Direction.DOWN))
                    for r in range(extra, h - length + 1):
                        placements.append((r, c, Direction.UP))
            return placements

        candidates = collect_placements(require_ahead=True)
        if not candidates:
            candidates = collect_placements(require_ahead=False)

        choice = candidates[self._rand_below(len(candidates))]
        hr, hc, direction = choice
        dr, dc = DIR_DELTAS[direction]
        coords = [(hr - k * dr, hc - k * dc) for k in range(length)]
        return coords, direction

    def reset(
        self,
        seed: int | None = None,
        *,
        symmetry: int | Symmetry | None = None,
    ) -> None:
        """Reset the game to a fresh episode with optional ``seed`` and ``symmetry``."""
        if seed is not None:
            self._rng_state = init_seed(seed)

        if symmetry is not None:
            sym = Symmetry(symmetry)
            validate_symmetry_for_shape(sym, self._height, self._width)
            self._symmetry = sym
        else:
            self._symmetry = Symmetry(self.config.symmetry)

        sym = self._symmetry
        w, h, length = self._width, self._height, self.config.initial_length
        self._reset_free_list(sym)
        self._snake.clear()

        if self.config.randomize_start:
            canon_coords, canon_dir = self._sample_random_start_canonical()
        else:
            row = h // 2
            x_tail = (w - length) // 2
            x_head = x_tail + length - 1
            canon_coords = [(row, x_head - k) for k in range(length)]
            canon_dir = Direction.RIGHT

        for r, c in canon_coords:
            tr, tc = transform_coord(r, c, h, w, sym)
            cell = tr * w + tc
            self._snake.append(cell)
            self._remove_empty(cell)

        self._direction = transform_direction(canon_dir, sym)
        self._set_big_egg(None, 0)
        self._normal_eggs_eaten = 0
        self._score = 0
        self._steps = 0
        self._steps_since_food = 0
        self._pending_growth = 0
        self._terminated = False
        self._truncated = False
        self._won = False
        self._death_reason = DeathReason.NONE
        self._spawn_food()

    def set_custom_state(
        self,
        snake: Sequence[tuple[int, int]],
        direction: Direction,
        food: tuple[int, int] | None,
        *,
        big_egg: tuple[int, int] | None = None,
        big_egg_timer: int = 0,
        normal_eggs_eaten: int = 0,
        score: int = 0,
        steps: int = 0,
        steps_since_food: int = 0,
        pending_growth: int = 0,
        seed: int | None = None,
        symmetry: int | Symmetry | None = None,
    ) -> None:
        """Load an arbitrary valid board state (useful for tests, MCTS & curriculum RL)."""
        if not snake:
            raise ValueError("Snake must contain at least one segment.")
        if pending_growth < 0:
            raise ValueError(f"pending_growth must be >= 0, got {pending_growth}.")
        if score < 0 or steps < 0 or steps_since_food < 0 or normal_eggs_eaten < 0:
            raise ValueError("score, steps, steps_since_food, and normal_eggs_eaten must be >= 0.")
        if big_egg_timer < 0:
            raise ValueError(f"big_egg_timer must be >= 0, got {big_egg_timer}.")

        w, h = self._width, self._height
        seen: set[int] = set()
        cells: list[int] = []
        for r, c in snake:
            if not (0 <= r < h and 0 <= c < w):
                raise ValueError(f"Snake segment {(r, c)} out of bounds for {h}x{w}.")
            cell = r * w + c
            if cell in seen:
                raise ValueError(f"Duplicate snake segment at {(r, c)}.")
            seen.add(cell)
            cells.append(cell)

        food_cell: int | None = None
        if food is not None:
            fr, fc = food
            if not (0 <= fr < h and 0 <= fc < w):
                raise ValueError(f"Food {(fr, fc)} out of bounds for {h}x{w}.")
            food_cell = fr * w + fc
            if food_cell in seen:
                raise ValueError(f"Food {(fr, fc)} overlaps the snake.")
        elif len(cells) < self._area:
            raise ValueError("food can only be None when the snake fills the entire board.")

        if big_egg is not None:
            br, bc = big_egg
            if not (0 <= br < h - 1 and 0 <= bc < w - 1):
                raise ValueError(
                    f"2x2 big_egg top-left {(br, bc)} out of bounds for {h}x{w}."
                )
            be_cells = (
                br * w + bc,
                br * w + bc + 1,
                (br + 1) * w + bc,
                (br + 1) * w + bc + 1,
            )
            for c_be in be_cells:
                if c_be in seen:
                    raise ValueError(f"big_egg at {(br, bc)} overlaps the snake.")
                if c_be == food_cell:
                    raise ValueError(f"big_egg at {(br, bc)} overlaps normal food.")
            if big_egg_timer <= 0:
                big_egg_timer = self.config.big_egg_duration_steps

        if symmetry is not None:
            sym = Symmetry(symmetry)
            validate_symmetry_for_shape(sym, h, w)
            self._symmetry = sym

        if seed is not None:
            self._rng_state = init_seed(seed)

        self._reset_free_list(self._symmetry)
        self._snake.clear()
        for cell in cells:
            self._snake.append(cell)
            self._remove_empty(cell)

        self._direction = Direction(direction)
        self._food = food_cell
        self._set_big_egg(big_egg, big_egg_timer)
        self._normal_eggs_eaten = normal_eggs_eaten
        self._score = score
        self._steps = steps
        self._steps_since_food = steps_since_food
        self._pending_growth = pending_growth
        self._won = self._empty_count == 0
        self._terminated = self._won
        self._truncated = False
        self._death_reason = DeathReason.NONE

    # ------------------------------------------------------------------
    # Action resolution & masks
    # ------------------------------------------------------------------

    def resolve_direction(self, action: int) -> Direction:
        """Convert an integer action into the effective movement ``Direction``."""
        act = int(action)
        if self.config.action_mode == "relative":
            if act == 0:
                return self._direction
            if act == 1:
                return Direction((self._direction + 1) & 3)
            if act == 2:
                return Direction((self._direction + 3) & 3)
            raise ValueError(f"Invalid relative action {action}; expected 0, 1, or 2.")

        if act < 0 or act > 3:
            raise ValueError(f"Invalid absolute action {action}; expected 0, 1, 2, or 3.")
        if (
            len(self._snake) > 1
            and act == (self._direction ^ 2)
            and self.config.reverse_action_policy == "ignore"
        ):
            return self._direction
        return Direction(act)

    def action_mask(self) -> np.ndarray:
        """Return a boolean mask of structurally valid actions."""
        if self.config.action_mode == "relative":
            return np.ones(3, dtype=np.bool_)
        mask = np.ones(4, dtype=np.bool_)
        if len(self._snake) > 1:
            mask[self._direction ^ 2] = False
        return mask

    def is_direction_dangerous(self, direction: Direction) -> bool:
        """Return True if stepping one cell in ``direction`` would collide."""
        hr, hc = divmod(self._snake[0], self._width)
        dr, dc = DIR_DELTAS[direction]
        nr, nc = hr + dr, hc + dc
        if nr < 0 or nr >= self._height or nc < 0 or nc >= self._width:
            return True
        next_cell = nr * self._width + nc
        if self._cell_to_empty[next_cell] != -1:
            return False
        if (
            self._pending_growth == 0
            and len(self._snake) > 2
            and next_cell == self._snake[-1]
        ):
            return False
        return True

    def safe_action_mask(self) -> np.ndarray:
        """Return a boolean mask of actions that do not cause immediate death."""
        n = self.config.num_actions
        mask = np.zeros(n, dtype=np.bool_)
        for a in range(n):
            eff_dir = self.resolve_direction(a)
            mask[a] = not self.is_direction_dangerous(eff_dir)
        return mask

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------

    def step(self, action: int) -> StepResult:
        """Advance the game by one tick."""
        if self._terminated or self._truncated:
            raise RuntimeError("Cannot call step() on a finished episode; call reset() first.")

        new_dir = self.resolve_direction(action)
        w, h = self._width, self._height
        rcfg = self.config.reward

        hr, hc = divmod(self._snake[0], w)
        dr, dc = DIR_DELTAS[new_dir]
        nr, nc = hr + dr, hc + dc

        self._steps += 1
        self._steps_since_food += 1

        prev_dist = 0
        if self._food is not None and rcfg.distance_shaping_scale > 0.0:
            fr, fc = divmod(self._food, w)
            prev_dist = abs(hr - fr) + abs(hc - fc)

        # 1. Wall collision
        if nr < 0 or nr >= h or nc < 0 or nc >= w:
            self._terminated = True
            self._death_reason = DeathReason.WALL
            return StepResult(
                reward=rcfg.step_penalty + rcfg.death_reward,
                terminated=True,
                truncated=False,
                ate_food=False,
                ate_big_egg=False,
                won=False,
                death_reason=DeathReason.WALL,
                score=self._score,
                length=len(self._snake),
                steps=self._steps,
                steps_since_food=self._steps_since_food,
                normal_eggs_eaten=self._normal_eggs_eaten,
                big_egg_timer=self._big_egg_timer,
            )

        next_cell = nr * w + nc
        ate_food = self._food is not None and next_cell == self._food
        ate_big_egg = bool(self._big_egg_cells) and next_cell in self._big_egg_cells
        grows_this_step = (
            ate_food
            or (ate_big_egg and self.config.big_egg_growth > 0)
            or (self._pending_growth > 0)
        )
        tail_vacates = not grows_this_step
        old_tail = self._snake[-1]

        # 2. Self collision (vacating tail is legal for length > 2)
        if self._cell_to_empty[next_cell] == -1:
            entering_vacating_tail = (
                tail_vacates and next_cell == old_tail and len(self._snake) > 2
            )
            if not entering_vacating_tail:
                self._terminated = True
                self._death_reason = DeathReason.SELF
                return StepResult(
                    reward=rcfg.step_penalty + rcfg.death_reward,
                    terminated=True,
                    truncated=False,
                    ate_food=False,
                    ate_big_egg=False,
                    won=False,
                    death_reason=DeathReason.SELF,
                    score=self._score,
                    length=len(self._snake),
                    steps=self._steps,
                    steps_since_food=self._steps_since_food,
                    normal_eggs_eaten=self._normal_eggs_eaten,
                    big_egg_timer=self._big_egg_timer,
                )

        # 3. Commit movement
        self._direction = new_dir
        if tail_vacates:
            popped_tail = self._snake.pop()
            self._add_empty(popped_tail)
        elif (not ate_food) and (not (ate_big_egg and self.config.big_egg_growth > 0)):
            # Grew from pending_growth
            self._pending_growth -= 1

        self._snake.appendleft(next_cell)
        self._remove_empty(next_cell)

        # 4. Handle Big Egg eating / timer countdown
        reward = rcfg.step_penalty
        if ate_big_egg:
            self._score += self.config.big_egg_points
            self._steps_since_food = 0
            if self.config.big_egg_growth > 1:
                self._pending_growth += self.config.big_egg_growth - 1
            self._set_big_egg(None, 0)
            reward += rcfg.big_egg_reward
            if self._empty_count == 0:
                self._won = True
                self._terminated = True
                self._food = None
                self._death_reason = DeathReason.NONE
                reward += rcfg.win_reward
                return StepResult(
                    reward=reward,
                    terminated=True,
                    truncated=False,
                    ate_food=False,
                    ate_big_egg=True,
                    won=True,
                    death_reason=DeathReason.NONE,
                    score=self._score,
                    length=len(self._snake),
                    steps=self._steps,
                    steps_since_food=0,
                    normal_eggs_eaten=self._normal_eggs_eaten,
                    big_egg_timer=0,
                )
        elif self._big_egg is not None:
            self._big_egg_timer -= 1
            if self._big_egg_timer <= 0:
                self._set_big_egg(None, 0)

        # 5. Handle Normal Egg eating & spawning (+ Big Egg trigger after every 4 normal eggs)
        if ate_food:
            self._score += 1
            self._normal_eggs_eaten += 1
            self._steps_since_food = 0
            self._pending_growth += self.config.growth_per_food - 1
            reward += rcfg.food_reward

            if self._empty_count == 0:
                self._won = True
                self._terminated = True
                self._food = None
                self._set_big_egg(None, 0)
                self._death_reason = DeathReason.NONE
                reward += rcfg.win_reward
                return StepResult(
                    reward=reward,
                    terminated=True,
                    truncated=False,
                    ate_food=True,
                    ate_big_egg=False,
                    won=True,
                    death_reason=DeathReason.NONE,
                    score=self._score,
                    length=len(self._snake),
                    steps=self._steps,
                    steps_since_food=0,
                    normal_eggs_eaten=self._normal_eggs_eaten,
                    big_egg_timer=0,
                )

            spawn_big_egg_now = (
                self.config.enable_big_egg
                and (self._normal_eggs_eaten % self.config.big_egg_every == 0)
            )
            if spawn_big_egg_now:
                # Clear any previous un-eaten big egg before spawning fresh normal + big egg
                self._set_big_egg(None, 0)

            self._spawn_food()

            if spawn_big_egg_now:
                self._try_spawn_big_egg()
        elif not ate_big_egg:
            if self._food is not None and rcfg.distance_shaping_scale > 0.0:
                fr, fc = divmod(self._food, w)
                new_dist = abs(nr - fr) + abs(nc - fc)
                reward += (
                    rcfg.distance_shaping_scale
                    * (prev_dist - rcfg.shaping_gamma * new_dist)
                    / (w + h)
                )

        # 6. Check truncation limits (starvation or hard episode cap)
        if self._max_no_food is not None and self._steps_since_food >= self._max_no_food:
            self._truncated = True
            self._death_reason = DeathReason.STARVATION
            reward += rcfg.truncation_reward
        elif (
            self.config.max_episode_steps is not None
            and self._steps >= self.config.max_episode_steps
        ):
            self._truncated = True
            self._death_reason = DeathReason.MAX_STEPS
            reward += rcfg.truncation_reward

        return StepResult(
            reward=reward,
            terminated=self._terminated,
            truncated=self._truncated,
            ate_food=ate_food,
            ate_big_egg=ate_big_egg,
            won=False,
            death_reason=self._death_reason,
            score=self._score,
            length=len(self._snake),
            steps=self._steps,
            steps_since_food=self._steps_since_food,
            normal_eggs_eaten=self._normal_eggs_eaten,
            big_egg_timer=self._big_egg_timer,
        )

    # ------------------------------------------------------------------
    # State snapshot, seeded branching, and symmetry-equivariant cloning
    # ------------------------------------------------------------------

    def get_state(self) -> GameState:
        """Return an immutable snapshot of the entire game and PRNG state."""
        return GameState(
            config=self.config,
            snake=tuple(self._snake),
            empty_cells=tuple(self._empty_cells[: self._empty_count]),
            direction=self._direction,
            food=self._food,
            big_egg=self._big_egg,
            big_egg_timer=self._big_egg_timer,
            normal_eggs_eaten=self._normal_eggs_eaten,
            symmetry=int(self._symmetry),
            score=self._score,
            steps=self._steps,
            steps_since_food=self._steps_since_food,
            pending_growth=self._pending_growth,
            terminated=self._terminated,
            truncated=self._truncated,
            won=self._won,
            death_reason=self._death_reason,
            rng_state=self._rng_state,
        )

    def set_state(self, state: GameState, *, seed: int | None = None) -> None:
        """Restore the game to a saved ``GameState``, optionally overriding its RNG seed."""
        if state.config.width != self._width or state.config.height != self._height:
            raise ValueError("Cannot load GameState from a different board size.")
        if len(state.snake) + len(state.empty_cells) != self._area:
            raise ValueError(
                "Corrupted GameState: snake and empty_cells do not partition board."
            )
        self._snake = deque(state.snake)
        self._empty_count = len(state.empty_cells)
        self._empty_cells = list(state.empty_cells) + list(state.snake)
        self._cell_to_empty = [-1] * self._area
        for idx, cell in enumerate(state.empty_cells):
            self._cell_to_empty[cell] = idx
        self._direction = state.direction
        self._food = state.food
        self._set_big_egg(state.big_egg, state.big_egg_timer)
        self._normal_eggs_eaten = state.normal_eggs_eaten
        self._symmetry = Symmetry(state.symmetry)
        self._score = state.score
        self._steps = state.steps
        self._steps_since_food = state.steps_since_food
        self._pending_growth = state.pending_growth
        self._terminated = state.terminated
        self._truncated = state.truncated
        self._won = state.won
        self._death_reason = state.death_reason
        self._rng_state = state.rng_state if seed is None else init_seed(seed)

    def clone(self, *, seed: int | None = None) -> SnakeGame:
        """Create an independent copy from this exact point.

        If ``seed`` is provided, the clone's PRNG is re-seeded to ``seed`` so
        multiple rollouts branched from this checkpoint can share identical
        common random numbers (or use distinct seeds).
        """
        copy_game = SnakeGame.__new__(SnakeGame)
        copy_game.config = self.config
        copy_game._width = self._width
        copy_game._height = self._height
        copy_game._area = self._area
        copy_game._max_no_food = self._max_no_food
        copy_game._symmetry = self._symmetry
        copy_game._snake = deque(self._snake)
        copy_game._empty_cells = self._empty_cells.copy()
        copy_game._cell_to_empty = self._cell_to_empty.copy()
        copy_game._empty_count = self._empty_count
        copy_game._direction = self._direction
        copy_game._food = self._food
        copy_game._big_egg = self._big_egg
        copy_game._big_egg_cells = self._big_egg_cells
        copy_game._big_egg_timer = self._big_egg_timer
        copy_game._normal_eggs_eaten = self._normal_eggs_eaten
        copy_game._score = self._score
        copy_game._steps = self._steps
        copy_game._steps_since_food = self._steps_since_food
        copy_game._pending_growth = self._pending_growth
        copy_game._terminated = self._terminated
        copy_game._truncated = self._truncated
        copy_game._won = self._won
        copy_game._death_reason = self._death_reason
        copy_game._rng_state = self._rng_state if seed is None else init_seed(seed)
        return copy_game

    def fork(
        self,
        num_branches: int,
        *,
        seed: int | Sequence[int] | None = None,
    ) -> list[SnakeGame]:
        """Spawn ``num_branches`` independent games from this exact checkpoint.

        Args:
            num_branches: Number of branched games to create (>= 1).
            seed:
              - ``int``: all branches share this exact deterministic seed from here.
              - ``Sequence[int]`` of length ``num_branches``: per-branch seed.
              - ``None``: all branches keep this game's current RNG state.
        """
        if num_branches < 1:
            raise ValueError(f"num_branches must be >= 1, got {num_branches}.")
        if seed is None or isinstance(seed, (int, np.integer)):
            s_val = None if seed is None else int(seed)
            return [self.clone(seed=s_val) for _ in range(num_branches)]
        if len(seed) != num_branches:
            raise ValueError(
                f"Expected {num_branches} seeds, got {len(seed)}."
            )
        return [self.clone(seed=int(s)) for s in seed]

    def transformed(
        self,
        symmetry: int | Symmetry,
        *,
        seed: int | None = None,
    ) -> SnakeGame:
        """Return a mirrored/flipped/rotated copy that preserves exact seeded equivariance.

        Transforming all coordinates AND the free-list order by ``symmetry`` guarantees
        that applying transformed actions ``T(a)`` to the returned game produces the exact
        transformed sequence of states, normal egg spawns, and 2x2 big egg spawns!
        """
        sym = Symmetry(symmetry)
        h, w = self._height, self._width
        validate_symmetry_for_shape(sym, h, w)

        new_sym = compose_symmetry(sym, self._symmetry)
        new_cfg = replace(self.config, symmetry=int(new_sym))

        copy_game = SnakeGame.__new__(SnakeGame)
        copy_game.config = new_cfg
        copy_game._width = w
        copy_game._height = h
        copy_game._area = self._area
        copy_game._max_no_food = self._max_no_food
        copy_game._symmetry = new_sym

        t_snake = [transform_cell(c, h, w, sym) for c in self._snake]
        t_empty_active = [
            transform_cell(self._empty_cells[i], h, w, sym)
            for i in range(self._empty_count)
        ]
        copy_game._snake = deque(t_snake)
        copy_game._empty_count = self._empty_count
        copy_game._empty_cells = t_empty_active + t_snake
        c2e = [-1] * self._area
        for idx, cell in enumerate(t_empty_active):
            c2e[cell] = idx
        copy_game._cell_to_empty = c2e

        copy_game._direction = transform_direction(self._direction, sym)
        copy_game._food = (
            None if self._food is None else transform_cell(self._food, h, w, sym)
        )
        t_be = (
            None
            if self._big_egg is None
            else transform_box_2x2(self._big_egg[0], self._big_egg[1], h, w, sym)
        )
        copy_game._set_big_egg(t_be, self._big_egg_timer)
        copy_game._normal_eggs_eaten = self._normal_eggs_eaten
        copy_game._score = self._score
        copy_game._steps = self._steps
        copy_game._steps_since_food = self._steps_since_food
        copy_game._pending_growth = self._pending_growth
        copy_game._terminated = self._terminated
        copy_game._truncated = self._truncated
        copy_game._won = self._won
        copy_game._death_reason = self._death_reason
        copy_game._rng_state = self._rng_state if seed is None else init_seed(seed)
        return copy_game

    # ------------------------------------------------------------------
    # Text visualization
    # ------------------------------------------------------------------

    def render_ascii(self) -> str:
        """Render the board as a compact ASCII grid."""
        w, h = self._width, self._height
        chars = ["."] * self._area
        for cell in self._big_egg_cells:
            chars[cell] = "B"
        for idx, cell in enumerate(self._snake):
            if idx == 0:
                chars[cell] = "^>v<"[self._direction]
            elif idx == len(self._snake) - 1:
                chars[cell] = "t"
            else:
                chars[cell] = "o"
        if self._food is not None:
            chars[self._food] = "*"
        border = "+" + "-" * (2 * w + 1) + "+"
        rows = [border]
        for r in range(h):
            row_str = " ".join(chars[r * w : (r + 1) * w])
            rows.append(f"| {row_str} |")
        rows.append(border)
        status = (
            "WON"
            if self._won
            else (self._death_reason.name if self.done else "ALIVE")
        )
        be_str = f" | BigEgg: {self._big_egg_timer}t" if self._big_egg is not None else ""
        rows.append(
            f"Score: {self._score} | Len: {len(self._snake)}/{self._area} | "
            f"Steps: {self._steps}{be_str} | Status: {status}"
        )
        return "\n".join(rows)
