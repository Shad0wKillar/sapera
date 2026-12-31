"""High-throughput NumPy-vectorized Snake environment for parallel RL rollouts.

Supports:
  - Per-environment independent SplitMix64 PRNGs (identical bit-for-bit to ``SnakeGame``)
  - 2x2 timed Big Egg bonus food with graceful endgame skipping
  - Per-environment D4 symmetries with exact seeded equivariance
  - ``load_state_to_all(state, seed=...)`` to branch N parallel rollouts from any checkpoint
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from gymnasium import spaces
from gymnasium.vector.utils import batch_space

from sapera.observations import (
    FEATURE_DIM,
    GRID_CHANNELS,
    build_observation_space,
)
from sapera.prng import init_seed, rand_below, vec_init_seeds, vec_rand_below
from sapera.symmetry import (
    Symmetry,
    transform_box_2x2,
    transform_cell,
    transform_coord,
    transform_direction,
    validate_symmetry_for_shape,
)
from sapera.types import DeathReason, Direction, GameConfig, GameState, ObsMode

_DROW = np.array([-1, 0, 1, 0], dtype=np.int32)
_DCOL = np.array([0, 1, 0, -1], dtype=np.int32)


class VectorSnakeEnv:
    """Vectorized batch Snake environment with same-step auto-reset and per-env PRNG."""

    def __init__(
        self,
        num_envs: int,
        config: GameConfig | None = None,
        *,
        obs_mode: ObsMode = "grid",
        seed: int | None = None,
        same_seed: bool = False,
        return_final_obs: bool = True,
    ) -> None:
        if num_envs < 1:
            raise ValueError(f"num_envs must be >= 1, got {num_envs}.")
        if obs_mode not in ("grid", "features", "dict"):
            raise ValueError(
                f"VectorSnakeEnv supports obs_mode in ('grid', 'features', 'dict'), "
                f"got {obs_mode!r}."
            )

        self.num_envs: int = num_envs
        self.config: GameConfig = config if config is not None else GameConfig()
        self.obs_mode: ObsMode = obs_mode
        self.return_final_obs: bool = return_final_obs

        self._w: int = self.config.width
        self._h: int = self.config.height
        self._area: int = self.config.area
        self._max_no_food: int | None = self.config.resolved_max_steps_without_food

        self.single_action_space: spaces.Discrete = spaces.Discrete(self.config.num_actions)
        self.single_observation_space: spaces.Space[Any] = build_observation_space(
            self.config, obs_mode
        )
        self.action_space = spaces.MultiDiscrete(
            np.full(num_envs, self.config.num_actions, dtype=np.int64)
        )
        self.observation_space: spaces.Space[Any] = batch_space(
            self.single_observation_space, num_envs
        )

        # Precompute symmetry lookup tables for shape-valid symmetries
        self._sym_empty_init: dict[int, np.ndarray] = {}
        self._sym_c2e_init: dict[int, np.ndarray] = {}
        self._sym_box_coords: dict[int, np.ndarray] = {}
        self._sym_box_cells: dict[int, np.ndarray] = {}
        self._precompute_symmetry_tables()

        self._start_candidates: np.ndarray | None = (
            self._build_start_candidates() if self.config.randomize_start else None
        )

        # Vectorized state buffers
        n, a = num_envs, self._area
        self._env_idx = np.arange(n, dtype=np.int32)
        self._rng_state = np.zeros(n, dtype=np.uint64)
        self._symmetry = np.full(n, int(self.config.symmetry), dtype=np.int32)

        self._body_ring = np.zeros((n, a), dtype=np.int32)
        self._head_ptr = np.zeros(n, dtype=np.int32)
        self._tail_ptr = np.zeros(n, dtype=np.int32)
        self._lengths = np.zeros(n, dtype=np.int32)
        self._head_tick = np.zeros(n, dtype=np.int32)
        self._cell_tick = np.full((n, a), -1, dtype=np.int32)

        self._empty_cells = np.zeros((n, a), dtype=np.int32)
        self._cell_to_empty = np.zeros((n, a), dtype=np.int32)
        self._empty_count = np.zeros(n, dtype=np.int32)

        self._direction = np.zeros(n, dtype=np.int32)
        self._food = np.full(n, -1, dtype=np.int32)
        self._big_egg_r = np.full(n, -1, dtype=np.int32)
        self._big_egg_c = np.full(n, -1, dtype=np.int32)
        self._big_egg_timer = np.zeros(n, dtype=np.int32)
        self._normal_eggs_eaten = np.zeros(n, dtype=np.int32)

        self._score = np.zeros(n, dtype=np.int32)
        self._steps = np.zeros(n, dtype=np.int32)
        self._steps_since_food = np.zeros(n, dtype=np.int32)
        self._pending_growth = np.zeros(n, dtype=np.int32)

        self.reset(seed=seed, same_seed=same_seed)

    # ------------------------------------------------------------------
    # Precomputation & Reset
    # ------------------------------------------------------------------

    def _precompute_symmetry_tables(self) -> None:
        h, w, a = self._h, self._w, self._area
        valid = tuple(Symmetry) if h == w else (
            Symmetry.IDENTITY, Symmetry.ROT180, Symmetry.FLIP_H, Symmetry.FLIP_V
        )
        for sym in valid:
            s = int(sym)
            empty = np.array([transform_cell(c, h, w, sym) for c in range(a)], dtype=np.int32)
            inv = np.empty(a, dtype=np.int32)
            inv[empty] = np.arange(a, dtype=np.int32)
            self._sym_empty_init[s] = empty
            self._sym_c2e_init[s] = inv

            boxes: list[tuple[int, int]] = []
            box_cells: list[tuple[int, int, int, int]] = []
            for cr in range(h - 1):
                for cc in range(w - 1):
                    tr, tc = (
                        (cr, cc)
                        if sym == Symmetry.IDENTITY
                        else transform_box_2x2(cr, cc, h, w, sym)
                    )
                    boxes.append((tr, tc))
                    c0 = tr * w + tc
                    box_cells.append((c0, c0 + 1, c0 + w, c0 + w + 1))
            self._sym_box_coords[s] = (
                np.array(boxes, dtype=np.int32) if boxes else np.zeros((0, 2), dtype=np.int32)
            )
            self._sym_box_cells[s] = (
                np.array(box_cells, dtype=np.int32)
                if box_cells
                else np.zeros((0, 4), dtype=np.int32)
            )

    def _build_start_candidates(self) -> np.ndarray:
        """Canonical start placements ``(K, 3)``: ``(head_row, head_col, direction)``."""
        w, h, length = self._w, self._h, self.config.initial_length

        def collect(require_ahead: bool) -> list[tuple[int, int, int]]:
            extra = 1 if require_ahead else 0
            out: list[tuple[int, int, int]] = []
            if length + extra <= w:
                for r in range(h):
                    for c in range(length - 1, w - extra):
                        out.append((r, c, int(Direction.RIGHT)))
                    for c in range(extra, w - length + 1):
                        out.append((r, c, int(Direction.LEFT)))
            if length + extra <= h:
                for c in range(w):
                    for r in range(length - 1, h - extra):
                        out.append((r, c, int(Direction.DOWN)))
                    for r in range(extra, h - length + 1):
                        out.append((r, c, int(Direction.UP)))
            return out

        cands = collect(require_ahead=True) or collect(require_ahead=False)
        return np.asarray(cands, dtype=np.int32)

    def _reset_indices(self, idx: np.ndarray) -> None:
        """Reset environments indexed by ``idx`` preserving each env's PRNG stream & symmetry."""
        k = idx.size
        if k == 0:
            return

        w, h, a = self._w, self._h, self._area
        init_len = self.config.initial_length

        # Initialize free lists per env's symmetry
        syms = self._symmetry[idx]
        unique_syms = np.unique(syms)
        for s_val in unique_syms:
            s_int = int(s_val)
            sub = idx[syms == s_val]
            self._empty_cells[sub] = self._sym_empty_init[s_int]
            self._cell_to_empty[sub] = self._sym_c2e_init[s_int]

        self._empty_count[idx] = a
        self._cell_tick[idx] = -1

        if self._start_candidates is not None:
            bounds = np.full(k, len(self._start_candidates), dtype=np.int32)
            self._rng_state[idx], picks = vec_rand_below(self._rng_state[idx], bounds)
            chosen = self._start_candidates[picks]
            hr = chosen[:, 0]
            hc = chosen[:, 1]
            dirs = chosen[:, 2]
        else:
            row = h // 2
            x_head = (w - init_len) // 2 + init_len - 1
            hr = np.full(k, row, dtype=np.int32)
            hc = np.full(k, x_head, dtype=np.int32)
            dirs = np.full(k, int(Direction.RIGHT), dtype=np.int32)

        # Apply per-env symmetry to initial snake placement & direction
        if unique_syms.size == 1 and int(unique_syms[0]) == 0:
            # Fast identity path
            dr = _DROW[dirs]
            dc = _DCOL[dirs]
            for pos in range(init_len):
                back = init_len - 1 - pos
                cells = (hr - back * dr) * w + (hc - back * dc)
                self._body_ring[idx, pos] = cells
                self._cell_tick[idx, cells] = pos

                e_pos = self._cell_to_empty[idx, cells]
                last_idx = self._empty_count[idx] - 1
                last_cell = self._empty_cells[idx, last_idx]
                self._empty_cells[idx, e_pos] = last_cell
                self._cell_to_empty[idx, last_cell] = e_pos
                self._cell_to_empty[idx, cells] = -1
                self._empty_count[idx] = last_idx
            self._direction[idx] = dirs
        else:
            # Transform canonical snake coords (head->tail) and remove in exact head->tail order
            # to match SnakeGame.reset() free-list permutation bit-for-bit!
            for j in range(k):
                e = int(idx[j])
                sym = Symmetry(int(syms[j]))
                dr_j, dc_j = int(_DROW[dirs[j]]), int(_DCOL[dirs[j]])
                hr_j, hc_j = int(hr[j]), int(hc[j])
                t_cells = []
                for step_back in range(init_len):
                    tr, tc = transform_coord(
                        hr_j - step_back * dr_j, hc_j - step_back * dc_j, h, w, sym
                    )
                    cell = tr * w + tc
                    t_cells.append(cell)
                    # Remove in head->tail order
                    e_pos = int(self._cell_to_empty[e, cell])
                    last_idx = int(self._empty_count[e]) - 1
                    last_cell = int(self._empty_cells[e, last_idx])
                    self._empty_cells[e, e_pos] = last_cell
                    self._cell_to_empty[e, last_cell] = e_pos
                    self._cell_to_empty[e, cell] = -1
                    self._empty_count[e] = last_idx
                # Store tail (pos 0) -> head (pos init_len - 1) in ring buffer
                for pos, cell in enumerate(reversed(t_cells)):
                    self._body_ring[e, pos] = cell
                    self._cell_tick[e, cell] = pos
                self._direction[e] = int(transform_direction(Direction(int(dirs[j])), sym))

        # Note: in the fast identity path above, segments were removed tail->head;
        # wait: if initial_length > 1, does removal order change _empty_cells vs SnakeGame?
        # Let's make identity path ALSO remove head->tail so reset matches SnakeGame bit-for-bit!
        if unique_syms.size == 1 and int(unique_syms[0]) == 0 and init_len > 1:
            # Re-remove in head->tail order for exact bit-for-bit match with SnakeGame.reset()
            self._empty_cells[idx] = self._sym_empty_init[0]
            self._cell_to_empty[idx] = self._sym_c2e_init[0]
            self._empty_count[idx] = a
            dr = _DROW[dirs]
            dc = _DCOL[dirs]
            for step_back in range(init_len):
                cells = (hr - step_back * dr) * w + (hc - step_back * dc)
                e_pos = self._cell_to_empty[idx, cells]
                last_idx = self._empty_count[idx] - 1
                last_cell = self._empty_cells[idx, last_idx]
                self._empty_cells[idx, e_pos] = last_cell
                self._cell_to_empty[idx, last_cell] = e_pos
                self._cell_to_empty[idx, cells] = -1
                self._empty_count[idx] = last_idx

        self._tail_ptr[idx] = 0
        self._head_ptr[idx] = init_len - 1
        self._lengths[idx] = init_len
        self._head_tick[idx] = init_len - 1
        self._big_egg_r[idx] = -1
        self._big_egg_c[idx] = -1
        self._big_egg_timer[idx] = 0
        self._normal_eggs_eaten[idx] = 0
        self._score[idx] = 0
        self._steps[idx] = 0
        self._steps_since_food[idx] = 0
        self._pending_growth[idx] = 0

        # Spawn initial normal egg uniformly among empty cells
        self._rng_state[idx], r_idx = vec_rand_below(
            self._rng_state[idx], self._empty_count[idx]
        )
        self._food[idx] = self._empty_cells[idx, r_idx]

    def reset(
        self,
        *,
        seed: int | Sequence[int] | None = None,
        same_seed: bool = False,
        symmetries: int | Sequence[int] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        """Reset all ``num_envs`` environments.

        Args:
            seed:
              - ``None``: random independent seeds per env (or keeps existing streams if already seeded).
              - ``int`` with ``same_seed=False`` (default): distinct deterministic seeds
                ``[seed, seed+1, ..., seed+N-1]``.
              - ``int`` with ``same_seed=True``: ALL ``N`` envs share the exact same ``seed``.
              - ``Sequence[int]`` of length ``N``: explicit per-env seeds.
            symmetries: Optional symmetry (int 0..7) or per-env sequence of symmetries.
        """
        n = self.num_envs
        if seed is not None:
            if isinstance(seed, (int, np.integer)) and not isinstance(seed, bool):
                if same_seed:
                    self._rng_state = vec_init_seeds(int(seed), n)
                else:
                    self._rng_state = vec_init_seeds(
                        [int(seed) + i for i in range(n)], n
                    )
            else:
                self._rng_state = vec_init_seeds(list(seed), n)
        elif np.all(self._rng_state == 0):
            self._rng_state = vec_init_seeds(None, n)

        if symmetries is not None:
            if isinstance(symmetries, (int, np.integer)):
                sym = Symmetry(int(symmetries))
                validate_symmetry_for_shape(sym, self._h, self._w)
                self._symmetry[:] = int(sym)
            else:
                if len(symmetries) != n:
                    raise ValueError(f"Expected {n} symmetries, got {len(symmetries)}.")
                for s in symmetries:
                    validate_symmetry_for_shape(Symmetry(int(s)), self._h, self._w)
                self._symmetry[:] = np.asarray(symmetries, dtype=np.int32)

        self._reset_indices(self._env_idx)
        return self._encode_obs(), {
            "score": self._score.copy(),
            "length": self._lengths.copy(),
            "steps": self._steps.copy(),
            "normal_eggs_eaten": self._normal_eggs_eaten.copy(),
            "big_egg_timer": self._big_egg_timer.copy(),
            "action_mask": self.action_masks(),
        }

    # ------------------------------------------------------------------
    # Action masks & Observations
    # ------------------------------------------------------------------

    def action_masks(self) -> np.ndarray:
        """Return boolean array of shape ``(num_envs, num_actions)``."""
        if self.config.action_mode == "relative":
            return np.ones((self.num_envs, 3), dtype=np.bool_)
        masks = np.ones((self.num_envs, 4), dtype=np.bool_)
        gt1 = np.flatnonzero(self._lengths > 1)
        if gt1.size > 0:
            masks[gt1, self._direction[gt1] ^ 2] = False
        return masks

    def _encode_grid_subset(self, idx: np.ndarray) -> np.ndarray:
        k = idx.size
        h, w = self._h, self._w
        grid = np.zeros((k, GRID_CHANNELS, h, w), dtype=np.float32)

        # Channel 0: Head
        heads = self._body_ring[idx, self._head_ptr[idx]]
        hr, hc = heads // w, heads % w
        ar = np.arange(k, dtype=np.int32)
        grid[ar, 0, hr, hc] = 1.0

        # Channel 1: Body order gradient (O(1) via monotonic cell_tick)
        ticks = self._cell_tick[idx]
        lengths = self._lengths[idx][:, None].astype(np.float32)
        base = (self._head_tick[idx] - self._lengths[idx])[:, None]
        grad = np.where(ticks >= 0, (ticks - base).astype(np.float32) / lengths, 0.0)
        grid[:, 1, :, :] = grad.reshape(k, h, w)

        # Channel 2: Tail
        tails = self._body_ring[idx, self._tail_ptr[idx]]
        tr, tc = tails // w, tails % w
        grid[ar, 2, tr, tc] = 1.0

        # Channel 3: Normal egg
        foods = self._food[idx]
        has_food = foods >= 0
        if has_food.any():
            f_sub = np.flatnonzero(has_food)
            fc_cells = foods[f_sub]
            grid[f_sub, 3, fc_cells // w, fc_cells % w] = 1.0

        # Channel 4: 2x2 Big egg timer intensity
        be_r = self._big_egg_r[idx]
        be_t = self._big_egg_timer[idx]
        has_be = (be_r >= 0) & (be_t > 0)
        if has_be.any():
            b_sub = np.flatnonzero(has_be)
            br = be_r[b_sub]
            bc = self._big_egg_c[idx[b_sub]]
            vals = np.minimum(
                1.0,
                be_t[b_sub].astype(np.float32) / float(self.config.big_egg_duration_steps),
            )
            grid[b_sub, 4, br, bc] = vals
            grid[b_sub, 4, br, bc + 1] = vals
            grid[b_sub, 4, br + 1, bc] = vals
            grid[b_sub, 4, br + 1, bc + 1] = vals

        return grid

    def _cardinal_danger_subset(
        self,
        idx: np.ndarray,
        hr: np.ndarray,
        hc: np.ndarray,
        tails: np.ndarray,
    ) -> np.ndarray:
        k = idx.size
        w, h = self._w, self._h
        danger = np.zeros((k, 4), dtype=np.bool_)
        can_enter_tail = (self._pending_growth[idx] == 0) & (self._lengths[idx] > 2)

        for d in range(4):
            nr = hr + _DROW[d]
            nc = hc + _DCOL[d]
            oob = (nr < 0) | (nr >= h) | (nc < 0) | (nc >= w)
            safe_cell = np.where(oob, 0, nr * w + nc)
            occ = self._cell_to_empty[idx, safe_cell] == -1
            vac_tail = can_enter_tail & (safe_cell == tails)
            danger[:, d] = oob | (occ & (~vac_tail))
        return danger

    def _encode_features_subset(self, idx: np.ndarray) -> np.ndarray:
        k = idx.size
        w, h, a = self._w, self._h, self._area
        feat = np.zeros((k, FEATURE_DIM), dtype=np.float32)
        ar = np.arange(k, dtype=np.int32)

        heads = self._body_ring[idx, self._head_ptr[idx]]
        tails = self._body_ring[idx, self._tail_ptr[idx]]
        hr, hc = heads // w, heads % w
        tr, tc = tails // w, tails % w
        dirs = self._direction[idx]

        card_danger = self._cardinal_danger_subset(idx, hr, hc, tails)
        d_straight = dirs
        d_right = (dirs + 1) & 3
        d_left = (dirs + 3) & 3

        # 0..2: relative danger
        feat[:, 0] = card_danger[ar, d_straight].astype(np.float32)
        feat[:, 1] = card_danger[ar, d_right].astype(np.float32)
        feat[:, 2] = card_danger[ar, d_left].astype(np.float32)

        # 3..6: heading one-hot
        feat[ar, 3 + dirs] = 1.0

        # 7..12: normal egg indicators and offset
        foods = self._food[idx]
        has_food = foods >= 0
        if has_food.any():
            fr = np.where(has_food, foods // w, hr)
            fc = np.where(has_food, foods % w, hc)
            hf = has_food.astype(np.float32)
            feat[:, 7] = (fr < hr).astype(np.float32) * hf
            feat[:, 8] = (fc > hc).astype(np.float32) * hf
            feat[:, 9] = (fr > hr).astype(np.float32) * hf
            feat[:, 10] = (fc < hc).astype(np.float32) * hf
            feat[:, 11] = ((fr - hr) / float(h)) * hf
            feat[:, 12] = ((fc - hc) / float(w)) * hf

        # 13..14: tail offset
        feat[:, 13] = (tr - hr) / float(h)
        feat[:, 14] = (tc - hc) / float(w)

        # 15..18: cardinal clearances
        card_clear = np.zeros((k, 4), dtype=np.float32)
        for d in range(4):
            dr_d = int(_DROW[d])
            dc_d = int(_DCOL[d])
            max_span = (h - 1) if dr_d != 0 else (w - 1)
            if max_span <= 0:
                continue
            active = ~card_danger[:, d]
            steps_free = active.astype(np.int32)
            r = hr + dr_d
            c = hc + dc_d
            while active.any():
                r = r + dr_d
                c = c + dc_d
                in_b = active & (r >= 0) & (r < h) & (c >= 0) & (c < w)
                if not in_b.any():
                    break
                sub = np.flatnonzero(in_b)
                cells = r[sub] * w + c[sub]
                free = self._cell_to_empty[idx[sub], cells] != -1
                active[:] = False
                still = sub[free]
                if still.size == 0:
                    break
                active[still] = True
                steps_free[still] += 1
            card_clear[:, d] = steps_free.astype(np.float32) / float(max_span)

        feat[:, 15:19] = card_clear
        feat[:, 19] = card_clear[ar, d_straight]
        feat[:, 20] = card_clear[ar, d_right]
        feat[:, 21] = card_clear[ar, d_left]

        # 22..23: fill ratio & starvation ratio
        feat[:, 22] = self._lengths[idx].astype(np.float32) / float(a)
        if self._max_no_food is not None and self._max_no_food > 0:
            feat[:, 23] = np.minimum(
                1.0,
                self._steps_since_food[idx].astype(np.float32) / float(self._max_no_food),
            )

        # 24..27: 2x2 big egg features
        be_r = self._big_egg_r[idx]
        be_t = self._big_egg_timer[idx]
        has_be = (be_r >= 0) & (be_t > 0)
        if has_be.any():
            b_sub = np.flatnonzero(has_be)
            br = be_r[b_sub].astype(np.float32)
            bc = self._big_egg_c[idx[b_sub]].astype(np.float32)
            feat[b_sub, 24] = 1.0
            feat[b_sub, 25] = np.minimum(
                1.0,
                be_t[b_sub].astype(np.float32) / float(self.config.big_egg_duration_steps),
            )
            feat[b_sub, 26] = ((br + 0.5) - hr[b_sub]) / float(h)
            feat[b_sub, 27] = ((bc + 0.5) - hc[b_sub]) / float(w)

        return feat

    def _encode_obs_subset(self, idx: np.ndarray) -> Any:
        if self.obs_mode == "grid":
            return self._encode_grid_subset(idx)
        if self.obs_mode == "features":
            return self._encode_features_subset(idx)
        masks = self.action_masks()[idx].astype(np.int8)
        return {
            "grid": self._encode_grid_subset(idx),
            "features": self._encode_features_subset(idx),
            "action_mask": masks,
        }

    def _encode_obs(self) -> Any:
        return self._encode_obs_subset(self._env_idx)

    # ------------------------------------------------------------------
    # Food & Big Egg Spawning Helpers
    # ------------------------------------------------------------------

    def _spawn_food_for_envs(self, need_food: np.ndarray) -> None:
        """Spawn normal eggs for ``need_food`` envs, excluding active 2x2 big eggs."""
        if need_food.size == 0:
            return
        has_be = self._big_egg_r[need_food] >= 0

        # Fast vectorized path: no active big egg
        no_be = need_food[~has_be]
        if no_be.size > 0:
            self._rng_state[no_be], r_idx = vec_rand_below(
                self._rng_state[no_be], self._empty_count[no_be]
            )
            self._food[no_be] = self._empty_cells[no_be, r_idx]

        # Rare path: active big egg exists while normal egg respawns
        with_be = need_food[has_be]
        if with_be.size > 0:
            w = self._w
            for e_np in with_be:
                e = int(e_np)
                br, bc = int(self._big_egg_r[e]), int(self._big_egg_c[e])
                be_set = {br * w + bc, br * w + bc + 1, (br + 1) * w + bc, (br + 1) * w + bc + 1}
                ec = int(self._empty_count[e])
                cands = [int(c) for c in self._empty_cells[e, :ec] if int(c) not in be_set]
                if not cands:
                    # Endgame safety: despawn big egg so normal egg can spawn
                    self._big_egg_r[e] = -1
                    self._big_egg_c[e] = -1
                    self._big_egg_timer[e] = 0
                    new_st, r_i = rand_below(int(self._rng_state[e]), ec)
                    self._rng_state[e] = np.uint64(new_st)
                    self._food[e] = self._empty_cells[e, r_i]
                else:
                    new_st, r_i = rand_below(int(self._rng_state[e]), len(cands))
                    self._rng_state[e] = np.uint64(new_st)
                    self._food[e] = cands[r_i]

    def _spawn_big_egg_for_envs(self, trigger_envs: np.ndarray) -> None:
        """Spawn 2x2 big eggs in exact symmetry-equivariant order for ``trigger_envs``."""
        if trigger_envs.size == 0 or self._h < 2 or self._w < 2:
            return
        dur = self.config.big_egg_duration_steps
        for e_np in trigger_envs:
            e = int(e_np)
            s = int(self._symmetry[e])
            box_cells = self._sym_box_cells[s]  # (M, 4)
            if box_cells.shape[0] == 0:
                continue
            food_c = int(self._food[e])
            c2e = self._cell_to_empty[e]
            free_mask = np.all((c2e[box_cells] != -1) & (box_cells != food_c), axis=1)
            valid_idx = np.flatnonzero(free_mask)
            if valid_idx.size == 0:
                self._big_egg_r[e] = -1
                self._big_egg_c[e] = -1
                self._big_egg_timer[e] = 0
                continue
            new_st, pick = rand_below(int(self._rng_state[e]), int(valid_idx.size))
            self._rng_state[e] = np.uint64(new_st)
            chosen_box = int(valid_idx[pick])
            coords = self._sym_box_coords[s][chosen_box]
            self._big_egg_r[e] = int(coords[0])
            self._big_egg_c[e] = int(coords[1])
            self._big_egg_timer[e] = dur

    # ------------------------------------------------------------------
    # Vectorized Step
    # ------------------------------------------------------------------

    def step(
        self, actions: np.ndarray | list[int]
    ) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        """Step all ``num_envs`` games in parallel with same-step auto-reset."""
        act = np.asarray(actions, dtype=np.int32)
        if act.shape != (self.num_envs,):
            raise ValueError(
                f"Expected actions of shape ({self.num_envs},), got {act.shape}."
            )
        if (act < 0).any() or (act >= self.config.num_actions).any():
            raise ValueError(
                f"Actions out of bounds [0, {self.config.num_actions - 1}]."
            )

        w, h, a = self._w, self._h, self._area
        env_idx = self._env_idx
        rcfg = self.config.reward

        # 1. Resolve directions
        if self.config.action_mode == "relative":
            delta = np.where(act == 0, 0, np.where(act == 1, 1, 3))
            new_dir = (self._direction + delta) & 3
        else:
            if self.config.reverse_action_policy == "ignore":
                is_rev = (self._lengths > 1) & (act == (self._direction ^ 2))
                new_dir = np.where(is_rev, self._direction, act)
            else:
                new_dir = act

        # 2. Next head coordinates
        head_cells = self._body_ring[env_idx, self._head_ptr]
        hr = head_cells // w
        hc = head_cells % w
        nr = hr + _DROW[new_dir]
        nc = hc + _DCOL[new_dir]

        self._steps += 1
        self._steps_since_food += 1

        use_shaping = rcfg.distance_shaping_scale > 0.0
        if use_shaping:
            has_food_pre = self._food >= 0
            fr_pre = np.where(has_food_pre, self._food // w, hr)
            fc_pre = np.where(has_food_pre, self._food % w, hc)
            prev_dist = np.abs(hr - fr_pre) + np.abs(hc - fc_pre)

        # 3. Collisions & eating checks
        hit_wall = (nr < 0) | (nr >= h) | (nc < 0) | (nc >= w)
        next_cell = np.where(hit_wall, 0, nr * w + nc)

        ate_food = (~hit_wall) & (self._food >= 0) & (next_cell == self._food)
        has_be = self._big_egg_r >= 0
        ate_big_egg = (
            (~hit_wall)
            & has_be
            & (nr >= self._big_egg_r)
            & (nr <= self._big_egg_r + 1)
            & (nc >= self._big_egg_c)
            & (nc <= self._big_egg_c + 1)
        )
        big_egg_grows = ate_big_egg & (self.config.big_egg_growth > 0)
        grows_this_step = ate_food | big_egg_grows | (self._pending_growth > 0)
        tail_vacates = (~hit_wall) & (~grows_this_step)
        old_tail = self._body_ring[env_idx, self._tail_ptr]

        occupied = self._cell_to_empty[env_idx, next_cell] == -1
        entering_vacating_tail = (
            tail_vacates & (next_cell == old_tail) & (self._lengths > 2)
        )
        hit_self = (~hit_wall) & occupied & (~entering_vacating_tail)

        died = hit_wall | hit_self
        alive = ~died

        # 4. Commit movement for alive envs
        self._direction[alive] = new_dir[alive]

        vac = np.flatnonzero(alive & tail_vacates)
        if vac.size > 0:
            ot = old_tail[vac]
            self._cell_tick[vac, ot] = -1
            ec = self._empty_count[vac]
            self._empty_cells[vac, ec] = ot
            self._cell_to_empty[vac, ot] = ec
            self._empty_count[vac] = ec + 1
            self._tail_ptr[vac] = (self._tail_ptr[vac] + 1) % a
            self._lengths[vac] -= 1

        grow_pend = alive & (~ate_food) & (~big_egg_grows) & (self._pending_growth > 0)
        if grow_pend.any():
            self._pending_growth[grow_pend] -= 1

        alv = np.flatnonzero(alive)
        if alv.size > 0:
            nc_alv = next_cell[alv]
            e_pos = self._cell_to_empty[alv, nc_alv]
            last_idx = self._empty_count[alv] - 1
            last_cell = self._empty_cells[alv, last_idx]
            self._empty_cells[alv, e_pos] = last_cell
            self._cell_to_empty[alv, last_cell] = e_pos
            self._cell_to_empty[alv, nc_alv] = -1
            self._empty_count[alv] = last_idx

            hp = (self._head_ptr[alv] + 1) % a
            self._head_ptr[alv] = hp
            self._body_ring[alv, hp] = nc_alv
            self._head_tick[alv] += 1
            self._cell_tick[alv, nc_alv] = self._head_tick[alv]
            self._lengths[alv] += 1

        # 5. Rewards, Big Egg eating/countdown, Normal Egg eating/spawning
        rewards = np.full(self.num_envs, rcfg.step_penalty, dtype=np.float32)
        if died.any():
            rewards[died] += rcfg.death_reward

        won = np.zeros(self.num_envs, dtype=np.bool_)

        # Big egg eaten
        ate_be_alive = alive & ate_big_egg
        if ate_be_alive.any():
            self._score[ate_be_alive] += self.config.big_egg_points
            self._steps_since_food[ate_be_alive] = 0
            if self.config.big_egg_growth > 1:
                self._pending_growth[ate_be_alive] += self.config.big_egg_growth - 1
            self._big_egg_r[ate_be_alive] = -1
            self._big_egg_c[ate_be_alive] = -1
            self._big_egg_timer[ate_be_alive] = 0
            rewards[ate_be_alive] += rcfg.big_egg_reward

            be_won = ate_be_alive & (self._empty_count == 0)
            if be_won.any():
                won |= be_won
                self._food[be_won] = -1
                rewards[be_won] += rcfg.win_reward

        # Decrement active big egg timer on alive envs that did NOT eat the big egg
        tick_be = alive & (~ate_be_alive) & (self._big_egg_r >= 0)
        if tick_be.any():
            self._big_egg_timer[tick_be] -= 1
            expired = tick_be & (self._big_egg_timer <= 0)
            if expired.any():
                self._big_egg_r[expired] = -1
                self._big_egg_c[expired] = -1
                self._big_egg_timer[expired] = 0

        # Normal egg eaten
        ate_f_alive = alive & ate_food
        if ate_f_alive.any():
            self._score[ate_f_alive] += 1
            self._normal_eggs_eaten[ate_f_alive] += 1
            self._steps_since_food[ate_f_alive] = 0
            self._pending_growth[ate_f_alive] += self.config.growth_per_food - 1
            rewards[ate_f_alive] += rcfg.food_reward

            f_won = ate_f_alive & (self._empty_count == 0)
            if f_won.any():
                won |= f_won
                self._food[f_won] = -1
                self._big_egg_r[f_won] = -1
                self._big_egg_c[f_won] = -1
                self._big_egg_timer[f_won] = 0
                rewards[f_won] += rcfg.win_reward

            need_food = np.flatnonzero(ate_f_alive & (~f_won))
            if need_food.size > 0:
                spawn_be_mask = (
                    self.config.enable_big_egg
                    and ((self._normal_eggs_eaten[need_food] % self.config.big_egg_every) == 0)
                )
                be_triggers = (
                    need_food[spawn_be_mask]
                    if self.config.enable_big_egg
                    else np.empty(0, dtype=np.int32)
                )
                if be_triggers.size > 0:
                    # Clear any previous active big egg before spawning fresh normal + big egg
                    self._big_egg_r[be_triggers] = -1
                    self._big_egg_c[be_triggers] = -1
                    self._big_egg_timer[be_triggers] = 0

                self._spawn_food_for_envs(need_food)

                if be_triggers.size > 0:
                    self._spawn_big_egg_for_envs(be_triggers)

        if use_shaping:
            shaped_mask = alive & (~ate_f_alive) & (~ate_be_alive) & (self._food >= 0)
            if shaped_mask.any():
                new_dist = np.abs(nr[shaped_mask] - fr_pre[shaped_mask]) + np.abs(
                    nc[shaped_mask] - fc_pre[shaped_mask]
                )
                rewards[shaped_mask] += (
                    rcfg.distance_shaping_scale
                    * (prev_dist[shaped_mask] - rcfg.shaping_gamma * new_dist)
                    / float(w + h)
                )

        # 6. Termination and truncation
        terminated = died | won
        starved = np.zeros(self.num_envs, dtype=np.bool_)
        if self._max_no_food is not None:
            starved = (~terminated) & (self._steps_since_food >= self._max_no_food)

        maxed = np.zeros(self.num_envs, dtype=np.bool_)
        if self.config.max_episode_steps is not None:
            maxed = (~terminated) & (~starved) & (self._steps >= self.config.max_episode_steps)

        truncated = starved | maxed
        if truncated.any():
            rewards[truncated] += rcfg.truncation_reward

        death_reason = np.zeros(self.num_envs, dtype=np.int8)
        death_reason[hit_wall] = int(DeathReason.WALL)
        death_reason[hit_self] = int(DeathReason.SELF)
        death_reason[starved] = int(DeathReason.STARVATION)
        death_reason[maxed] = int(DeathReason.MAX_STEPS)

        # 7. Capture terminal info/observations BEFORE same-step auto-reset
        done = terminated | truncated
        infos: dict[str, Any] = {
            "score": self._score.copy(),
            "length": self._lengths.copy(),
            "steps": self._steps.copy(),
            "steps_since_food": self._steps_since_food.copy(),
            "normal_eggs_eaten": self._normal_eggs_eaten.copy(),
            "ate_food": ate_f_alive,
            "ate_big_egg": ate_be_alive,
            "big_egg_timer": self._big_egg_timer.copy(),
            "won": won,
            "death_reason": death_reason,
            "final_mask": done,
        }

        done_idx = np.flatnonzero(done)
        if done_idx.size > 0:
            if self.return_final_obs:
                infos["final_observation_indices"] = done_idx
                infos["final_observation"] = self._encode_obs_subset(done_idx)
            self._reset_indices(done_idx)

        obs = self._encode_obs()
        infos["action_mask"] = self.action_masks()
        return obs, rewards, terminated, truncated, infos

    # ------------------------------------------------------------------
    # State Loading & Seeded Branching across N Parallel Envs
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Release any resources (no-op for headless NumPy vector env)."""
        return None

    def load_state_to_all(
        self,
        state: GameState,
        *,
        seed: int | Sequence[int] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        """Load a single ``GameState`` checkpoint into ALL ``num_envs`` parallel envs.

        Passing a single ``seed: int`` gives every env the **exact same** deterministic
        seed from this checkpoint so you can simulate ``N`` counterfactual rollouts
        using identical common random numbers. Passing a sequence of ``N`` seeds assigns
        one seed per env; passing ``None`` preserves ``state.rng_state`` in all envs.
        """
        if state.config.width != self._w or state.config.height != self._h:
            raise ValueError("GameState board dimensions do not match VectorSnakeEnv.")
        if len(state.snake) + len(state.empty_cells) != self._area:
            raise ValueError("Corrupted GameState: snake and empty_cells do not partition board.")

        n, a = self.num_envs, self._area
        length = len(state.snake)
        ec = len(state.empty_cells)

        empty_arr = np.array(list(state.empty_cells) + list(state.snake), dtype=np.int32)
        c2e_arr = np.full(a, -1, dtype=np.int32)
        if ec > 0:
            c2e_arr[np.array(state.empty_cells, dtype=np.int32)] = np.arange(ec, dtype=np.int32)

        ring_row = np.zeros(a, dtype=np.int32)
        tick_row = np.full(a, -1, dtype=np.int32)
        for pos, cell in enumerate(reversed(state.snake)):
            ring_row[pos] = cell
            tick_row[cell] = pos

        self._empty_cells[:] = empty_arr
        self._cell_to_empty[:] = c2e_arr
        self._empty_count[:] = ec
        self._body_ring[:] = ring_row
        self._cell_tick[:] = tick_row
        self._tail_ptr[:] = 0
        self._head_ptr[:] = length - 1
        self._lengths[:] = length
        self._head_tick[:] = length - 1
        self._direction[:] = int(state.direction)
        self._food[:] = -1 if state.food is None else int(state.food)
        if state.big_egg is not None and state.big_egg_timer > 0:
            self._big_egg_r[:] = state.big_egg[0]
            self._big_egg_c[:] = state.big_egg[1]
            self._big_egg_timer[:] = state.big_egg_timer
        else:
            self._big_egg_r[:] = -1
            self._big_egg_c[:] = -1
            self._big_egg_timer[:] = 0
        self._normal_eggs_eaten[:] = state.normal_eggs_eaten
        self._symmetry[:] = state.symmetry
        self._score[:] = state.score
        self._steps[:] = state.steps
        self._steps_since_food[:] = state.steps_since_food
        self._pending_growth[:] = state.pending_growth

        if seed is None:
            self._rng_state[:] = np.uint64(state.rng_state)
        else:
            self._rng_state = vec_init_seeds(
                int(seed) if isinstance(seed, (int, np.integer)) else list(seed), n
            )

        return self._encode_obs(), {
            "score": self._score.copy(),
            "length": self._lengths.copy(),
            "steps": self._steps.copy(),
            "normal_eggs_eaten": self._normal_eggs_eaten.copy(),
            "big_egg_timer": self._big_egg_timer.copy(),
            "action_mask": self.action_masks(),
        }

    def set_env_state(
        self,
        env_i: int,
        snake: list[tuple[int, int]] | tuple[tuple[int, int], ...],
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
        """Load a validated custom state into sub-environment ``env_i``."""
        if not (0 <= env_i < self.num_envs):
            raise IndexError(f"env_i {env_i} out of bounds for num_envs={self.num_envs}.")
        if not snake:
            raise ValueError("Snake must contain at least one segment.")
        if pending_growth < 0:
            raise ValueError(f"pending_growth must be >= 0, got {pending_growth}.")
        if score < 0 or steps < 0 or steps_since_food < 0 or normal_eggs_eaten < 0:
            raise ValueError("score, steps, steps_since_food, and normal_eggs_eaten must be >= 0.")
        if big_egg_timer < 0:
            raise ValueError(f"big_egg_timer must be >= 0, got {big_egg_timer}.")

        w, h, a = self._w, self._h, self._area
        seen: set[int] = set()
        cells_head_to_tail: list[int] = []
        for r, c in snake:
            if not (0 <= r < h and 0 <= c < w):
                raise ValueError(f"Snake segment {(r, c)} out of bounds for {h}x{w}.")
            cell = r * w + c
            if cell in seen:
                raise ValueError(f"Duplicate snake segment at {(r, c)}.")
            seen.add(cell)
            cells_head_to_tail.append(cell)

        food_cell = -1
        if food is not None:
            fr, fc = food
            if not (0 <= fr < h and 0 <= fc < w):
                raise ValueError(f"Food {(fr, fc)} out of bounds for {h}x{w}.")
            food_cell = fr * w + fc
            if food_cell in seen:
                raise ValueError(f"Food {(fr, fc)} overlaps the snake.")
        elif len(cells_head_to_tail) < a:
            raise ValueError("food can only be None when the snake fills the entire board.")

        if big_egg is not None:
            br, bc = big_egg
            if not (0 <= br < h - 1 and 0 <= bc < w - 1):
                raise ValueError(f"2x2 big_egg {(br, bc)} out of bounds for {h}x{w}.")
            for c_be in (
                br * w + bc,
                br * w + bc + 1,
                (br + 1) * w + bc,
                (br + 1) * w + bc + 1,
            ):
                if c_be in seen:
                    raise ValueError(f"big_egg {(br, bc)} overlaps the snake.")
                if c_be == food_cell:
                    raise ValueError(f"big_egg {(br, bc)} overlaps normal food.")
            if big_egg_timer <= 0:
                big_egg_timer = self.config.big_egg_duration_steps

        if symmetry is not None:
            sym = Symmetry(int(symmetry))
            validate_symmetry_for_shape(sym, h, w)
            self._symmetry[env_i] = int(sym)

        s = int(self._symmetry[env_i])
        self._empty_cells[env_i] = self._sym_empty_init[s]
        self._cell_to_empty[env_i] = self._sym_c2e_init[s]
        self._empty_count[env_i] = a
        self._cell_tick[env_i] = -1

        # Remove snake cells in head->tail order to match SnakeGame.set_custom_state()
        for cell in cells_head_to_tail:
            e_pos = int(self._cell_to_empty[env_i, cell])
            last_idx = int(self._empty_count[env_i]) - 1
            last_cell = int(self._empty_cells[env_i, last_idx])
            self._empty_cells[env_i, e_pos] = last_cell
            self._cell_to_empty[env_i, last_cell] = e_pos
            self._cell_to_empty[env_i, cell] = -1
            self._empty_count[env_i] = last_idx

        length = len(cells_head_to_tail)
        for pos, cell in enumerate(reversed(cells_head_to_tail)):
            self._body_ring[env_i, pos] = cell
            self._cell_tick[env_i, cell] = pos

        self._tail_ptr[env_i] = 0
        self._head_ptr[env_i] = length - 1
        self._lengths[env_i] = length
        self._head_tick[env_i] = length - 1
        self._direction[env_i] = int(direction)
        self._food[env_i] = food_cell
        if big_egg is not None:
            self._big_egg_r[env_i] = big_egg[0]
            self._big_egg_c[env_i] = big_egg[1]
            self._big_egg_timer[env_i] = big_egg_timer
        else:
            self._big_egg_r[env_i] = -1
            self._big_egg_c[env_i] = -1
            self._big_egg_timer[env_i] = 0
        self._normal_eggs_eaten[env_i] = normal_eggs_eaten
        self._score[env_i] = score
        self._steps[env_i] = steps
        self._steps_since_food[env_i] = steps_since_food
        self._pending_growth[env_i] = pending_growth
        if seed is not None:
            self._rng_state[env_i] = np.uint64(init_seed(seed))
