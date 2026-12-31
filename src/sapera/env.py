"""Gymnasium-compliant Snake environment for single-agent RL training and evaluation."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from sapera.core import SnakeGame
from sapera.observations import build_observation_space, encode_observation
from sapera.render import PygameRenderer, render_rgb_array
from sapera.types import GameConfig, ObsMode


class SnakeEnv(gym.Env[Any, int]):
    """Gymnasium ``Env`` wrapping :class:`~sapera.core.SnakeGame`.

    Fully compliant with Gymnasium v1.x (passes ``gymnasium.utils.env_checker.check_env``),
    with clean ``terminated`` vs ``truncated`` separation, per-step ``action_mask``
    in ``info``, 2x2 timed Big Egg support, D4 symmetry reset option, and headless RGB rendering.
    """

    metadata = {
        "render_modes": ["human", "rgb_array", "ansi"],
        "render_fps": 10,
    }

    def __init__(
        self,
        config: GameConfig | None = None,
        *,
        obs_mode: ObsMode = "grid",
        render_mode: str | None = None,
        rgb_cell_size: int = 16,
        render_cell_size: int = 36,
    ) -> None:
        super().__init__()
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(
                f"Invalid render_mode {render_mode!r}; "
                f"expected one of {self.metadata['render_modes']} or None."
            )
        if rgb_cell_size < 4:
            raise ValueError(f"rgb_cell_size must be >= 4, got {rgb_cell_size}.")
        min_render_cs = 8 if render_mode == "human" else 4
        if render_cell_size < min_render_cs:
            raise ValueError(
                f"render_cell_size must be >= {min_render_cs}, got {render_cell_size}."
            )

        self.config: GameConfig = config if config is not None else GameConfig()
        self.obs_mode: ObsMode = obs_mode
        self.render_mode: str | None = render_mode
        self.rgb_cell_size: int = rgb_cell_size
        self.render_cell_size: int = render_cell_size

        self.game: SnakeGame = SnakeGame(self.config)
        self.action_space: spaces.Discrete = spaces.Discrete(self.config.num_actions)
        self.observation_space: spaces.Space[Any] = build_observation_space(
            self.config,
            self.obs_mode,
            rgb_cell_size=self.rgb_cell_size,
        )

        self._renderer: PygameRenderer | None = None
        self._best_score: int = 0

    def action_mask(self) -> np.ndarray:
        """Return boolean mask of structurally valid actions."""
        return self.game.action_mask()

    def _get_obs(self) -> Any:
        return encode_observation(
            self.game,
            self.obs_mode,
            rgb_cell_size=self.rgb_cell_size,
        )

    def _get_info(self, *, ate_food: bool = False, ate_big_egg: bool = False) -> dict[str, Any]:
        return {
            "score": self.game.score,
            "length": self.game.length,
            "steps": self.game.steps,
            "steps_since_food": self.game.steps_since_food,
            "normal_eggs_eaten": self.game.normal_eggs_eaten,
            "ate_food": ate_food,
            "ate_big_egg": ate_big_egg,
            "big_egg_timer": self.game.big_egg_timer,
            "won": self.game.won,
            "death_reason": self.game.death_reason.name.lower(),
            "action_mask": self.game.action_mask(),
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        super().reset(seed=seed)
        sym = options.get("symmetry") if options else None
        if seed is not None:
            self.game.reset(seed=seed, symmetry=sym)
        else:
            ep_seed = int(self.np_random.integers(0, 2**63 - 1))
            self.game.reset(seed=ep_seed, symmetry=sym)

        if options and "custom_state" in options:
            cs = options["custom_state"]
            self.game.set_custom_state(**cs)
        elif options and "game_state" in options:
            self.game.set_state(options["game_state"], seed=options.get("state_seed"))

        if self.render_mode == "human":
            self.render()

        return self._get_obs(), self._get_info()

    def step(self, action: int) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        act = int(action)
        result = self.game.step(act)
        if result.score > self._best_score:
            self._best_score = result.score

        obs = self._get_obs()
        info = result.to_info()
        info["action_mask"] = self.game.action_mask()

        if self.render_mode == "human":
            self.render()

        return obs, float(result.reward), result.terminated, result.truncated, info

    def render(self) -> np.ndarray | str | None:
        if self.render_mode is None:
            return None
        if self.render_mode == "ansi":
            return self.game.render_ascii()
        if self.render_mode == "rgb_array":
            return render_rgb_array(self.game, cell_size=self.render_cell_size)
        if self.render_mode == "human":
            if self._renderer is None:
                self._renderer = PygameRenderer(
                    self.config.width,
                    self.config.height,
                    cell_size=self.render_cell_size,
                )
            self._renderer.draw(
                self.game,
                best_score=self._best_score,
                fps=float(self.metadata["render_fps"]),
            )
            self._renderer.tick(float(self.metadata["render_fps"]))
            return None
        return None

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
