"""Configuration and presets for Sapera AlphaZero v2 (midgame curriculum + trap penalty)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

from colab.v1.config import TrainConfig
from sapera.types import GameConfig, RewardConfig

V2PresetName = Literal["smoke", "train"]


@dataclass
class V2TrainConfig(TrainConfig):
    """Hyperparameters for Sapera v2 fine-tuning from a copy of v1's best weights."""

    # --- v2 Warm-Start (always reads from an isolated copy, never edits v1) ---
    init_weights_copy: str = "checkpoints/v2_init/v1_best_copy.pt"

    # --- v2 Midgame Curriculum ---
    midgame_ratio: float = 0.75
    midgame_min_len: int = 25
    midgame_max_len: int = 55
    harvest_games: int = 64
    harvest_sims: int = 32
    harvest_min_states: int = 800
    harvest_max_states: int = 3000

    # --- v2 Option A Sealed-Pocket Trap Penalty (training ONLY; OFF in eval) ---
    trap_penalty: float = -10.0
    train_death_reward: float = -5.0

    # --- v2 Fine-Tuning Defaults ---
    num_sims: int = 100
    eval_sims: int = 100
    num_iterations: int = 30
    games_per_iteration: int = 64
    parallel_games: int = 64
    replay_capacity: int = 200_000
    min_replay_size: int = 1024
    batch_size: int = 256
    train_steps_per_iter: int = 100
    lr: float = 3e-4
    min_lr: float = 3e-5
    value_loss_weight: float = 0.02
    temp_threshold_steps: int = 10
    eval_every: int = 3
    eval_games: int = 16
    checkpoint_every: int = 2
    checkpoint_dir: str = "checkpoints/v2_train"
    drive_folder: str = "Sapera/checkpoints/v2_train"

    def build_train_game_config(self) -> GameConfig:
        """Training GameConfig (uses stronger ``train_death_reward`` so trapped states have negative z)."""
        return GameConfig(
            width=self.board_size,
            height=self.board_size,
            initial_length=self.initial_length,
            growth_per_food=1,
            enable_big_egg=self.enable_big_egg,
            big_egg_every=self.big_egg_every,
            big_egg_duration_steps=self.big_egg_duration_steps,
            big_egg_points=self.big_egg_points,
            big_egg_growth=self.big_egg_growth,
            action_mode="relative",
            randomize_start=self.randomize_start,
            reward=RewardConfig(
                food_reward=self.food_reward,
                big_egg_reward=self.big_egg_reward,
                death_reward=self.train_death_reward,
                win_reward=self.win_reward,
                step_penalty=self.step_penalty,
            ),
        )

    def build_eval_game_config(self) -> GameConfig:
        """Unmodified Sapera GameConfig matching v1 evaluation rules 100%."""
        return self.build_game_config()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> V2TrainConfig:
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)

    def validate_v1_untouched(self) -> None:
        """Refuse to write into any v1 checkpoint directory."""
        for target in (self.checkpoint_dir, self.drive_folder):
            norm = target.replace("\\", "/").lower()
            if "v1_train" in norm or "v1_test" in norm or "v1_smoke" in norm:
                raise ValueError(
                    f"Safety guard: v2 must never write to a v1 folder ({target!r})."
                )


def get_v2_preset_config(preset: V2PresetName = "train") -> V2TrainConfig:
    """Return a ready-to-run Sapera v2 configuration preset.

    Presets:
      - ``"smoke"``: Fast 10-15 min end-to-end verification (K=24, 3 iters, 16 games/iter).
      - ``"train"``: Full v2 fine-tuning run (K=100, 30 iters, 64 games/iter, ~3-4h on T4).
    """
    if preset == "smoke":
        return V2TrainConfig(
            harvest_games=16,
            harvest_sims=16,
            harvest_min_states=100,
            harvest_max_states=600,
            num_sims=24,
            eval_sims=32,
            num_iterations=3,
            games_per_iteration=16,
            parallel_games=16,
            replay_capacity=30_000,
            min_replay_size=128,
            batch_size=64,
            train_steps_per_iter=20,
            eval_every=1,
            eval_games=8,
            checkpoint_every=1,
            checkpoint_dir="checkpoints/v2_smoke",
            drive_folder="Sapera/checkpoints/v2_smoke",
        )
    if preset == "train":
        return V2TrainConfig(
            harvest_games=64,
            harvest_sims=32,
            harvest_min_states=1000,
            harvest_max_states=3000,
            num_sims=100,
            eval_sims=100,
            num_iterations=30,
            games_per_iteration=64,
            parallel_games=64,
            replay_capacity=200_000,
            min_replay_size=1024,
            batch_size=256,
            train_steps_per_iter=100,
            lr=3e-4,
            min_lr=3e-5,
            eval_every=3,
            eval_games=16,
            checkpoint_every=2,
            checkpoint_dir="checkpoints/v2_train",
            drive_folder="Sapera/checkpoints/v2_train",
        )
    raise ValueError(f"Unknown v2 preset {preset!r}; expected 'smoke' or 'train'.")
