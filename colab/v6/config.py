"""Configuration and presets for Sapera AlphaZero v6 (balanced curriculum from v4 champion).

Fine-tunes an untouched copy of our reigning champion ``v4/best.pt`` (61/64 = 95.3%
pure K=100, avg score 120.78, avg len 63.47/64) while fixing v5's midgame forgetting:
  - 40% Provably-solvable Midgame starts (len 25..53) — preserves v4's pocket mastery
  - 25% Provably-solvable Endgame starts (len 54..62, 2-10 empty squares) — solves
        the final 2-10 square puzzles cleanly without crowding out midgame
  - 35% Fresh full length-3 games — keeps Pure NN (K=0) healthy & feeds both pools
  - Gentle surgical polish LR (6e-5 -> 1e-5) + softer trap_value_loss_weight (0.35)
    with immediate terminal traps (-10.0) in training (OFF in pure evaluation).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

from colab.v5.config import V5TrainConfig

V6PresetName = Literal["smoke", "train"]


@dataclass
class V6TrainConfig(V5TrainConfig):
    """Hyperparameters for Sapera v6 balanced fine-tuning from an untouched copy of v4/best.pt."""

    # --- v6 Warm-Start (never modifies v1..v5 originals) ---
    init_weights_copy: str = "checkpoints/v6_init/v4_best_copy.pt"

    # --- v6 Balanced Three-Stage Provably-Solvable Curriculum (40% Mid / 25% End / 35% Fresh) ---
    endgame_ratio: float = 0.25
    endgame_min_len: int = 54  # 10 empty squares left on 8x8
    endgame_max_len: int = 62  #  2 empty squares left on 8x8
    endgame_pool_capacity: int = 2_000
    endgame_sample_stride: int = 2
    endgame_temp_steps: int = 2

    midgame_ratio: float = 0.40
    midgame_min_len: int = 25
    midgame_max_len: int = 53
    rolling_pool_capacity: int = 2_000
    rolling_sample_stride: int = 4

    # --- v6 Terminal Trap + Softer Anti-Shock Value Regularization ---
    trap_is_terminal: bool = True
    trap_penalty: float = -10.0
    trap_buffer_capacity: int = 15_000
    min_trap_buffer_size: int = 256
    trap_batch_size: int = 32
    trap_value_target: float = -10.0
    trap_value_loss_weight: float = 0.35
    trap_harvest_prob: float = 0.20
    heldout_trap_frac: float = 0.05
    heldout_trap_capacity: int = 2_000

    # --- v6 Gentle Surgical Polish Defaults ---
    num_sims: int = 100
    eval_sims: int = 100
    num_iterations: int = 24
    games_per_iteration: int = 64
    parallel_games: int = 64
    replay_capacity: int = 200_000
    min_replay_size: int = 1024
    batch_size: int = 256
    train_steps_per_iter: int = 100
    lr: float = 6e-5
    min_lr: float = 1e-5
    value_loss_weight: float = 0.02
    temp_threshold_steps: int = 12
    eval_every: int = 2
    eval_games: int = 32
    checkpoint_every: int = 2
    checkpoint_dir: str = "checkpoints/v6_train"
    drive_folder: str = "Sapera/checkpoints/v6_train"

    def validate_prior_versions_untouched(self) -> None:
        """Refuse to write into any v1, v2, v3, v4, or v5 checkpoint directory."""
        super().validate_prior_versions_untouched()
        for target in (self.checkpoint_dir, self.drive_folder):
            norm = target.replace("\\", "/").lower()
            if "v5_train" in norm or "v5_smoke" in norm or "v5_init" in norm:
                raise ValueError(
                    f"Safety guard: v6 must never write to a v5 folder ({target!r})."
                )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> V6TrainConfig:
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


def get_v6_preset_config(preset: V6PresetName = "train") -> V6TrainConfig:
    """Return a ready-to-run Sapera v6 configuration preset."""
    if preset == "smoke":
        return V6TrainConfig(
            endgame_pool_capacity=400,
            rolling_pool_capacity=400,
            trap_buffer_capacity=4_000,
            min_trap_buffer_size=32,
            trap_batch_size=16,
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
            checkpoint_dir="checkpoints/v6_smoke",
            drive_folder="Sapera/checkpoints/v6_smoke",
        )
    if preset == "train":
        return V6TrainConfig(
            endgame_ratio=0.25,
            endgame_min_len=54,
            endgame_max_len=62,
            endgame_pool_capacity=2_000,
            endgame_sample_stride=2,
            endgame_temp_steps=2,
            midgame_ratio=0.40,
            midgame_min_len=25,
            midgame_max_len=53,
            rolling_pool_capacity=2_000,
            rolling_sample_stride=4,
            trap_is_terminal=True,
            trap_penalty=-10.0,
            trap_buffer_capacity=15_000,
            min_trap_buffer_size=256,
            trap_batch_size=32,
            trap_value_target=-10.0,
            trap_value_loss_weight=0.35,
            trap_harvest_prob=0.20,
            heldout_trap_frac=0.05,
            num_sims=100,
            eval_sims=100,
            num_iterations=24,
            games_per_iteration=64,
            parallel_games=64,
            replay_capacity=200_000,
            min_replay_size=1024,
            batch_size=256,
            train_steps_per_iter=100,
            lr=6e-5,
            min_lr=1e-5,
            eval_every=2,
            eval_games=32,
            checkpoint_every=2,
            checkpoint_dir="checkpoints/v6_train",
            drive_folder="Sapera/checkpoints/v6_train",
        )
    raise ValueError(f"Unknown v6 preset {preset!r}; expected 'smoke' or 'train'.")
