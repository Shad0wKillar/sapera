"""Configuration and presets for Sapera AlphaZero v4.

Keeps the exact same 3-channel (3, 8, 8) input and SaperaNet architecture so we
cleanly isolate and fix the three data/training bugs discovered in v3:
  1. Live ``RollingMidgamePool`` refreshed EVERY iteration strictly from games that
     finished with ``won == True`` (64/64) — 100% provably solvable, never frozen!
  2. Balanced 50/50 split (50% fresh length-3 games + 50% rolling midgame games) +
     smaller rolling ``TrapValueBuffer`` (15k capacity, ``trap_batch_size=32``,
     ``trap_value_loss_weight=0.5``) + live held-out ``val_tv_pred`` monitoring to
     prevent flashcard memorization AND heal early-game Pure NN play.
  3. 32-game PureEval every 3 iterations (2x lower eval variance for picking best.pt).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

from colab.v3.config import V3TrainConfig

V4PresetName = Literal["smoke", "train"]


@dataclass
class V4TrainConfig(V3TrainConfig):
    """Hyperparameters for Sapera v4 fine-tuning from an untouched copy of v3/best.pt."""

    # --- v4 Warm-Start (never modifies v1, v2, or v3 originals) ---
    init_weights_copy: str = "checkpoints/v4_init/v3_best_copy.pt"

    # --- v4 Live Rolling Provably-Solvable Midgame Pool ---
    midgame_ratio: float = 0.50
    midgame_min_len: int = 25
    midgame_max_len: int = 55
    rolling_pool_capacity: int = 2_000
    rolling_sample_stride: int = 4

    # --- v4 Terminal Trap + Fresh Anti-Memorization Trap Buffer ---
    trap_is_terminal: bool = True
    trap_penalty: float = -10.0
    trap_buffer_capacity: int = 15_000
    min_trap_buffer_size: int = 256
    trap_batch_size: int = 32
    trap_value_target: float = -10.0
    trap_value_loss_weight: float = 0.5
    trap_harvest_prob: float = 0.20
    heldout_trap_frac: float = 0.05
    heldout_trap_capacity: int = 2_000

    # --- v4 Fine-Tuning Defaults ---
    num_sims: int = 100
    eval_sims: int = 100
    num_iterations: int = 30
    games_per_iteration: int = 64
    parallel_games: int = 64
    replay_capacity: int = 200_000
    min_replay_size: int = 1024
    batch_size: int = 256
    train_steps_per_iter: int = 100
    lr: float = 2e-4
    min_lr: float = 2e-5
    value_loss_weight: float = 0.02
    temp_threshold_steps: int = 12
    eval_every: int = 3
    eval_games: int = 32
    checkpoint_every: int = 2
    checkpoint_dir: str = "checkpoints/v4_train"
    drive_folder: str = "Sapera/checkpoints/v4_train"

    def validate_prior_versions_untouched(self) -> None:
        """Refuse to write into any v1, v2, or v3 checkpoint directory."""
        super().validate_prior_versions_untouched()
        for target in (self.checkpoint_dir, self.drive_folder):
            norm = target.replace("\\", "/").lower()
            if "v3_train" in norm or "v3_smoke" in norm or "v3_init" in norm:
                raise ValueError(
                    f"Safety guard: v4 must never write to a v3 folder ({target!r})."
                )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> V4TrainConfig:
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


def get_v4_preset_config(preset: V4PresetName = "train") -> V4TrainConfig:
    """Return a ready-to-run Sapera v4 configuration preset."""
    if preset == "smoke":
        return V4TrainConfig(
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
            checkpoint_dir="checkpoints/v4_smoke",
            drive_folder="Sapera/checkpoints/v4_smoke",
        )
    if preset == "train":
        return V4TrainConfig(
            midgame_ratio=0.50,
            rolling_pool_capacity=2_000,
            trap_is_terminal=True,
            trap_penalty=-10.0,
            trap_buffer_capacity=15_000,
            min_trap_buffer_size=256,
            trap_batch_size=32,
            trap_value_target=-10.0,
            trap_value_loss_weight=0.5,
            trap_harvest_prob=0.20,
            heldout_trap_frac=0.05,
            num_sims=100,
            eval_sims=100,
            num_iterations=30,
            games_per_iteration=64,
            parallel_games=64,
            replay_capacity=200_000,
            min_replay_size=1024,
            batch_size=256,
            train_steps_per_iter=100,
            lr=2e-4,
            min_lr=2e-5,
            eval_every=3,
            eval_games=32,
            checkpoint_every=2,
            checkpoint_dir="checkpoints/v4_train",
            drive_folder="Sapera/checkpoints/v4_train",
        )
    raise ValueError(f"Unknown v4 preset {preset!r}; expected 'smoke' or 'train'.")
