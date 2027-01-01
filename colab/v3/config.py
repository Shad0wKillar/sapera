"""Configuration and presets for Sapera AlphaZero v3.

v3 builds directly on v2 (midgame curriculum + Option A trap penalty) and fixes
the "Avoidance Paradox" discovered in v2:
  - During v2 training, MCTS dodged traps so well (only 1.8% of games entered a
    trap) that SaperaNet's Value Head never saw enough negative trapped boards
    (staying at v(s) ≈ +17.9 on guaranteed-death pockets!).
  - v3 harvests the rejected trapped child states that MCTS ALREADY explores
    inside its search tree into a dedicated ``TrapValueBuffer`` and mixes them
    into Value Head updates every step — teaching v(s) ≈ -8.0 on sealed pockets
    so even pure eval (ZERO trap check!) spots traps at depth 1!
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

from colab.v2.config import V2TrainConfig

V3PresetName = Literal["smoke", "train"]


@dataclass
class V3TrainConfig(V2TrainConfig):
    """Hyperparameters for Sapera v3 fine-tuning from an untouched copy of v2/best.pt."""

    # --- v3 Warm-Start (never modifies v1 or v2 originals) ---
    init_weights_copy: str = "checkpoints/v3_init/v2_best_copy.pt"

    # --- v3 Rejected-Trap Value Buffer (breaks the Avoidance Paradox) ---
    trap_buffer_capacity: int = 60_000
    min_trap_buffer_size: int = 256
    trap_batch_size: int = 64
    trap_value_target: float = -8.0
    trap_value_loss_weight: float = 1.0
    trap_harvest_prob: float = 0.25

    # --- v3 Fine-Tuning Defaults ---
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
    checkpoint_dir: str = "checkpoints/v3_train"
    drive_folder: str = "Sapera/checkpoints/v3_train"

    def validate_prior_versions_untouched(self) -> None:
        """Refuse to write into any v1 or v2 checkpoint directory."""
        self.validate_v1_untouched()
        for target in (self.checkpoint_dir, self.drive_folder):
            norm = target.replace("\\", "/").lower()
            if "v2_train" in norm or "v2_smoke" in norm or "v2_init" in norm:
                raise ValueError(
                    f"Safety guard: v3 must never write to a v2 folder ({target!r})."
                )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> V3TrainConfig:
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


def get_v3_preset_config(preset: V3PresetName = "train") -> V3TrainConfig:
    """Return a ready-to-run Sapera v3 configuration preset."""
    if preset == "smoke":
        return V3TrainConfig(
            harvest_games=16,
            harvest_sims=16,
            harvest_min_states=100,
            harvest_max_states=600,
            trap_buffer_capacity=10_000,
            min_trap_buffer_size=32,
            trap_batch_size=32,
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
            checkpoint_dir="checkpoints/v3_smoke",
            drive_folder="Sapera/checkpoints/v3_smoke",
        )
    if preset == "train":
        return V3TrainConfig(
            harvest_games=64,
            harvest_sims=32,
            harvest_min_states=1000,
            harvest_max_states=3000,
            trap_buffer_capacity=60_000,
            min_trap_buffer_size=256,
            trap_batch_size=64,
            trap_value_target=-8.0,
            trap_value_loss_weight=1.0,
            trap_harvest_prob=0.25,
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
            checkpoint_dir="checkpoints/v3_train",
            drive_folder="Sapera/checkpoints/v3_train",
        )
    raise ValueError(f"Unknown v3 preset {preset!r}; expected 'smoke' or 'train'.")
