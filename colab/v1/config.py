"""Configuration and presets for Sapera AlphaZero v1 (8x8, 3-channel, 3-branch MCTS)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

from sapera.types import GameConfig, RewardConfig

PresetName = Literal["smoke", "test", "train"]


@dataclass
class TrainConfig:
    """All hyperparameters for a Sapera v1 AlphaZero run."""

    # --- Environment (8x8, relative 3-action: Straight / Right / Left) ---
    board_size: int = 8
    initial_length: int = 3
    enable_big_egg: bool = True
    big_egg_every: int = 4
    big_egg_duration_steps: int = 50
    big_egg_points: int = 5
    big_egg_growth: int = 0
    randomize_start: bool = False
    food_reward: float = 1.0
    big_egg_reward: float = 5.0
    death_reward: float = -1.0
    win_reward: float = 5.0
    step_penalty: float = 0.0

    # --- Neural Network (SaperaNet: 1 Stem + 6 ResBlocks + Policy + Value) ---
    in_channels: int = 3
    channels: int = 64
    num_res_blocks: int = 6
    num_actions: int = 3

    # --- 3-Branch PUCT MCTS ---
    num_sims: int = 50
    eval_sims: int = 100
    max_depth: int = 32
    c_puct: float = 1.5
    gamma: float = 0.99
    dirichlet_alpha: float = 0.5
    dirichlet_epsilon: float = 0.25
    temp_threshold_steps: int = 15
    use_d4_eval: bool = True

    # --- Self-play, Replay Buffer & Optimization ---
    num_iterations: int = 20
    games_per_iteration: int = 64
    parallel_games: int = 64
    replay_capacity: int = 100_000
    min_replay_size: int = 512
    batch_size: int = 256
    train_steps_per_iter: int = 60
    lr: float = 1e-3
    min_lr: float = 1e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    # Raw MSE on Snake returns (scores ~30-100) starts ~100-200x larger than 3-action
    # policy cross-entropy (~1.1). Scaling value loss by 0.02 balances both heads so
    # grad clipping does not starve the Policy Head.
    value_loss_weight: float = 0.02
    policy_loss_weight: float = 1.0
    use_amp: bool = True

    # --- Evaluation, Checkpointing & Seeding ---
    eval_every: int = 2
    eval_games: int = 16
    checkpoint_every: int = 5
    checkpoint_dir: str = "checkpoints/v1"
    drive_folder: str = "Sapera/checkpoints/v1"
    seed: int = 42

    def build_game_config(self) -> GameConfig:
        """Create the matching Sapera ``GameConfig``."""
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
                death_reward=self.death_reward,
                win_reward=self.win_reward,
                step_penalty=self.step_penalty,
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrainConfig:
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


def get_preset_config(preset: PresetName = "test") -> TrainConfig:
    """Return a ready-to-run configuration preset.

    Presets:
      - ``"smoke"``: Tiny fast sanity check (K=16 sims, 3 iters, 16 games/iter).
      - ``"test"``:  First Colab test run (K=50 sims, 20 iters, 64 games/iter).
      - ``"train"``: Full Colab training run (K=100 sims, 150 iters, 128 games/iter).
    """
    if preset == "smoke":
        return TrainConfig(
            num_sims=16,
            eval_sims=16,
            num_iterations=3,
            games_per_iteration=16,
            parallel_games=8,
            replay_capacity=20_000,
            min_replay_size=128,
            batch_size=64,
            train_steps_per_iter=15,
            eval_every=1,
            eval_games=8,
            checkpoint_every=1,
            checkpoint_dir="checkpoints/v1_smoke",
            drive_folder="Sapera/checkpoints/v1_smoke",
        )
    if preset == "test":
        return TrainConfig(
            num_sims=50,
            eval_sims=100,
            num_iterations=20,
            games_per_iteration=64,
            parallel_games=64,
            replay_capacity=100_000,
            min_replay_size=512,
            batch_size=256,
            train_steps_per_iter=60,
            eval_every=2,
            eval_games=16,
            checkpoint_every=5,
            checkpoint_dir="checkpoints/v1_test",
            drive_folder="Sapera/checkpoints/v1_test",
        )
    if preset == "train":
        return TrainConfig(
            num_sims=100,
            eval_sims=150,
            num_iterations=150,
            games_per_iteration=128,
            parallel_games=64,
            replay_capacity=300_000,
            min_replay_size=1024,
            batch_size=256,
            train_steps_per_iter=150,
            eval_every=5,
            eval_games=32,
            checkpoint_every=5,
            checkpoint_dir="checkpoints/v1_train",
            drive_folder="Sapera/checkpoints/v1_train",
        )
    raise ValueError(f"Unknown preset {preset!r}; expected 'smoke', 'test', or 'train'.")
