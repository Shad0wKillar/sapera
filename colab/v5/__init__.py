"""Sapera AlphaZero v5 — provably-solvable endgame (2-10 empty squares) specialization."""

from colab.v5.config import V5TrainConfig, get_v5_preset_config
from colab.v5.endgame_pool import ThreeStageCurriculumSampler

__all__ = [
    "ThreeStageCurriculumSampler",
    "V5TrainConfig",
    "get_v5_preset_config",
]
