"""Sapera AlphaZero v2 — Midgame Curriculum + Sealed-Pocket Trap Penalty Fine-Tuning."""

from colab.v2.config import V2TrainConfig, get_v2_preset_config
from colab.v2.trap import PocketAnalysis, analyze_pocket, is_trapped_no_escape

__all__ = [
    "PocketAnalysis",
    "V2TrainConfig",
    "analyze_pocket",
    "get_v2_preset_config",
    "is_trapped_no_escape",
]
