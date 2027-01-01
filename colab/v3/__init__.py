"""Sapera AlphaZero v3 — Breaking the Avoidance Paradox via MCTS Rejected-Trap Value Buffer."""

from colab.v3.config import V3TrainConfig, get_v3_preset_config
from colab.v3.trap_buffer import TrapValueBuffer

__all__ = ["TrapValueBuffer", "V3TrainConfig", "get_v3_preset_config"]
