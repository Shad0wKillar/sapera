"""SaperaNet — Dual-headed ResNet for 8x8 3-channel Sapera AlphaZero v1.

Architecture (~450,570 parameters at default board_size=8, channels=64, blocks=6):
  - Block 1   (Stem):        Conv2d(3 -> 64, 3x3, p=1) + BN + ReLU          -> (B, 64, 8, 8)
  - Blocks 2-7 (6 ResBlocks): 2x [Conv2d(64 -> 64, 3x3, p=1) + BN] + skip   -> (B, 64, 8, 8)
  - Block 8   (Policy Head): Conv2d(64 -> 2, 1x1) + BN + ReLU + Linear(128->3) -> (B, 3)
  - Block 9   (Value Head):  Conv2d(64 -> 1, 1x1) + BN + ReLU + MLP(64->64->1) -> (B,)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from colab.v1.config import TrainConfig


class ResBlock(nn.Module):
    """Standard AlphaGo Zero residual block preserving (B, C, H, W)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(out + x, inplace=True)


class SaperaNet(nn.Module):
    """Dual-headed ResNet outputting relative 3-action logits and unbounded scalar value."""

    def __init__(
        self,
        in_channels: int = 3,
        board_size: int = 8,
        channels: int = 64,
        num_res_blocks: int = 6,
        num_actions: int = 3,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.board_size = board_size
        self.channels = channels
        self.num_res_blocks = num_res_blocks
        self.num_actions = num_actions
        area = board_size * board_size

        # Block 1: Stem
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

        # Blocks 2..7: Residual backbone
        self.res_blocks = nn.ModuleList([ResBlock(channels) for _ in range(num_res_blocks)])

        # Block 8: Policy Head -> [Straight, Right, Left] logits
        self.policy_conv = nn.Sequential(
            nn.Conv2d(channels, 2, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(2),
            nn.ReLU(inplace=True),
        )
        self.policy_fc = nn.Linear(2 * area, num_actions)

        # Block 9: Value Head -> unbounded expected discounted future return v(s)
        self.value_conv = nn.Sequential(
            nn.Conv2d(channels, 1, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(1),
            nn.ReLU(inplace=True),
        )
        self.value_fc1 = nn.Linear(area, 64)
        self.value_fc2 = nn.Linear(64, 1)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)
        # Small final-layer init so initial policy is near-uniform and value starts near 0
        nn.init.uniform_(self.policy_fc.weight, -0.01, 0.01)
        nn.init.zeros_(self.policy_fc.bias)
        nn.init.uniform_(self.value_fc2.weight, -0.01, 0.01)
        nn.init.zeros_(self.value_fc2.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning ``(policy_logits (B, 3), value (B,))``."""
        h = self.stem(x)
        for block in self.res_blocks:
            h = block(h)

        p = self.policy_conv(h).flatten(1)
        policy_logits = self.policy_fc(p)

        v = self.value_conv(h).flatten(1)
        v = F.relu(self.value_fc1(v), inplace=True)
        value = self.value_fc2(v).squeeze(-1)
        return policy_logits, value

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def predict_np(
        self,
        obs_batch: np.ndarray,
        device: torch.device | str,
        *,
        use_amp: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Batched inference for MCTS: takes ``(B, 3, H, W)`` -> ``(probs (B, 3), values (B,))``."""
        was_training = self.training
        self.eval()
        dev = torch.device(device)
        x = torch.from_numpy(np.ascontiguousarray(obs_batch)).to(dev, non_blocking=True)
        amp_enabled = use_amp and dev.type == "cuda"
        with torch.amp.autocast(device_type=dev.type, enabled=amp_enabled):
            logits, values = self(x)
            probs = F.softmax(logits.float(), dim=-1)
        probs_np = probs.cpu().numpy()
        values_np = values.float().cpu().numpy()
        if was_training:
            self.train()
        return probs_np, values_np


def build_model(cfg: TrainConfig) -> SaperaNet:
    """Instantiate ``SaperaNet`` from a ``TrainConfig``."""
    return SaperaNet(
        in_channels=cfg.in_channels,
        board_size=cfg.board_size,
        channels=cfg.channels,
        num_res_blocks=cfg.num_res_blocks,
        num_actions=cfg.num_actions,
    )


def save_checkpoint(
    path: str | Path,
    model: SaperaNet,
    optimizer: torch.optim.Optimizer,
    *,
    iteration: int,
    cfg: TrainConfig,
    metrics: list[dict[str, Any]] | None = None,
) -> Path:
    """Atomically save model, optimizer, iteration, config, and metrics to ``path``."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    payload = {
        "iteration": int(iteration),
        "config": cfg.to_dict(),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics": metrics or [],
    }
    torch.save(payload, tmp)
    tmp.replace(out)
    return out


def load_checkpoint(
    path: str | Path,
    device: torch.device | str = "cpu",
) -> tuple[SaperaNet, TrainConfig, int, list[dict[str, Any]], dict[str, Any] | None]:
    """Load a saved Sapera v1 checkpoint, returning ``(model, cfg, iter, metrics, opt_state)``."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = TrainConfig.from_dict(ckpt["config"])
    model = build_model(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    return (
        model,
        cfg,
        int(ckpt.get("iteration", 0)),
        list(ckpt.get("metrics", [])),
        ckpt.get("optimizer_state_dict"),
    )
