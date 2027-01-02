"""Unit tests for Sapera v6 (balanced curriculum config, safety guard, syntax & notebook)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from colab.v6.config import V6TrainConfig, get_v6_preset_config

REPO_ROOT = Path(__file__).resolve().parents[1]
V6_DIR = REPO_ROOT / "colab" / "v6"


def test_v6_balanced_ratios_and_safety_guard() -> None:
    cfg = get_v6_preset_config("train")
    cfg.validate_prior_versions_untouched()

    assert cfg.midgame_ratio == pytest.approx(0.40)
    assert cfg.endgame_ratio == pytest.approx(0.25)
    assert (1.0 - cfg.midgame_ratio - cfg.endgame_ratio) == pytest.approx(0.35)
    assert cfg.endgame_min_len == 54
    assert cfg.endgame_max_len == 62
    assert cfg.lr == pytest.approx(6e-5)
    assert cfg.trap_is_terminal is True

    for bad_dir in (
        "checkpoints/v1_train",
        "checkpoints/v2_train",
        "checkpoints/v3_train",
        "checkpoints/v4_train",
        "checkpoints/v5_train",
        "checkpoints/v5_init",
    ):
        with pytest.raises(ValueError, match="Safety guard"):
            V6TrainConfig(checkpoint_dir=bad_dir).validate_prior_versions_untouched()


def test_v6_syntax_and_notebook_valid() -> None:
    for py_file in sorted(V6_DIR.glob("*.py")):
        ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))

    nb_path = V6_DIR / "Sapera_v6_Colab.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    for idx, cell in enumerate(c for c in nb["cells"] if c["cell_type"] == "code"):
        src_lines = [line for line in cell["source"] if not line.lstrip().startswith("!")]
        ast.parse("".join(src_lines), filename=f"Sapera_v6_Colab.ipynb#cell_{idx}")
