"""CLI entrypoint for Sapera AlphaZero v6 (reuses v5's verified three-stage trainer with v6 balanced config)."""

from __future__ import annotations

import argparse

from colab.v5.train import run_v5_training
from colab.v6.config import V6PresetName, V6TrainConfig, get_v6_preset_config


def run_v6_training(
    cfg: V6TrainConfig,
    *,
    resume_path: str | None = None,
    resume_from_drive: bool = False,
    init_weights_path: str | None = None,
    sync_drive: bool = False,
    drive_secret_name: str = "SAPERA_GDRIVE_JSON",
):
    """Run Sapera v6 balanced fine-tuning from an untouched copy of v4's best weights."""
    cfg.validate_prior_versions_untouched()
    return run_v5_training(
        cfg,
        resume_path=resume_path,
        resume_from_drive=resume_from_drive,
        init_weights_path=init_weights_path,
        sync_drive=sync_drive,
        drive_secret_name=drive_secret_name,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fine-tune Sapera AlphaZero v6 (balanced 40% mid / 25% end / 35% fresh)")
    p.add_argument("--preset", choices=["smoke", "train"], default="train")
    p.add_argument("--init-weights", type=str, default=None)
    p.add_argument("--num-sims", type=int, default=None)
    p.add_argument("--iterations", type=int, default=None)
    p.add_argument("--checkpoint-dir", type=str, default=None)
    p.add_argument("--drive-folder", type=str, default=None)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--resume-from-drive", action="store_true")
    p.add_argument("--sync-drive", action="store_true")
    p.add_argument("--drive-secret-name", type=str, default="SAPERA_GDRIVE_JSON")
    p.add_argument("--seed", type=int, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    preset: V6PresetName = args.preset
    cfg = get_v6_preset_config(preset)
    if args.num_sims is not None:
        cfg.num_sims = args.num_sims
    if args.iterations is not None:
        cfg.num_iterations = args.iterations
    if args.checkpoint_dir is not None:
        cfg.checkpoint_dir = args.checkpoint_dir
    if args.drive_folder is not None:
        cfg.drive_folder = args.drive_folder
    if args.seed is not None:
        cfg.seed = args.seed

    run_v6_training(
        cfg,
        resume_path=args.resume,
        resume_from_drive=args.resume_from_drive,
        init_weights_path=args.init_weights,
        sync_drive=args.sync_drive,
        drive_secret_name=args.drive_secret_name,
    )


if __name__ == "__main__":
    main()
