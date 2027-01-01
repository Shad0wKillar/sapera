"""Main AlphaZero self-play, training, and evaluation loop for Sapera v1.

Usage (from repo root):
  python -m colab.v1.train --preset test                 # K=50 sims, 20 iters (first test)
  python -m colab.v1.train --preset train                # K=100 sims, 150 iters (full run)
  python -m colab.v1.train --preset test --sync-drive    # Also upload checkpoints to Drive
  python -m colab.v1.train --preset train --resume checkpoints/v1_test/latest.pt
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from colab.v1.config import PresetName, TrainConfig, get_preset_config
from colab.v1.drive_sync import DriveSync
from colab.v1.encoder import encode_v1
from colab.v1.mcts import BatchedMCTS
from colab.v1.model import SaperaNet, build_model, load_checkpoint, save_checkpoint
from colab.v1.replay import ReplayBuffer
from sapera.core import SnakeGame


def make_eval_fn(model: SaperaNet, device: torch.device, use_amp: bool):
    def _eval(obs_batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return model.predict_np(obs_batch, device, use_amp=use_amp)

    return _eval


def run_self_play(
    model: SaperaNet,
    cfg: TrainConfig,
    replay: ReplayBuffer,
    *,
    device: torch.device,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Generate ``cfg.games_per_iteration`` episodes via batched 3-branch PUCT MCTS."""
    t0 = time.perf_counter()
    game_cfg = cfg.build_game_config()
    mcts = BatchedMCTS(
        make_eval_fn(model, device, cfg.use_amp),
        c_puct=cfg.c_puct,
        gamma=cfg.gamma,
        max_depth=cfg.max_depth,
        dirichlet_alpha=cfg.dirichlet_alpha,
        dirichlet_epsilon=cfg.dirichlet_epsilon,
        use_d4_eval=cfg.use_d4_eval,
        seed=int(rng.integers(1, 2**62)),
    )

    target_games = cfg.games_per_iteration
    n_slots = min(cfg.parallel_games, target_games)

    games: list[SnakeGame] = [
        SnakeGame(game_cfg, seed=int(rng.integers(1, 2**62))) for _ in range(n_slots)
    ]
    trees = mcts.create_trees(games)
    ep_obs: list[list[np.ndarray]] = [[] for _ in range(n_slots)]
    ep_pi: list[list[np.ndarray]] = [[] for _ in range(n_slots)]
    ep_rew: list[list[float]] = [[] for _ in range(n_slots)]
    active = [True] * n_slots
    started = n_slots

    scores: list[int] = []
    lengths: list[int] = []
    ep_steps: list[int] = []
    wins = 0
    total_env_steps = 0

    while any(active):
        active_idx = [i for i, a in enumerate(active) if a]
        active_trees = [trees[i] for i in active_idx]

        mcts.run_simulations(active_trees, cfg.num_sims, add_noise=True)

        for i in active_idx:
            g = games[i]
            tree = trees[i]
            obs = encode_v1(g)

            # Soft visit-count target pi (always tau=1.0 for clean policy learning)
            counts = tree.visit_counts().astype(np.float64)
            total_c = counts.sum()
            if total_c > 0.0:
                pi_target = (counts / total_c).astype(np.float32)
            else:
                pi_target = np.full(3, 1.0 / 3.0, dtype=np.float32)

            # Action selection: sample early for opening diversity, greedy afterward
            if g.steps < cfg.temp_threshold_steps:
                action = int(rng.choice(3, p=pi_target))
            else:
                max_v = counts.max()
                best = np.flatnonzero(counts == max_v)
                action = int(best[0]) if best.size == 1 else int(rng.choice(best))

            res = g.step(action)
            total_env_steps += 1
            ep_obs[i].append(obs)
            ep_pi[i].append(pi_target)
            ep_rew[i].append(float(res.reward))

            if res.done:
                replay.add_episode(ep_obs[i], ep_pi[i], ep_rew[i], gamma=cfg.gamma)
                scores.append(res.score)
                lengths.append(res.length)
                ep_steps.append(res.steps)
                if res.won:
                    wins += 1

                ep_obs[i].clear()
                ep_pi[i].clear()
                ep_rew[i].clear()

                if started < target_games:
                    games[i] = SnakeGame(game_cfg, seed=int(rng.integers(1, 2**62)))
                    trees[i] = mcts.create_trees([games[i]])[0]
                    started += 1
                else:
                    active[i] = False
            else:
                mcts.advance_tree(
                    tree,
                    action,
                    g,
                    ate_any_egg=(res.ate_food or res.ate_big_egg),
                )

    elapsed = max(1e-6, time.perf_counter() - t0)
    return {
        "sp_games": float(len(scores)),
        "sp_avg_score": float(np.mean(scores)),
        "sp_max_score": float(np.max(scores)),
        "sp_avg_len": float(np.mean(lengths)),
        "sp_avg_steps": float(np.mean(ep_steps)),
        "sp_win_rate": float(wins) / max(1, len(scores)),
        "sp_steps_per_sec": float(total_env_steps) / elapsed,
        "sp_seconds": elapsed,
    }


def train_network(
    model: SaperaNet,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    replay: ReplayBuffer,
    cfg: TrainConfig,
    *,
    device: torch.device,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Run ``cfg.train_steps_per_iter`` minibatch updates with D4 augmentation."""
    if len(replay) < cfg.min_replay_size:
        return {"loss": 0.0, "value_loss": 0.0, "policy_loss": 0.0}

    model.train()
    amp_enabled = cfg.use_amp and device.type == "cuda"
    tot_loss = 0.0
    tot_v = 0.0
    tot_p = 0.0

    for _ in range(cfg.train_steps_per_iter):
        obs_b, pi_b, z_b = replay.sample(cfg.batch_size, rng, augment_d4=True)
        obs_t = torch.from_numpy(obs_b).to(device, non_blocking=True)
        pi_t = torch.from_numpy(pi_b).to(device, non_blocking=True)
        z_t = torch.from_numpy(z_b).to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            logits, values = model(obs_t)
            v_loss = F.mse_loss(values.float(), z_t)
            log_probs = F.log_softmax(logits.float(), dim=-1)
            p_loss = -(pi_t * log_probs).sum(dim=-1).mean()
            loss = cfg.value_loss_weight * v_loss + cfg.policy_loss_weight * p_loss

        scaler.scale(loss).backward()
        if cfg.grad_clip > 0.0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        tot_loss += float(loss.item())
        tot_v += float(v_loss.item())
        tot_p += float(p_loss.item())

    steps = float(cfg.train_steps_per_iter)
    return {
        "loss": tot_loss / steps,
        "value_loss": tot_v / steps,
        "policy_loss": tot_p / steps,
    }


def evaluate_agent(
    model: SaperaNet,
    cfg: TrainConfig,
    *,
    device: torch.device,
    eval_seed_base: int = 100_000,
) -> dict[str, float]:
    """Evaluate deterministically with greedy MCTS (no Dirichlet noise)."""
    t0 = time.perf_counter()
    game_cfg = cfg.build_game_config()
    mcts = BatchedMCTS(
        make_eval_fn(model, device, cfg.use_amp),
        c_puct=cfg.c_puct,
        gamma=cfg.gamma,
        max_depth=cfg.max_depth,
        use_d4_eval=cfg.use_d4_eval,
        seed=eval_seed_base + 999,
    )

    n_games = cfg.eval_games
    games = [SnakeGame(game_cfg, seed=eval_seed_base + i) for i in range(n_games)]
    trees = mcts.create_trees(games)
    active = [True] * n_games
    rng = np.random.default_rng(eval_seed_base)

    while any(active):
        active_idx = [i for i, a in enumerate(active) if a]
        mcts.run_simulations([trees[i] for i in active_idx], cfg.eval_sims, add_noise=False)
        for i in active_idx:
            g = games[i]
            tree = trees[i]
            pi_greedy = tree.search_policy(temperature=0.0, rng=rng)
            action = int(np.argmax(pi_greedy))
            res = g.step(action)
            if res.done:
                active[i] = False
            else:
                mcts.advance_tree(
                    tree,
                    action,
                    g,
                    ate_any_egg=(res.ate_food or res.ate_big_egg),
                )

    scores = [g.score for g in games]
    lengths = [g.length for g in games]
    wins = sum(1 for g in games if g.won)
    return {
        "eval_avg_score": float(np.mean(scores)),
        "eval_max_score": float(np.max(scores)),
        "eval_avg_len": float(np.mean(lengths)),
        "eval_win_rate": float(wins) / max(1, n_games),
        "eval_seconds": time.perf_counter() - t0,
    }


def run_training(
    cfg: TrainConfig,
    *,
    resume_path: str | None = None,
    resume_from_drive: bool = False,
    init_weights_path: str | None = None,
    sync_drive: bool = False,
    drive_secret_name: str = "SAPERA_GDRIVE_JSON",
) -> list[dict[str, Any]]:
    """Run the full Sapera v1 AlphaZero training loop."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    ckpt_dir = Path(cfg.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    drive: DriveSync | None = None
    if sync_drive or resume_from_drive:
        drive = DriveSync(cfg.drive_folder, secret_name=drive_secret_name)
        print(f"[Drive] Connected via mode={drive.mode} -> {cfg.drive_folder}", flush=True)

    if resume_path is None and resume_from_drive and drive is not None:
        dl_ckpt = drive.download_if_exists("latest.pt", ckpt_dir / "latest.pt")
        if dl_ckpt is not None:
            resume_path = str(dl_ckpt)
            print(f"[Drive] Downloaded latest.pt -> {dl_ckpt}", flush=True)
        else:
            print("[Drive] No existing latest.pt found in remote folder; starting fresh.", flush=True)

    start_iter = 0
    history: list[dict[str, Any]] = []
    if resume_path is not None:
        model, _, start_iter, history, opt_state = load_checkpoint(
            resume_path, device=device
        )
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
        )
        if opt_state is not None:
            optimizer.load_state_dict(opt_state)
        print(f"[Resume] Loaded {resume_path} at iteration {start_iter}")
    else:
        model = build_model(cfg).to(device)
        if init_weights_path is not None:
            init_ckpt = torch.load(init_weights_path, map_location=device, weights_only=False)
            model.load_state_dict(init_ckpt["model_state_dict"])
            print(
                f"[WarmStart] Loaded initial model weights from {init_weights_path} "
                f"(source iter={init_ckpt.get('iteration', '?')})",
                flush=True,
            )
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
        )

    for pg in optimizer.param_groups:
        pg.setdefault("initial_lr", cfg.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, cfg.num_iterations),
        eta_min=cfg.min_lr,
        last_epoch=start_iter - 1,
    )

    scaler = torch.amp.GradScaler(
        device=device.type, enabled=(cfg.use_amp and device.type == "cuda")
    )
    replay = ReplayBuffer(
        capacity=cfg.replay_capacity,
        board_size=cfg.board_size,
        in_channels=cfg.in_channels,
        num_actions=cfg.num_actions,
    )

    print(
        f"[Sapera v1] device={device} | params={model.count_parameters():,} | "
        f"board={cfg.board_size}x{cfg.board_size} | K={cfg.num_sims} sims | "
        f"iters={cfg.num_iterations} | games/iter={cfg.games_per_iteration}"
    )

    best_eval = max(
        (m.get("eval_avg_score", float("-inf")) for m in history),
        default=float("-inf"),
    )

    for iteration in range(start_iter + 1, cfg.num_iterations + 1):
        sp_stats = run_self_play(model, cfg, replay, device=device, rng=rng)
        tr_stats = train_network(
            model, optimizer, scaler, replay, cfg, device=device, rng=rng
        )
        scheduler.step()

        row: dict[str, Any] = {
            "iteration": iteration,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "replay_size": len(replay),
            **sp_stats,
            **tr_stats,
        }

        eval_msg = ""
        is_best = False
        if iteration % cfg.eval_every == 0 or iteration == cfg.num_iterations:
            ev_stats = evaluate_agent(model, cfg, device=device)
            row.update(ev_stats)
            eval_msg = (
                f" | Eval: avg={ev_stats['eval_avg_score']:.2f}, "
                f"max={ev_stats['eval_max_score']:.0f}, "
                f"len={ev_stats['eval_avg_len']:.1f}, "
                f"win={ev_stats['eval_win_rate'] * 100:.1f}%"
            )
            if ev_stats["eval_avg_score"] > best_eval:
                best_eval = ev_stats["eval_avg_score"]
                is_best = True

        history.append(row)
        print(
            f"Iter {iteration:03d}/{cfg.num_iterations:03d} | "
            f"SP: avg={sp_stats['sp_avg_score']:.2f}, max={sp_stats['sp_max_score']:.0f}, "
            f"len={sp_stats['sp_avg_len']:.1f} ({sp_stats['sp_seconds']:.1f}s) | "
            f"Loss={tr_stats['loss']:.3f} (v={tr_stats['value_loss']:.3f}, "
            f"p={tr_stats['policy_loss']:.3f}) | buf={len(replay)}{eval_msg}",
            flush=True,
        )

        # Save metrics & checkpoints
        metrics_path = ckpt_dir / "metrics.json"
        metrics_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

        if is_best:
            best_path = save_checkpoint(
                ckpt_dir / "best.pt",
                model,
                optimizer,
                iteration=iteration,
                cfg=cfg,
                metrics=history,
            )
            if drive is not None:
                drive.upload(best_path)
                print(
                    f"[Drive] Uploaded new best.pt (eval_avg={best_eval:.2f})",
                    flush=True,
                )

        if iteration % cfg.checkpoint_every == 0 or iteration == cfg.num_iterations:
            latest_path = save_checkpoint(
                ckpt_dir / "latest.pt",
                model,
                optimizer,
                iteration=iteration,
                cfg=cfg,
                metrics=history,
            )
            periodic_name = f"ckpt_iter_{iteration:04d}.pt"
            periodic_path = ckpt_dir / periodic_name
            save_checkpoint(
                periodic_path,
                model,
                optimizer,
                iteration=iteration,
                cfg=cfg,
                metrics=history,
            )
            if drive is not None:
                drive.upload(latest_path)
                drive.upload(periodic_path)
                drive.upload(metrics_path)
                print(
                    f"[Drive] Uploaded latest.pt, {periodic_name}, metrics.json",
                    flush=True,
                )

    return history


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Sapera AlphaZero v1 (8x8, 3-ch, 3-branch MCTS)")
    p.add_argument(
        "--preset",
        choices=["smoke", "test", "train"],
        default="test",
        help="smoke (K=16), test (K=50), or train (K=100)",
    )
    p.add_argument("--num-sims", type=int, default=None, help="Override MCTS simulations per move")
    p.add_argument("--eval-sims", type=int, default=None, help="Override eval MCTS simulations")
    p.add_argument("--iterations", type=int, default=None, help="Override num_iterations")
    p.add_argument("--games-per-iter", type=int, default=None, help="Override games_per_iteration")
    p.add_argument("--parallel-games", type=int, default=None, help="Override parallel_games")
    p.add_argument("--lr", type=float, default=None, help="Override learning rate")
    p.add_argument("--checkpoint-dir", type=str, default=None, help="Override checkpoint directory")
    p.add_argument("--drive-folder", type=str, default=None, help="Override Drive folder path")
    p.add_argument("--resume", type=str, default=None, help="Path to checkpoint .pt to resume from")
    p.add_argument(
        "--init-weights",
        type=str,
        default=None,
        help="Optional checkpoint .pt to warm-start model weights (ignored if resuming)",
    )
    p.add_argument(
        "--resume-from-drive",
        action="store_true",
        help="Auto-download latest.pt from Google Drive if present and resume",
    )
    p.add_argument("--sync-drive", action="store_true", help="Upload checkpoints/metrics to Google Drive")
    p.add_argument(
        "--drive-secret-name",
        type=str,
        default="SAPERA_GDRIVE_JSON",
        help="Colab Secret / env var name for Drive OAuth JSON",
    )
    p.add_argument("--seed", type=int, default=None, help="Random seed")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    preset: PresetName = args.preset
    cfg = get_preset_config(preset)
    if args.num_sims is not None:
        cfg.num_sims = args.num_sims
    if args.eval_sims is not None:
        cfg.eval_sims = args.eval_sims
    if args.iterations is not None:
        cfg.num_iterations = args.iterations
    if args.games_per_iter is not None:
        cfg.games_per_iteration = args.games_per_iter
    if args.parallel_games is not None:
        cfg.parallel_games = args.parallel_games
    if args.lr is not None:
        cfg.lr = args.lr
    if args.checkpoint_dir is not None:
        cfg.checkpoint_dir = args.checkpoint_dir
    if args.drive_folder is not None:
        cfg.drive_folder = args.drive_folder
    if args.seed is not None:
        cfg.seed = args.seed

    run_training(
        cfg,
        resume_path=args.resume,
        resume_from_drive=args.resume_from_drive,
        init_weights_path=args.init_weights,
        sync_drive=args.sync_drive,
        drive_secret_name=args.drive_secret_name,
    )


if __name__ == "__main__":
    main()
