"""Main AlphaZero v2 fine-tuning loop (midgame curriculum + Option A trap penalty).

Key guarantees:
  1. NEVER writes to ``v1`` checkpoint directories — loads from an isolated copy of v1's
     ``best.pt`` and saves exclusively into ``cfg.checkpoint_dir`` / ``cfg.drive_folder``.
  2. Training self-play mixes 75% D4-augmented midgame states (length 25..55) + 25% fresh
     length-3 games, applying ``trap_penalty`` (-10.0) on entering a sealed no-escape pocket
     and letting the episode finish (Option A) so SaperaNet's Value Head learns negative
     values on trapped boards.
  3. Evaluation runs on 100% unmodified Sapera Snake rules (``use_trap_penalty=False``,
     length-3 start, standard rewards) so v2 vs v1 is strictly apples-to-apples!
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from colab.v1.drive_sync import DriveSync
from colab.v1.encoder import encode_v1
from colab.v1.model import SaperaNet, build_model, load_checkpoint, save_checkpoint
from colab.v1.replay import ReplayBuffer
from colab.v2.config import V2PresetName, V2TrainConfig, get_v2_preset_config
from colab.v2.harvest import (
    harvest_midgame_states,
    load_midgame_pool,
    sample_curriculum_game,
    save_midgame_pool,
)
from colab.v2.mcts import TrapAwareBatchedMCTS
from colab.v2.trap import is_trapped_no_escape
from sapera.core import SnakeGame
from sapera.types import GameState


def make_eval_fn(model: SaperaNet, device: torch.device, use_amp: bool):
    def _eval(obs_batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return model.predict_np(obs_batch, device, use_amp=use_amp)

    return _eval


def run_v2_self_play(
    model: SaperaNet,
    cfg: V2TrainConfig,
    replay: ReplayBuffer,
    midgame_pool: Sequence[GameState],
    *,
    device: torch.device,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Generate ``cfg.games_per_iteration`` v2 curriculum episodes with Option A trap penalty."""
    t0 = time.perf_counter()
    train_game_cfg = cfg.build_train_game_config()
    mcts = TrapAwareBatchedMCTS(
        make_eval_fn(model, device, cfg.use_amp),
        c_puct=cfg.c_puct,
        gamma=cfg.gamma,
        max_depth=cfg.max_depth,
        dirichlet_alpha=cfg.dirichlet_alpha,
        dirichlet_epsilon=cfg.dirichlet_epsilon,
        use_d4_eval=cfg.use_d4_eval,
        use_trap_penalty=True,
        trap_penalty=cfg.trap_penalty,
        seed=int(rng.integers(1, 2**62)),
    )

    target_games = cfg.games_per_iteration
    n_slots = min(cfg.parallel_games, target_games)

    games: list[SnakeGame] = []
    was_trapped: list[bool] = []
    local_step_counts: list[int] = [0] * n_slots
    midgame_flags: list[bool] = []
    for _ in range(n_slots):
        g, is_mid = sample_curriculum_game(
            train_game_cfg,
            midgame_pool,
            midgame_ratio=cfg.midgame_ratio,
            rng=rng,
        )
        games.append(g)
        was_trapped.append(is_trapped_no_escape(g))
        midgame_flags.append(is_mid)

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
    midgame_episodes = 0
    trap_penalties_fired = 0
    total_env_steps = 0

    while any(active):
        active_idx = [i for i, a in enumerate(active) if a]
        active_trees = [trees[i] for i in active_idx]

        mcts.run_simulations(active_trees, cfg.num_sims, add_noise=True)

        for i in active_idx:
            g = games[i]
            tree = trees[i]
            obs = encode_v1(g)

            counts = tree.visit_counts().astype(np.float64)
            total_c = counts.sum()
            if total_c > 0.0:
                pi_target = (counts / total_c).astype(np.float32)
            else:
                pi_target = np.full(3, 1.0 / 3.0, dtype=np.float32)

            # Explore briefly at the start of each episode (relative to start state)
            if local_step_counts[i] < cfg.temp_threshold_steps:
                action = int(rng.choice(3, p=pi_target))
            else:
                max_v = counts.max()
                best = np.flatnonzero(counts == max_v)
                action = int(best[0]) if best.size == 1 else int(rng.choice(best))

            res = g.step(action)
            local_step_counts[i] += 1
            total_env_steps += 1
            step_reward = float(res.reward)

            # Option A: Penalize immediately on entering a sealed no-escape pocket, then play out
            if not res.done:
                now_trapped = is_trapped_no_escape(g)
                if now_trapped and not was_trapped[i]:
                    step_reward += cfg.trap_penalty
                    trap_penalties_fired += 1
                was_trapped[i] = now_trapped
            else:
                was_trapped[i] = False

            ep_obs[i].append(obs)
            ep_pi[i].append(pi_target)
            ep_rew[i].append(step_reward)

            if res.done:
                replay.add_episode(ep_obs[i], ep_pi[i], ep_rew[i], gamma=cfg.gamma)
                scores.append(res.score)
                lengths.append(res.length)
                ep_steps.append(local_step_counts[i])
                if res.won:
                    wins += 1
                if midgame_flags[i]:
                    midgame_episodes += 1

                ep_obs[i].clear()
                ep_pi[i].clear()
                ep_rew[i].clear()

                if started < target_games:
                    ng, is_mid = sample_curriculum_game(
                        train_game_cfg,
                        midgame_pool,
                        midgame_ratio=cfg.midgame_ratio,
                        rng=rng,
                    )
                    games[i] = ng
                    was_trapped[i] = is_trapped_no_escape(ng)
                    local_step_counts[i] = 0
                    midgame_flags[i] = is_mid
                    trees[i] = mcts.create_trees([ng])[0]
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
    n_done = max(1, len(scores))
    return {
        "sp_games": float(len(scores)),
        "sp_midgame_frac": float(midgame_episodes) / n_done,
        "sp_avg_score": float(np.mean(scores)),
        "sp_max_score": float(np.max(scores)),
        "sp_avg_len": float(np.mean(lengths)),
        "sp_avg_steps": float(np.mean(ep_steps)),
        "sp_win_rate": float(wins) / n_done,
        "sp_trap_events": float(trap_penalties_fired),
        "sp_steps_per_sec": float(total_env_steps) / elapsed,
        "sp_seconds": elapsed,
    }


def train_network(
    model: SaperaNet,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    replay: ReplayBuffer,
    cfg: V2TrainConfig,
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


def evaluate_pure_v2(
    model: SaperaNet,
    cfg: V2TrainConfig,
    *,
    device: torch.device,
    eval_seed_base: int = 100_000,
    num_games: int | None = None,
    eval_sims: int | None = None,
) -> dict[str, float]:
    """Pure unmodified Sapera evaluation (ZERO trap penalty, fresh length-3 starts)."""
    t0 = time.perf_counter()
    game_cfg = cfg.build_eval_game_config()
    n_games = cfg.eval_games if num_games is None else num_games
    sims = cfg.eval_sims if eval_sims is None else eval_sims

    mcts = TrapAwareBatchedMCTS(
        make_eval_fn(model, device, cfg.use_amp),
        c_puct=cfg.c_puct,
        gamma=cfg.gamma,
        max_depth=cfg.max_depth,
        use_d4_eval=cfg.use_d4_eval,
        use_trap_penalty=False,  # STRICTLY OFF during evaluation!
        seed=eval_seed_base + 999,
    )

    games = [SnakeGame(game_cfg, seed=eval_seed_base + i) for i in range(n_games)]
    trees = mcts.create_trees(games)
    active = [True] * n_games
    rng = np.random.default_rng(eval_seed_base)

    while any(active):
        active_idx = [i for i, a in enumerate(active) if a]
        mcts.run_simulations([trees[i] for i in active_idx], sims, add_noise=False)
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


def run_v2_training(
    cfg: V2TrainConfig,
    *,
    resume_path: str | None = None,
    resume_from_drive: bool = False,
    init_weights_path: str | None = None,
    sync_drive: bool = False,
    drive_secret_name: str = "SAPERA_GDRIVE_JSON",
) -> list[dict[str, Any]]:
    """Run Sapera v2 fine-tuning from a copy of v1's best weights."""
    cfg.validate_v1_untouched()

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
            print("[Drive] No existing v2 latest.pt found; starting fresh from v1 copy.", flush=True)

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
        print(f"[Resume] Loaded {resume_path} at iteration {start_iter}", flush=True)
    else:
        model = build_model(cfg).to(device)
        src_weights = init_weights_path or cfg.init_weights_copy
        if not src_weights or not Path(src_weights).exists():
            raise FileNotFoundError(
                f"v2 requires a copied v1 checkpoint at {src_weights!r} (never modifies original v1)."
            )
        init_ckpt = torch.load(src_weights, map_location=device, weights_only=False)
        model.load_state_dict(init_ckpt["model_state_dict"])
        print(
            f"[v2 Init] Loaded copied v1 weights from {src_weights} "
            f"(source iter={init_ckpt.get('iteration', '?')})",
            flush=True,
        )
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
        )

    # Load or harvest the midgame state pool (also persisted on Drive for crash-safe resumes)
    pool_path = ckpt_dir / "midgame_pool.pkl"
    if not pool_path.exists() and drive is not None:
        drive.download_if_exists("midgame_pool.pkl", pool_path)

    if pool_path.exists():
        midgame_pool = load_midgame_pool(pool_path)
        print(f"[Harvest] Loaded existing midgame pool ({len(midgame_pool)} states) from {pool_path}", flush=True)
    else:
        midgame_pool = harvest_midgame_states(
            make_eval_fn(model, device, cfg.use_amp),
            cfg,
            rng=rng,
        )
        save_midgame_pool(midgame_pool, pool_path)
        if drive is not None:
            drive.upload(pool_path)
            print("[Drive] Uploaded midgame_pool.pkl", flush=True)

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
        f"[Sapera v2] device={device} | params={model.count_parameters():,} | "
        f"K={cfg.num_sims} | iters={cfg.num_iterations} | midgame={int(cfg.midgame_ratio*100)}% "
        f"(len {cfg.midgame_min_len}..{cfg.midgame_max_len}) | trap_penalty={cfg.trap_penalty}",
        flush=True,
    )

    # Best checkpoint selection prefers highest win rate first, then highest avg score
    best_key = max(
        (
            (m.get("eval_win_rate", -1.0), m.get("eval_avg_score", float("-inf")))
            for m in history
            if "eval_avg_score" in m
        ),
        default=(-1.0, float("-inf")),
    )

    for iteration in range(start_iter + 1, cfg.num_iterations + 1):
        sp_stats = run_v2_self_play(
            model, cfg, replay, midgame_pool, device=device, rng=rng
        )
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
            ev_stats = evaluate_pure_v2(model, cfg, device=device)
            row.update(ev_stats)
            eval_msg = (
                f" | PureEval: avg={ev_stats['eval_avg_score']:.2f}, "
                f"max={ev_stats['eval_max_score']:.0f}, "
                f"len={ev_stats['eval_avg_len']:.1f}, "
                f"win={ev_stats['eval_win_rate'] * 100:.1f}%"
            )
            cur_key = (ev_stats["eval_win_rate"], ev_stats["eval_avg_score"])
            if cur_key > best_key:
                best_key = cur_key
                is_best = True

        history.append(row)
        print(
            f"Iter {iteration:03d}/{cfg.num_iterations:03d} | "
            f"SP: avg={sp_stats['sp_avg_score']:.2f}, len={sp_stats['sp_avg_len']:.1f}, "
            f"win={sp_stats['sp_win_rate']*100:.1f}%, traps={int(sp_stats['sp_trap_events'])} "
            f"({sp_stats['sp_seconds']:.1f}s) | "
            f"Loss={tr_stats['loss']:.3f} (v={tr_stats['value_loss']:.3f}, "
            f"p={tr_stats['policy_loss']:.3f}) | buf={len(replay)}{eval_msg}",
            flush=True,
        )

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
                    f"[Drive] Uploaded new v2 best.pt (win={best_key[0]*100:.1f}%, avg={best_key[1]:.2f})",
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
    p = argparse.ArgumentParser(description="Fine-tune Sapera AlphaZero v2 (midgame + trap penalty)")
    p.add_argument("--preset", choices=["smoke", "train"], default="train")
    p.add_argument("--init-weights", type=str, default=None, help="Path to copied v1 best.pt")
    p.add_argument("--num-sims", type=int, default=None)
    p.add_argument("--eval-sims", type=int, default=None)
    p.add_argument("--iterations", type=int, default=None)
    p.add_argument("--games-per-iter", type=int, default=None)
    p.add_argument("--parallel-games", type=int, default=None)
    p.add_argument("--trap-penalty", type=float, default=None)
    p.add_argument("--midgame-ratio", type=float, default=None)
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
    preset: V2PresetName = args.preset
    cfg = get_v2_preset_config(preset)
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
    if args.trap_penalty is not None:
        cfg.trap_penalty = args.trap_penalty
    if args.midgame_ratio is not None:
        cfg.midgame_ratio = args.midgame_ratio
    if args.checkpoint_dir is not None:
        cfg.checkpoint_dir = args.checkpoint_dir
    if args.drive_folder is not None:
        cfg.drive_folder = args.drive_folder
    if args.seed is not None:
        cfg.seed = args.seed

    run_v2_training(
        cfg,
        resume_path=args.resume,
        resume_from_drive=args.resume_from_drive,
        init_weights_path=args.init_weights,
        sync_drive=args.sync_drive,
        drive_secret_name=args.drive_secret_name,
    )


if __name__ == "__main__":
    main()
