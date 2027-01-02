"""Main AlphaZero v5 fine-tuning loop (provably-solvable endgame focus: 2-10 empty squares).

Warm-starts from an untouched copy of ``v4/best.pt`` (61/64 = 95.3% pure K=100) and
concentrates 50% of training episodes on 100%-provably-solvable endgame positions
(``len 54..62``, i.e. 2 to 10 empty squares left), 20% on provably-solvable midgame
positions (``len 25..53``), and 30% on fresh full length-3 games.

Every state entering either pool is harvested STRICTLY from games that finished with
``won == True`` (64/64) and zero traps. Terminal-trap rule (-10.0) stays ON during
training and OFF during all PureEval and final 64-seed benchmarks.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from colab.v1.drive_sync import DriveSync
from colab.v1.encoder import encode_v1
from colab.v1.model import SaperaNet, build_model, load_checkpoint, save_checkpoint
from colab.v1.replay import ReplayBuffer
from colab.v2.train import evaluate_pure_v2, make_eval_fn
from colab.v3.trap_buffer import TrapValueBuffer
from colab.v4.mcts import V4TerminalTrapMCTS, is_terminal_trap
from colab.v4.rolling_pool import SplitTrapBuffer
from colab.v4.train import train_v4_network
from colab.v5.config import V5PresetName, V5TrainConfig, get_v5_preset_config
from colab.v5.endgame_pool import StartKind, ThreeStageCurriculumSampler
from sapera.core import SnakeGame
from sapera.types import GameState


def run_v5_self_play(
    model: SaperaNet,
    cfg: V5TrainConfig,
    replay: ReplayBuffer,
    trap_router: SplitTrapBuffer,
    curriculum: ThreeStageCurriculumSampler,
    *,
    device: torch.device,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Generate v5 episodes (50% endgame / 20% midgame / 30% fresh) & refresh both pools."""
    t0 = time.perf_counter()
    train_game_cfg = cfg.build_train_game_config()
    mcts = V4TerminalTrapMCTS(
        make_eval_fn(model, device, cfg.use_amp),
        trap_buffer=trap_router,
        trap_value_target=cfg.trap_value_target,
        trap_harvest_prob=cfg.trap_harvest_prob,
        trap_is_terminal=cfg.trap_is_terminal,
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
    start_kinds: list[StartKind] = []
    cand_endgame: list[list[GameState]] = [[] for _ in range(n_slots)]
    cand_midgame: list[list[GameState]] = [[] for _ in range(n_slots)]

    for _ in range(n_slots):
        g, kind = curriculum.sample_game(
            train_game_cfg,
            endgame_ratio=cfg.endgame_ratio,
            midgame_ratio=cfg.midgame_ratio,
            rng=rng,
        )
        games.append(g)
        was_trapped.append(is_terminal_trap(g))
        start_kinds.append(kind)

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
    eg_eps = 0
    eg_wins = 0
    mg_eps = 0
    eg_added_this_iter = 0
    mg_added_this_iter = 0
    trap_penalties_fired = 0
    total_env_steps = 0

    while any(active):
        active_idx = [i for i, a in enumerate(active) if a]
        mcts.run_simulations([trees[i] for i in active_idx], cfg.num_sims, add_noise=True)

        for i in active_idx:
            g = games[i]
            tree = trees[i]
            kind = start_kinds[i]
            obs = encode_v1(g)

            # Buffer provably-solvable endgame candidates (len 54..62) from fresh & midgame games
            if (
                kind != "endgame"
                and cfg.endgame_min_len <= g.length <= cfg.endgame_max_len
                and (g.steps % cfg.endgame_sample_stride == 0)
                and not was_trapped[i]
            ):
                cand_endgame[i].append(g.get_state())

            # Buffer provably-solvable midgame candidates (len 25..53) from fresh games
            if (
                kind == "fresh"
                and cfg.midgame_min_len <= g.length <= cfg.midgame_max_len
                and (g.steps % cfg.rolling_sample_stride == 0)
                and not was_trapped[i]
            ):
                cand_midgame[i].append(g.get_state())

            counts = tree.visit_counts().astype(np.float64)
            total_c = counts.sum()
            if total_c > 0.0:
                pi_target = (counts / total_c).astype(np.float32)
            else:
                pi_target = np.full(3, 1.0 / 3.0, dtype=np.float32)

            temp_steps = cfg.endgame_temp_steps if kind == "endgame" else cfg.temp_threshold_steps
            if local_step_counts[i] < temp_steps:
                action = int(rng.choice(3, p=pi_target))
            else:
                max_v = counts.max()
                best = np.flatnonzero(counts == max_v)
                action = int(best[0]) if best.size == 1 else int(rng.choice(best))

            res = g.step(action)
            local_step_counts[i] += 1
            total_env_steps += 1
            step_reward = float(res.reward)
            trapped_terminal = False

            if not res.done:
                now_trapped = is_terminal_trap(g)
                if now_trapped:
                    trap_router.add(encode_v1(g), cfg.trap_value_target)
                    if cfg.trap_is_terminal:
                        step_reward = cfg.trap_penalty
                        trapped_terminal = True
                        trap_penalties_fired += 1
                    elif not was_trapped[i]:
                        step_reward += cfg.trap_penalty
                        trap_penalties_fired += 1
                was_trapped[i] = now_trapped
            else:
                was_trapped[i] = False

            ep_obs[i].append(obs)
            ep_pi[i].append(pi_target)
            ep_rew[i].append(step_reward)

            if res.done or trapped_terminal:
                replay.add_episode(ep_obs[i], ep_pi[i], ep_rew[i], gamma=cfg.gamma)
                scores.append(res.score)
                lengths.append(res.length)
                ep_steps.append(local_step_counts[i])
                won_clean = bool(res.won and not trapped_terminal)
                if kind == "endgame":
                    eg_eps += 1
                    if won_clean:
                        eg_wins += 1
                elif kind == "midgame":
                    mg_eps += 1
                if won_clean:
                    wins += 1
                    # ONLY commit candidate states from 100%-provably-solvable 64/64 wins!
                    if cand_endgame[i]:
                        eg_added_this_iter += curriculum.add_winning_endgame_states(cand_endgame[i])
                    if cand_midgame[i]:
                        mg_added_this_iter += curriculum.add_winning_midgame_states(cand_midgame[i])

                cand_endgame[i].clear()
                cand_midgame[i].clear()
                ep_obs[i].clear()
                ep_pi[i].clear()
                ep_rew[i].clear()

                if started < target_games:
                    ng, nkind = curriculum.sample_game(
                        train_game_cfg,
                        endgame_ratio=cfg.endgame_ratio,
                        midgame_ratio=cfg.midgame_ratio,
                        rng=rng,
                    )
                    games[i] = ng
                    was_trapped[i] = is_terminal_trap(ng)
                    local_step_counts[i] = 0
                    start_kinds[i] = nkind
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
        "sp_endgame_frac": float(eg_eps) / n_done,
        "sp_midgame_frac": float(mg_eps) / n_done,
        "sp_endgame_win_rate": (float(eg_wins) / eg_eps) if eg_eps > 0 else 0.0,
        "sp_avg_score": float(np.mean(scores)),
        "sp_max_score": float(np.max(scores)),
        "sp_avg_len": float(np.mean(lengths)),
        "sp_avg_steps": float(np.mean(ep_steps)),
        "sp_win_rate": float(wins) / n_done,
        "sp_trap_events": float(trap_penalties_fired),
        "sp_traps_harvested": float(mcts.harvested_this_call),
        "eg_pool_size": float(len(curriculum.endgame_pool)),
        "eg_pool_added": float(eg_added_this_iter),
        "mg_pool_size": float(len(curriculum.midgame_pool)),
        "mg_pool_added": float(mg_added_this_iter),
        "trap_buf_size": float(len(trap_router.train_buf)),
        "sp_steps_per_sec": float(total_env_steps) / elapsed,
        "sp_seconds": elapsed,
    }


def run_v5_training(
    cfg: V5TrainConfig,
    *,
    resume_path: str | None = None,
    resume_from_drive: bool = False,
    init_weights_path: str | None = None,
    sync_drive: bool = False,
    drive_secret_name: str = "SAPERA_GDRIVE_JSON",
) -> list[dict[str, Any]]:
    """Run Sapera v5 endgame fine-tuning from an untouched copy of v4's best weights."""
    cfg.validate_prior_versions_untouched()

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
            print("[Drive] No existing v5 latest.pt found; starting fresh from v4 copy.", flush=True)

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
                f"v5 requires an untouched copy of v4 best.pt at {src_weights!r}."
            )
        init_ckpt = torch.load(src_weights, map_location=device, weights_only=False)
        model.load_state_dict(init_ckpt["model_state_dict"])
        print(
            f"[v5 Init] Loaded copied v4 weights from {src_weights} "
            f"(source iter={init_ckpt.get('iteration', '?')})",
            flush=True,
        )
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
        )

    pool_path = ckpt_dir / "curriculum_pools.pkl"
    if not pool_path.exists() and resume_from_drive and drive is not None:
        drive.download_if_exists("curriculum_pools.pkl", pool_path)
    if pool_path.exists():
        curriculum = ThreeStageCurriculumSampler.load(
            pool_path,
            endgame_capacity=cfg.endgame_pool_capacity,
            midgame_capacity=cfg.rolling_pool_capacity,
        )
        print(
            f"[Pool] Restored curriculum pools (endgame={len(curriculum.endgame_pool)}, "
            f"midgame={len(curriculum.midgame_pool)})",
            flush=True,
        )
    else:
        curriculum = ThreeStageCurriculumSampler(
            endgame_capacity=cfg.endgame_pool_capacity,
            midgame_capacity=cfg.rolling_pool_capacity,
        )
        print(
            "[Pool] Fresh empty pools (Iter 1 runs 100% fresh games to seed provably-solvable "
            f"endgames len {cfg.endgame_min_len}..{cfg.endgame_max_len} & midgames len {cfg.midgame_min_len}..{cfg.midgame_max_len})",
            flush=True,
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
    train_trap_buf = TrapValueBuffer(
        capacity=cfg.trap_buffer_capacity,
        board_size=cfg.board_size,
        in_channels=cfg.in_channels,
    )
    val_trap_buf = TrapValueBuffer(
        capacity=cfg.heldout_trap_capacity,
        board_size=cfg.board_size,
        in_channels=cfg.in_channels,
    )
    trap_router = SplitTrapBuffer(
        train_trap_buf,
        val_trap_buf,
        val_frac=cfg.heldout_trap_frac,
        seed=cfg.seed + 999,
    )

    print(
        f"[Sapera v5] device={device} | params={model.count_parameters():,} | "
        f"K={cfg.num_sims} | iters={cfg.num_iterations} | lr={cfg.lr}->{cfg.min_lr} | "
        f"mix={int(cfg.endgame_ratio*100)}% endgame(len {cfg.endgame_min_len}-{cfg.endgame_max_len}) / "
        f"{int(cfg.midgame_ratio*100)}% midgame / {int((1-cfg.endgame_ratio-cfg.midgame_ratio)*100)}% fresh | "
        f"trap_terminal={cfg.trap_is_terminal} ({cfg.trap_penalty:+.1f}) | eval={cfg.eval_games}g every {cfg.eval_every}",
        flush=True,
    )

    best_key = max(
        (
            (m.get("eval_win_rate", -1.0), m.get("eval_avg_score", float("-inf")))
            for m in history
            if "eval_avg_score" in m
        ),
        default=(-1.0, float("-inf")),
    )

    for iteration in range(start_iter + 1, cfg.num_iterations + 1):
        sp_stats = run_v5_self_play(
            model, cfg, replay, trap_router, curriculum, device=device, rng=rng
        )
        tr_stats = train_v4_network(
            model, optimizer, scaler, replay, train_trap_buf, val_trap_buf, cfg, device=device, rng=rng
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
                f" | PureEval({cfg.eval_games}g): avg={ev_stats['eval_avg_score']:.2f}, "
                f"len={ev_stats['eval_avg_len']:.1f}, win={ev_stats['eval_win_rate']*100:.1f}%"
            )
            cur_key = (ev_stats["eval_win_rate"], ev_stats["eval_avg_score"])
            if cur_key > best_key:
                best_key = cur_key
                is_best = True

        history.append(row)
        print(
            f"Iter {iteration:03d}/{cfg.num_iterations:03d} | "
            f"SP: avg={sp_stats['sp_avg_score']:.2f}, len={sp_stats['sp_avg_len']:.1f}, "
            f"win={sp_stats['sp_win_rate']*100:.1f}% (eg_win={sp_stats['sp_endgame_win_rate']*100:.1f}%), "
            f"eg_pool={int(sp_stats['eg_pool_size'])}(+{int(sp_stats['eg_pool_added'])}) "
            f"({sp_stats['sp_seconds']:.1f}s) | "
            f"Loss={tr_stats['loss']:.3f} (v={tr_stats['value_loss']:.2f}, "
            f"tv={tr_stats['trap_value_loss']:.2f}, tr_v={tr_stats['trap_v_pred']:+.2f}, "
            f"val_v={tr_stats['val_trap_v_pred']:+.2f}, p={tr_stats['policy_loss']:.3f}){eval_msg}",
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
                    f"[Drive] Uploaded new v5 best.pt (win={best_key[0]*100:.1f}%, avg={best_key[1]:.2f})",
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
            curriculum.save(pool_path)
            if drive is not None:
                drive.upload(latest_path)
                drive.upload(periodic_path)
                drive.upload(pool_path)
                drive.upload(metrics_path)
                print(
                    f"[Drive] Uploaded latest.pt, {periodic_name}, curriculum_pools.pkl, metrics.json",
                    flush=True,
                )

    return history


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fine-tune Sapera AlphaZero v5 (provably-solvable endgame focus)")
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
    preset: V5PresetName = args.preset
    cfg = get_v5_preset_config(preset)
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

    run_v5_training(
        cfg,
        resume_path=args.resume,
        resume_from_drive=args.resume_from_drive,
        init_weights_path=args.init_weights,
        sync_drive=args.sync_drive,
        drive_secret_name=args.drive_secret_name,
    )


if __name__ == "__main__":
    main()
