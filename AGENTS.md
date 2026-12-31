# Agent Guidelines for Sapera

> **Local context:** If `AGENTS.local.md` exists in the repository root (gitignored), read it first for private local environment, cloud compute, and research notes. Never commit `AGENTS.local.md`, `.local/`, credential JSON files, personal emails, or copyrighted PDFs.

## Project Overview

Sapera is a zero-edge-case, RL-ready Python Snake engine (`src/sapera/`) with:
- Pure headless O(1) core engine ([core.py](src/sapera/core.py))
- Per-environment deterministic 64-bit SplitMix64 PRNG ([prng.py](src/sapera/prng.py))
- Exact `D4` dihedral symmetry equivariance ([symmetry.py](src/sapera/symmetry.py))
- Timed 2×2 Big Egg bonus food mechanic (spawns alongside every 5th/9th/... normal egg when 2×2 space exists)
- Gymnasium-compliant single environment ([env.py](src/sapera/env.py))
- High-throughput NumPy vectorized environment ([vec_env.py](src/sapera/vec_env.py))
- Headless RGB + Pygame + HD half-block Terminal UI + Browser Web UI ([render.py](src/sapera/render.py), [tui.py](src/sapera/tui.py), [web.py](src/sapera/web.py), [play.py](src/sapera/play.py))

## Non-Negotiable Engine Invariants

1. **Exact `SnakeGame` ↔ `VectorSnakeEnv` parity:** Any change to rules, rewards, PRNG, big eggs, symmetries, or observations MUST preserve bit-for-bit parity between `SnakeGame` and `VectorSnakeEnv` and pass all equivalence tests.
2. **Vacating-tail legality:** Entering the tail cell is legal when not growing and `length > 2`; length-2 180° neck-swaps are forbidden; tail entry is illegal when `pending_growth > 0`.
3. **Strict `terminated` vs `truncated`:** Wall/self collisions and full-board wins set `terminated=True`; starvation and `max_episode_steps` set `truncated=True`.
4. **D4 equivariance:** Running with `(seed=S, symmetry=k)` and transformed actions `T_k(a)` must produce the exact transformed board, food, and 2×2 big-egg trajectory as `(seed=S, symmetry=0)`.

## Development Commands

```bash
.venv/bin/pytest -v       # Run full test suite (74 tests)
.venv/bin/sapera-bench    # Benchmark single-env & vectorized rollout throughput
.venv/bin/sapera-play     # Play interactively (auto-selects Pygame / HD TUI / Web)
```
