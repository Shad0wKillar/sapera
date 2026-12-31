# Sapera — RL-Ready Snake Engine

**Sapera** is a clean, deterministic, zero-edge-case Python Snake game and reinforcement learning environment designed for both human play and serious RL / AlphaZero research.

---

## Features

### RL-First Core Engine
- **O(1) stepping & egg spawning**: Swap-remove free list guarantees exact uniform sampling over empty cells with zero rejection loops even when 99% full.
- **Vacating-tail legality**: Moving into the tail cell is legal when not growing and `length > 2` (enabling tight coils and Hamiltonian cycles), while forbidding length-2 180° neck-swaps and blocking tail entry during pending growth.
- **Board-full victory**: Filling 100% of the grid cleanly ends with `won=True, terminated=True, food=None` across all observation encoders and renderers.
- **Timed 2×2 Big Egg**: Spawns alongside every 5th, 9th, 13th... normal egg (`big_egg_every=4`), lasts a deterministic tick countdown (`big_egg_duration_steps=50`, 5.0s at 10 FPS), awards **+5 points** (`+1` for normal eggs), skips cleanly in endgame when no free 2×2 area exists, and despawns automatically if only its 4 cells remain empty for a normal egg.
- **Strict `terminated` vs `truncated`**: Wall/self collisions and wins set `terminated=True`; starvation and `max_episode_steps` set `truncated=True` for accurate value bootstrapping.
- **Action modes & masking**: Supports `absolute` (4 actions) and `relative` (3 actions) modes with exact `action_mask()` exposed on every step.
- **Exploit-free rewards**: Scaled sparse defaults (`food=+1.0`, `big_egg=+5.0`, `death=-1.0`, `win=+5.0`) plus optional discounted potential-based distance shaping (`distance_shaping_scale`, `shaping_gamma`).
- **Deterministic per-env PRNG & seeded branching**: Shared 64-bit SplitMix64 PRNG across `SnakeGame` and `VectorSnakeEnv` enables exact checkpoints (`get_state` / `set_state`) and common-random-number rollouts from any mid-game state (`clone(seed=...)`, `fork(n, seed=...)`, `VectorSnakeEnv.load_state_to_all(...)`).
- **Exact `D4` symmetry equivariance**: All 8 rotations/reflections (`Symmetry`) preserve seeded initial spawns, normal egg spawns, and 2×2 big egg spawns — plus `transform_grid()` and `transform_policy()` helpers for AlphaZero replay augmentation and MCTS leaf evaluation.

### High-Throughput Vectorized Rollouts
- `VectorSnakeEnv` steps hundreds or thousands of independent games in parallel via pure NumPy with same-step auto-reset, `final_observation` capture, independent per-env PRNGs, and bit-for-bit parity with `SnakeGame`.
- Measured throughput on a 2-core ARM CPU (`10×10` board):
  - `SnakeGame` (core): **~229k steps/sec**
  - `SnakeEnv` (Gymnasium, `grid`): **~84k steps/sec**
  - `VectorSnakeEnv` (`N=1024`, `grid`): **~691k steps/sec**
  - `VectorSnakeEnv` (`N=1024`, `features`): **~300k steps/sec**

### Three Playable UIs (with 2-Slot Input Buffering)
- **HD Terminal UI (`--ui tui`)**: 24-bit TrueColor half-block (`▀`) pixel-art renderer with directional eyes, pulsing apple & 2×2 golden big egg, sparkle bursts, fill/countdown progress bars, and modal overlays (auto-selected on headless/SSH terminals).
- **Browser Web UI (`--ui web`)**: Zero-dependency HTML5 Canvas UI backed directly by the Python `SnakeGame` engine.
- **Desktop Pygame UI (`--ui pygame`)**: Smooth anti-aliased desktop window (auto-selected when a display is present).

---

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

*(Or with [`uv`](https://docs.astral.sh/uv/): `uv sync` / `uv run sapera-play`.)*

---

## Quick Usage

### Play Interactively
```bash
# Auto-detects UI (Pygame with display, HD TrueColor TUI on headless terminals)
sapera-play --width 12 --height 12 --fps 10

# Or choose a specific UI backend:
sapera-play --ui tui --width 12 --height 12 --fps 10
sapera-play --ui web --port 8765
sapera-play --ui pygame --width 12 --height 12 --fps 10
```
*Controls: Arrow keys / WASD to steer, `Space` pause, `R` restart, `+/-` speed, `Q`/`Esc` quit.*

### Single-Agent Gymnasium Environment
```python
from sapera import GameConfig, SnakeEnv

cfg = GameConfig(width=10, height=10, action_mode="absolute", enable_big_egg=True)
env = SnakeEnv(cfg, obs_mode="grid")  # obs_mode: "grid" | "features" | "dict" | "rgb"
obs, info = env.reset(seed=42)
obs, reward, terminated, truncated, info = env.step(1)
```

### Parallel Vectorized Rollouts & Seeded Branching
```python
import numpy as np
from sapera import GameConfig, SnakeGame, Symmetry, VectorSnakeEnv

cfg = GameConfig(width=10, height=10)
vec = VectorSnakeEnv(num_envs=256, config=cfg, obs_mode="grid", seed=42)
obs, infos = vec.reset(seed=42)
obs, rewards, terminated, truncated, infos = vec.step(np.zeros(256, dtype=np.int32))

# Branch 10 deterministic rollouts from a mid-game checkpoint using the same seed
game = SnakeGame(cfg, seed=7)
game.step(1)
branches = game.fork(10, seed=999)

# Or load that checkpoint into all N parallel vectorized envs with a shared seed
vec10 = VectorSnakeEnv(num_envs=10, config=cfg)
vec10.load_state_to_all(game.get_state(), seed=999)

# Mirror / rotate with exact seeded equivariance
flipped = game.transformed(Symmetry.FLIP_H)
```

### Tests & Benchmarks
```bash
pytest -v
sapera-bench --steps 40000
```

---

## Observations

| Mode | Shape / Type | Description |
| :--- | :--- | :--- |
| `"grid"` | `(5, H, W)` `float32` `[0, 1]` | Channels: `head`, `body_order_gradient`, `tail`, `normal_egg`, `big_egg_timer` |
| `"features"` | `(28,)` `float32` `[-1, 1]` | Vacating-tail-aware relative dangers, heading, normal/big egg deltas, clearances, fill & starvation ratios |
| `"dict"` | `Dict` | `{"grid", "features", "action_mask"}` |
| `"rgb"` | `(H*cs, W*cs, 3)` `uint8` | Headless pure-NumPy RGB board frame |

---

## Roadmap
- [x] Zero-edge-case headless core engine + timed 2×2 Big Egg
- [x] Deterministic per-env PRNG, mid-game branching, and exact `D4` equivariance
- [x] Gymnasium `SnakeEnv` + high-throughput NumPy `VectorSnakeEnv`
- [x] Playable HD Terminal UI, Browser Web UI, and Pygame UI
- [ ] AlphaGo Zero-style PyTorch ResNet + batched stochastic-safe PUCT MCTS trainer
- [ ] Board-size curriculum (`6×6 → 8×8 → 10×10 → 12×12`) & agent replay viewer
