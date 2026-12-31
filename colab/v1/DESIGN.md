# Sapera AlphaZero — `colab/v1` Architecture & MCTS Design

Target game: **8×8 Sapera Snake** (`action_mode="relative"` → 3 actions: `0 = Straight`, `1 = Turn Right`, `2 = Turn Left`).

---

## 1. Input Tensor — Shape `(B, 3, 8, 8)` (`float32`)

| Channel | Name | Values |
| :---: | :--- | :--- |
| `0` | **Big Egg** | `timer / duration` (`1.0 → 0.0`) on the 2×2 big egg cells; `0.0` elsewhere |
| `1` | **Snake Body** | `1.0` at head, linearly decreasing to `0.05` at tail; `0.0` on empty cells |
| `2` | **Small Egg** | `1.0` at the small egg cell; `0.0` elsewhere |

---

## 2. Neural Network (`SaperaNet`) — ~450K Parameters

All spatial convolutions use `kernel_size=3, stride=1, padding=1` (no pooling/downsampling) so the grid stays `8×8` throughout the trunk.

### Block 1 — Stem (Input Projection)
- **Input:** `(B, 3, 8, 8)`
- **Layers:** `Conv2d(3 → 64, k=3×3, s=1, p=1, bias=False)` → `BatchNorm2d(64)` → `ReLU`
- **Output:** `(B, 64, 8, 8)`
- **Purpose:** Lifts the 3 raw board channels into 64 feature maps and detects immediate 3×3 local patterns around every cell (walls, head direction, adjacent body segments, nearby eggs).

### Blocks 2–7 — 6 Residual Blocks (Shared Trunk)
- **Input:** `(B, 64, 8, 8)` → **Output:** `(B, 64, 8, 8)` (each block)
- **Inside each block:**
  1. `skip = x`
  2. `Conv2d(64 → 64, k=3×3, s=1, p=1, bias=False)` → `BatchNorm2d(64)` → `ReLU`
  3. `Conv2d(64 → 64, k=3×3, s=1, p=1, bias=False)` → `BatchNorm2d(64)`
  4. `out = ReLU(out + skip)`
- **Purpose:** Each `3×3` layer widens every cell's view by 1 ring. Across 1 stem + 6 ResBlocks (13 `3×3` convs total), every cell sees the entire `8×8` board, enabling pathfinding, dead-end / trap avoidance, tail-chasing geometry, and big-egg vs small-egg trade-offs. Skip connections prevent vanishing gradients.

### Head A — Policy Head (`p = P(a | s)`)
- **Input:** `(B, 64, 8, 8)`
- **Layers:** `Conv2d(64 → 2, k=1×1, s=1, p=0, bias=False)` → `BatchNorm2d(2)` → `ReLU` → `Flatten` `(B, 128)` → `Linear(128 → 3)` → `(B, 3)` logits (`Softmax` for probabilities)
- **Output:** `(B, 3)` → `[P(Straight), P(Right), P(Left)]`
- **Purpose:** Fast move intuition trained to imitate the MCTS search policy `π`.

### Head B — Value Head (`v(s)`)
- **Input:** `(B, 64, 8, 8)`
- **Layers:** `Conv2d(64 → 1, k=1×1, s=1, p=0, bias=False)` → `BatchNorm2d(1)` → `ReLU` → `Flatten` `(B, 64)` → `Linear(64 → 64)` → `ReLU` → `Linear(64 → 1)`
- **Output:** `(B, 1)` unconstrained scalar `v(s)` (linear, no `tanh`, because Snake scores are unbounded)
- **Purpose:** Predicts expected discounted future reward `G_t = r_t + γ r_{t+1} + γ^2 r_{t+2} + ...` (`γ = 0.99`).

---

## 3. Monte Carlo Tree Search (3-Branch Single-Player PUCT)

Every node represents a board state `s` and has **3 outgoing edges**: `a ∈ {0: Straight, 1: Right, 2: Left}`.

### Per-Edge Statistics `(s, a)`
- `N(s, a)`: visit count
- `W(s, a)`: sum of backed-up discounted returns
- `Q(s, a) = W(s, a) / N(s, a)`: mean expected value (`0` if unvisited)
- `P(s, a)`: prior probability from the neural network policy head
- `R(s, a)`: immediate step reward when transitioning `s --a--> s'`

### Exploration Formula (PUCT with Min-Max Q Normalization)
During tree traversal, pick the branch maximizing:

$$\text{score}(s, a) = \tilde{Q}(s, a) + c_{\text{puct}} \cdot P(s, a) \cdot \frac{\sqrt{\sum_b N(s, b)}}{1 + N(s, a)}$$

- `c_puct = 1.5` controls exploration vs exploitation.
- $\tilde{Q}(s, a) = \frac{Q(s, a) - Q_{\min}}{Q_{\max} - Q_{\min}}$ rescales Q-values inside the current tree to `[0, 1]` so exploration stays balanced whether Snake scores are `2` or `80`.
- At the root during self-play, add Dirichlet noise `P_root(a) = (1 - ε) P(a) + ε η_a` (`ε = 0.25, α = 0.5`) to encourage opening diversity.

### Simulation Loop (`K = 50` simulations per real move)
1. **Select:** Walk down from root picking `argmax score(s, a)` until hitting an unexpanded leaf or terminal state.
2. **Expand & Evaluate:**
   - If terminal (`terminated` or `truncated`), leaf value `v = 0.0` (the terminal reward is already stored on the edge `R(s, a)`).
   - Otherwise, run `SaperaNet(obs)` → `(p, v)` and initialize the leaf's 3 edges with priors `P(s, a) = p[a]`.
3. **Backup:** Walk back up the path to the root accumulating discounted returns:
   `G ← R(s, a) + γ · G` (starting from `G = v`), updating `N(s, a) += 1`, `W(s, a) += G`, `Q(s, a) = W / N`.
4. **Stochastic Egg Safety:** MCTS clones use a separate RNG seed from the real game so search cannot peek at future egg spawns, and the tree resets whenever an egg is eaten in the real game.

---

## 4. The Two Policies & Training Loop

1. **Neural Network Policy `p` (fast intuition):** Output of the Policy Head (`3` probabilities). Used as `P(s, a)` inside MCTS to prioritize promising branches.
2. **MCTS Search Policy `π` (lookahead decision):** Computed from root visit counts after `K` simulations:
   $$\pi(a \mid s) = \frac{N(s, a)^{1/\tau}}{\sum_b N(s, b)^{1/\tau}}$$
   - Self-play opening moves: `τ = 1.0` (sample proportionally to visits).
   - Later moves & evaluation: `τ → 0` (pick `argmax N(s, a)`).

### Training Targets & Loss
After each episode finishes, compute exact discounted returns backward: `z_t = r_t + γ z_{t+1}`, store `(obs_t, π_t, z_t)` in the replay buffer, apply random D4 rotations/flips (`transform_grid` + `transform_policy(..., "relative")`), and minimize:

$$\mathcal{L} = \underbrace{(z - v)^2}_{\text{Value MSE}} \underbrace{- \sum_{a=0}^{2} \pi_a \log p_a}_{\text{Policy Cross-Entropy}} + c \|\theta\|^2$$

---

## 5. Planned Files in `colab/v1/`

- `DESIGN.md` — this blueprint
- `encoder.py` — `(3, 8, 8)` observation encoder + D4 augmentation wrapper
- `model.py` — `SaperaNet` PyTorch implementation
- `mcts.py` — batched 3-branch PUCT MCTS
- `replay.py` — circular replay buffer with D4 symmetry sampling
- `train.py` — Colab self-play + training + evaluation + checkpoint sync script
