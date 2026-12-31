"""Batched 3-branch single-player PUCT MCTS for Sapera AlphaZero v1.

Key properties:
  - 3 branches per node (0 = Straight, 1 = Turn Right, 2 = Turn Left)
  - Lazy game cloning/stepping (only clones when a child branch is actually visited)
  - Separate MCTS PRNG seed on clones so search can never peek at real future egg spawns
  - MuZero-style min-max Q normalization so exploration stays balanced across any score scale
  - Discounted backup: G <- R(s, a) + gamma * G (single-player, no sign flip)
  - Batched GPU neural-network leaf evaluation across N parallel games
  - Optional random D4 symmetry evaluation at leaves
"""

from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np

from colab.v1.encoder import encode_batch
from sapera.core import SnakeGame
from sapera.symmetry import Symmetry, transform_grid, transform_policy

EvalFn = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


class MCTSNode:
    """Single node in the 3-branch MCTS tree."""

    __slots__ = (
        "parent",
        "parent_action",
        "raw_prior",
        "prior",
        "reward",
        "done",
        "game",
        "visits",
        "value_sum",
        "children",
    )

    def __init__(
        self,
        *,
        parent: MCTSNode | None = None,
        parent_action: int = -1,
        prior: float = 0.0,
        game: SnakeGame | None = None,
        reward: float = 0.0,
        done: bool = False,
    ) -> None:
        self.parent = parent
        self.parent_action = parent_action
        self.raw_prior = float(prior)
        self.prior = float(prior)
        self.reward = float(reward)
        self.done = bool(done)
        self.game = game
        self.visits: int = 0
        self.value_sum: float = 0.0
        self.children: list[MCTSNode] | None = None

    @property
    def q(self) -> float:
        return self.value_sum / self.visits if self.visits > 0 else 0.0

    def expand(self, priors: np.ndarray) -> None:
        """Create 3 lightweight child placeholders (Straight, Right, Left)."""
        self.children = [
            MCTSNode(parent=self, parent_action=a, prior=float(priors[a]))
            for a in range(3)
        ]


class MCTSTree:
    """Search tree rooted at a single game's current board state."""

    __slots__ = ("root", "min_q", "max_q")

    def __init__(self, root_game: SnakeGame) -> None:
        self.root = MCTSNode(game=root_game, done=root_game.done)
        self.min_q: float = float("inf")
        self.max_q: float = float("-inf")

    def update_minmax(self, q_val: float) -> None:
        if q_val < self.min_q:
            self.min_q = q_val
        if q_val > self.max_q:
            self.max_q = q_val

    def normalize_q(self, q_val: float) -> float:
        if self.max_q > self.min_q + 1e-6:
            return (q_val - self.min_q) / (self.max_q - self.min_q)
        return 0.0

    def recompute_minmax(self) -> None:
        """Re-scan surviving subtree min/max Q after advancing the root."""
        self.min_q = float("inf")
        self.max_q = float("-inf")
        stack = [self.root]
        while stack:
            node = stack.pop()
            if node.children is None:
                continue
            for c in node.children:
                if c.visits > 0:
                    self.update_minmax(c.q)
                if c.children is not None:
                    stack.append(c)

    def apply_dirichlet_noise(
        self,
        rng: np.random.Generator,
        alpha: float,
        epsilon: float,
    ) -> None:
        """Mix Dirichlet exploration noise into the 3 root priors (using clean raw_prior)."""
        if self.root.children is None:
            return
        noise = rng.dirichlet(np.full(3, alpha, dtype=np.float64))
        for a, child in enumerate(self.root.children):
            child.prior = (1.0 - epsilon) * child.raw_prior + epsilon * float(noise[a])

    def clear_dirichlet_noise(self) -> None:
        if self.root.children is None:
            return
        for child in self.root.children:
            child.prior = child.raw_prior

    def select_child(self, node: MCTSNode, c_puct: float) -> MCTSNode:
        """Select one of the 3 children maximizing normalized PUCT score."""
        assert node.children is not None
        total_visits = (
            node.children[0].visits
            + node.children[1].visits
            + node.children[2].visits
        )
        sqrt_total = math.sqrt(total_visits) if total_visits > 0 else 1.0

        best_score = float("-inf")
        best_child = node.children[0]
        for child in node.children:
            q_norm = self.normalize_q(child.q) if child.visits > 0 else 0.0
            u = c_puct * child.prior * sqrt_total / (1.0 + child.visits)
            score = q_norm + u
            if score > best_score:
                best_score = score
                best_child = child
        return best_child

    def backup(self, leaf: MCTSNode, leaf_value: float, gamma: float) -> None:
        """Propagate discounted returns G <- R(s, a) + gamma * G up to the root."""
        g = float(leaf_value)
        node: MCTSNode | None = leaf
        while node is not None and node.parent is not None:
            g = node.reward + gamma * g
            node.visits += 1
            node.value_sum += g
            self.update_minmax(node.q)
            node = node.parent
        self.root.visits += 1

    def visit_counts(self) -> np.ndarray:
        if self.root.children is None:
            return np.zeros(3, dtype=np.int32)
        return np.array([c.visits for c in self.root.children], dtype=np.int32)

    def search_policy(self, temperature: float, rng: np.random.Generator) -> np.ndarray:
        """Convert root visit counts into MCTS policy ``pi`` of shape ``(3,)``."""
        counts = self.visit_counts().astype(np.float64)
        total = counts.sum()
        if total <= 0.0:
            return np.full(3, 1.0 / 3.0, dtype=np.float32)

        if temperature <= 1e-3:
            max_v = counts.max()
            best = np.flatnonzero(counts == max_v)
            chosen = int(best[0]) if best.size == 1 else int(rng.choice(best))
            pi = np.zeros(3, dtype=np.float32)
            pi[chosen] = 1.0
            return pi

        # Numerically stable exponentiation
        scaled = (counts / counts.max()) ** (1.0 / temperature)
        pi = scaled / scaled.sum()
        return pi.astype(np.float32)

    def advance_or_reset(
        self,
        action: int,
        real_game: SnakeGame,
        *,
        ate_any_egg: bool,
        new_mcts_seed: int,
    ) -> None:
        """Reuse matching subtree on deterministic steps; reset cleanly on egg spawns."""
        if (
            not ate_any_egg
            and not real_game.done
            and self.root.children is not None
        ):
            child = self.root.children[action]
            if (
                child.game is not None
                and not child.done
                and child.game.snake_cells == real_game.snake_cells
                and child.game.food_cell == real_game.food_cell
                and child.game.big_egg == real_game.big_egg
                and child.game.big_egg_timer == real_game.big_egg_timer
            ):
                child.parent = None
                child.parent_action = -1
                child.reward = 0.0
                # Re-seed surviving root's clone so future egg spawns stay isolated
                child.game = real_game.clone(seed=new_mcts_seed)
                self.root = child
                self.clear_dirichlet_noise()
                self.recompute_minmax()
                return

        self.root = MCTSNode(game=real_game.clone(seed=new_mcts_seed), done=real_game.done)
        self.min_q = float("inf")
        self.max_q = float("-inf")


class BatchedMCTS:
    """Runs synchronized PUCT MCTS waves across a batch of parallel Snake games."""

    def __init__(
        self,
        eval_fn: EvalFn,
        *,
        c_puct: float = 1.5,
        gamma: float = 0.99,
        max_depth: int = 32,
        dirichlet_alpha: float = 0.5,
        dirichlet_epsilon: float = 0.25,
        use_d4_eval: bool = True,
        seed: int = 0,
    ) -> None:
        self.eval_fn = eval_fn
        self.c_puct = c_puct
        self.gamma = gamma
        self.max_depth = max_depth
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_epsilon = dirichlet_epsilon
        self.use_d4_eval = use_d4_eval
        self.rng = np.random.default_rng(seed)

    def _next_seed(self) -> int:
        return int(self.rng.integers(1, 2**62))

    def _evaluate_games(self, games: Sequence[SnakeGame]) -> tuple[np.ndarray, np.ndarray]:
        """Batch-encode games and evaluate through ``eval_fn`` (with optional D4 leaf symmetry)."""
        obs = encode_batch(games)
        if not self.use_d4_eval:
            return self.eval_fn(obs)

        n = obs.shape[0]
        syms = self.rng.integers(0, 8, size=n)
        t_obs = np.empty_like(obs)
        for s_val in range(8):
            idx = np.flatnonzero(syms == s_val)
            if idx.size > 0:
                t_obs[idx] = transform_grid(obs[idx], Symmetry(s_val))

        probs, values = self.eval_fn(t_obs)
        probs = np.asarray(probs, dtype=np.float32)
        values = np.asarray(values, dtype=np.float32)

        # Invert policy symmetry back to the original orientation (values are D4-invariant)
        out_probs = probs.copy()
        for s_val in range(4, 8):  # Only reflections swap Right (1) <-> Left (2)
            idx = np.flatnonzero(syms == s_val)
            if idx.size > 0:
                out_probs[idx] = transform_policy(
                    probs[idx], Symmetry(s_val).inverse, action_mode="relative"
                )
        return out_probs, values

    def create_trees(self, real_games: Sequence[SnakeGame]) -> list[MCTSTree]:
        """Create fresh MCTS trees using isolated MCTS-only RNG seeds."""
        return [MCTSTree(g.clone(seed=self._next_seed())) for g in real_games]

    def run_simulations(
        self,
        trees: Sequence[MCTSTree],
        num_sims: int,
        *,
        add_noise: bool = True,
    ) -> None:
        """Run ``num_sims`` batched PUCT simulations on every tree in ``trees``."""
        if not trees:
            return

        # 1. Expand any unexpanded roots in a single batched NN call
        unexpanded_roots = [t for t in trees if t.root.children is None and not t.root.done]
        if unexpanded_roots:
            probs, _ = self._evaluate_games([t.root.game for t in unexpanded_roots])
            for t, p in zip(unexpanded_roots, probs):
                t.root.expand(p)

        # 2. Apply fresh Dirichlet noise at roots for self-play exploration
        if add_noise:
            for t in trees:
                t.apply_dirichlet_noise(
                    self.rng, self.dirichlet_alpha, self.dirichlet_epsilon
                )
        else:
            for t in trees:
                t.clear_dirichlet_noise()

        # 3. Run `num_sims` synchronized simulation waves
        for _ in range(num_sims):
            pending_trees: list[MCTSTree] = []
            pending_nodes: list[MCTSNode] = []
            pending_expand: list[bool] = []

            for tree in trees:
                if tree.root.done or tree.root.children is None:
                    continue

                node = tree.root
                depth = 0
                while (
                    node.children is not None
                    and not node.done
                    and depth < self.max_depth
                ):
                    node = tree.select_child(node, self.c_puct)
                    depth += 1

                # Lazy clone + step on first visit to this branch
                if node.game is None:
                    assert node.parent is not None and node.parent.game is not None
                    sim_game = node.parent.game.clone(seed=self._next_seed())
                    res = sim_game.step(node.parent_action)
                    node.game = sim_game
                    node.reward = float(res.reward)
                    node.done = bool(res.done)

                if node.done:
                    # Terminal leaf: immediate reward is on node.reward, future value is 0
                    tree.backup(node, 0.0, self.gamma)
                else:
                    pending_trees.append(tree)
                    pending_nodes.append(node)
                    pending_expand.append(depth < self.max_depth)

            if pending_nodes:
                probs_b, vals_b = self._evaluate_games([n.game for n in pending_nodes])
                for tree, node, should_expand, p, v in zip(
                    pending_trees, pending_nodes, pending_expand, probs_b, vals_b
                ):
                    if should_expand and node.children is None:
                        node.expand(p)
                    tree.backup(node, float(v), self.gamma)

    def advance_tree(
        self,
        tree: MCTSTree,
        action: int,
        real_game: SnakeGame,
        *,
        ate_any_egg: bool,
    ) -> None:
        """Advance or reset a single tree after stepping the real game."""
        tree.advance_or_reset(
            action,
            real_game,
            ate_any_egg=ate_any_egg,
            new_mcts_seed=self._next_seed(),
        )
