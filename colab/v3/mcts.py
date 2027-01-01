"""v3 Trap-Harvesting 3-Branch PUCT MCTS.

Identical to v2's ``TrapAwareBatchedMCTS`` with one surgical addition during training:
whenever MCTS explores a child branch that lands in a sealed no-escape pocket
(``is_trapped_no_escape(sim_game) == True``), it harvests ``(encode_v1(sim_game),
trap_value_target)`` directly into ``trap_buffer`` so SaperaNet's Value Head sees
thousands of real negative trap states per iteration!

During evaluation (``use_trap_penalty=False``), zero trap checks or harvesting occur.
"""

from __future__ import annotations

from typing import Sequence

from colab.v1.encoder import encode_v1
from colab.v1.mcts import EvalFn
from colab.v2.mcts import TrapAwareBatchedMCTS, V2MCTSNode, V2MCTSTree
from colab.v2.trap import is_trapped_no_escape
from colab.v3.trap_buffer import TrapValueBuffer


class V3TrapHarvestingMCTS(TrapAwareBatchedMCTS):
    """Batched 3-branch PUCT MCTS that harvests rejected trap child states for the Value Head."""

    def __init__(
        self,
        eval_fn: EvalFn,
        *,
        trap_buffer: TrapValueBuffer | None = None,
        trap_value_target: float = -8.0,
        trap_harvest_prob: float = 0.25,
        c_puct: float = 1.5,
        gamma: float = 0.99,
        max_depth: int = 32,
        dirichlet_alpha: float = 0.5,
        dirichlet_epsilon: float = 0.25,
        use_d4_eval: bool = True,
        use_trap_penalty: bool = True,
        trap_penalty: float = -10.0,
        seed: int = 0,
    ) -> None:
        super().__init__(
            eval_fn,
            c_puct=c_puct,
            gamma=gamma,
            max_depth=max_depth,
            dirichlet_alpha=dirichlet_alpha,
            dirichlet_epsilon=dirichlet_epsilon,
            use_d4_eval=use_d4_eval,
            use_trap_penalty=use_trap_penalty,
            trap_penalty=trap_penalty,
            seed=seed,
        )
        self.trap_buffer = trap_buffer
        self.trap_value_target = float(trap_value_target)
        self.trap_harvest_prob = float(trap_harvest_prob)
        self.harvested_this_call: int = 0

    def run_simulations(
        self,
        trees: Sequence[V2MCTSTree],
        num_sims: int,
        *,
        add_noise: bool = True,
    ) -> None:
        if not trees:
            return

        unexpanded_roots = [t for t in trees if t.root.children is None and not t.root.done]
        if unexpanded_roots:
            probs, _ = self._evaluate_games([t.root.game for t in unexpanded_roots])
            for t, p in zip(unexpanded_roots, probs):
                t.root.expand(p)

        if add_noise:
            for t in trees:
                t.apply_dirichlet_noise(
                    self.rng, self.dirichlet_alpha, self.dirichlet_epsilon
                )
        else:
            for t in trees:
                t.clear_dirichlet_noise()

        for _ in range(num_sims):
            pending_trees: list[V2MCTSTree] = []
            pending_nodes: list[V2MCTSNode] = []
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

                if node.game is None:
                    assert node.parent is not None and node.parent.game is not None
                    sim_game = node.parent.game.clone(seed=self._next_seed())
                    res = sim_game.step(node.parent_action)
                    node.game = sim_game
                    rew = float(res.reward)
                    node.done = bool(res.done)

                    if self.use_trap_penalty and not node.done:
                        child_trapped = is_trapped_no_escape(sim_game)
                        node.is_trapped = child_trapped
                        if child_trapped:
                            if not node.parent.is_trapped:
                                rew += self.trap_penalty
                            # Harvest rejected trapped child board straight into Value Head buffer!
                            if (
                                self.trap_buffer is not None
                                and float(self.rng.random()) < self.trap_harvest_prob
                            ):
                                self.trap_buffer.add(
                                    encode_v1(sim_game),
                                    self.trap_value_target,
                                )
                                self.harvested_this_call += 1
                    else:
                        node.is_trapped = False

                    node.reward = rew

                if node.done:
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
