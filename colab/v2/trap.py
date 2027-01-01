"""Exact sealed-pocket ("no escaping square") trap detector for Sapera v2 training.

Used ONLY during v2 training (self-play rewards and training-time MCTS) to teach
SaperaNet to recognize and avoid sealing its head into an inescapable pocket.
Evaluation always runs with this disabled on unmodified Sapera rules.

Mathematical rule:
  Let R be the set of empty cells reachable from the head via 4-neighbor BFS,
  and E_total = game.empty_count be the total number of empty cells on the board.
  Every body segment at index idx (1 <= idx <= L - 1, head is 0) will vacate in
  exact time ttv = (L - idx) + pending_growth ticks (tail has ttv = 1 when not
  growing). Let min_ttv be the smallest ttv among all body segments directly
  adjacent to {head} U R (excluding neck when L == 2).

  The head is trapped with NO escaping square iff:
    - Board is not already done and E_total > 0, AND
    - Board is split (|R| < E_total), AND
    - If |R| == 0: cannot step directly onto a vacating tail
                   (i.e. NOT (L > 2 and pending_growth == 0 and tail adjacent to head))
    - If |R| > 0:  min_ttv > |R|
                   (no boundary body segment opens before the pocket runs out of room)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from sapera.core import SnakeGame


@dataclass(frozen=True, slots=True)
class PocketAnalysis:
    """Detailed pocket connectivity analysis from the snake's head."""

    reachable_empty: int
    total_empty: int
    is_split: bool
    tail_adjacent: bool
    min_boundary_ttv: int
    trapped: bool


def analyze_pocket(game: SnakeGame) -> PocketAnalysis:
    """Compute reachable empty pocket size, fastest opening wall, and trap status."""
    total_empty = game.empty_count
    if game.done or total_empty == 0:
        return PocketAnalysis(
            reachable_empty=total_empty,
            total_empty=total_empty,
            is_split=False,
            tail_adjacent=True,
            min_boundary_ttv=0,
            trapped=False,
        )

    w = game.width
    h = game.height
    area = game.area
    snake = game._snake  # deque[int], head -> tail (read-only)
    length = len(snake)
    pending = game.pending_growth
    c2e = game._cell_to_empty

    # Map occupied flat cell -> time-to-vacate (head = 0 sentinel to skip)
    # Using a lightweight list sized to area (64 ints on 8x8) is faster than dict
    ttv_grid = [0] * area
    for idx, cell in enumerate(snake):
        if idx > 0:
            ttv_grid[cell] = (length - idx) + pending

    head = snake[0]
    tail = snake[-1]

    visited = bytearray(area)
    visited[head] = 1
    queue: deque[int] = deque((head,))

    reachable = 0
    min_ttv = 1_000_000
    tail_adj_head = False
    tail_adj_region = False

    while queue:
        cell = queue.popleft()
        r = cell // w
        c = cell - r * w

        # Check 4 orthogonal neighbors
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if nr < 0 or nr >= h or nc < 0 or nc >= w:
                continue
            nb = nr * w + nc
            if c2e[nb] != -1:
                if not visited[nb]:
                    visited[nb] = 1
                    reachable += 1
                    queue.append(nb)
            else:
                ttv = ttv_grid[nb]
                if ttv > 0:
                    if nb == tail:
                        tail_adj_region = True
                        if cell == head:
                            tail_adj_head = True
                    # For length == 2, stepping into neck/tail is illegal
                    if not (length == 2 and nb == tail):
                        if ttv < min_ttv:
                            min_ttv = ttv

    is_split = reachable < total_empty
    if not is_split:
        trapped = False
    elif reachable == 0:
        can_enter_vacating_tail = (
            length > 2 and pending == 0 and tail_adj_head
        )
        trapped = not can_enter_vacating_tail
    else:
        trapped = min_ttv > reachable

    return PocketAnalysis(
        reachable_empty=reachable,
        total_empty=total_empty,
        is_split=is_split,
        tail_adjacent=tail_adj_region,
        min_boundary_ttv=min_ttv if min_ttv < 1_000_000 else 0,
        trapped=trapped,
    )


def is_trapped_no_escape(game: SnakeGame) -> bool:
    """Fast boolean check: True iff head is sealed into a pocket with no escaping square."""
    return analyze_pocket(game).trapped
