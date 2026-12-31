"""Interactive playable Snake game with bug-free 2-slot input buffering.

Run via:
    python -m sapera.play
    sapera-play --width 12 --height 12 --fps 10
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import deque
from typing import Literal

from sapera.core import SnakeGame
from sapera.render import PygameRenderer
from sapera.types import Direction, GameConfig

UIMode = Literal["auto", "tui", "web", "pygame"]


def has_gui_display() -> bool:
    """Return True if a desktop display server appears available."""
    if sys.platform in ("darwin", "win32"):
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def resolve_ui_mode(requested: UIMode) -> Literal["tui", "web", "pygame"]:
    if requested != "auto":
        return requested
    if has_gui_display():
        return "pygame"
    if sys.stdin.isatty():
        return "tui"
    return "web"


class InputBuffer:
    """Two-slot directional input queue preventing rapid-keypress self-collisions.

    Classic Snake bug: moving RIGHT and quickly tapping UP then LEFT within a
    single game tick causes naive implementations to overwrite UP with LEFT and
    collide into the snake's own neck. This queue validates every keypress against
    the *last queued direction* (or current heading if empty), dropping duplicates
    and 180-degree reversals while preserving crisp two-turn combos.
    """

    def __init__(self, max_len: int = 2) -> None:
        if max_len < 1:
            raise ValueError("max_len must be >= 1")
        self._max_len = max_len
        self._queue: deque[Direction] = deque()

    def clear(self) -> None:
        self._queue.clear()

    def push(self, requested: Direction, current_heading: Direction, snake_length: int) -> bool:
        """Queue ``requested`` if valid relative to the latest reference heading."""
        if len(self._queue) >= self._max_len:
            return False
        ref = self._queue[-1] if self._queue else current_heading
        if requested == ref:
            return False
        if snake_length > 1 and requested == ref.opposite:
            return False
        self._queue.append(requested)
        return True

    def pop_action(self, current_heading: Direction, snake_length: int = 3) -> Direction:
        """Consume the next valid queued direction, or continue along ``current_heading``."""
        while self._queue:
            nxt = self._queue.popleft()
            if snake_length > 1 and nxt == current_heading.opposite:
                continue
            return nxt
        return current_heading

    def __len__(self) -> int:
        return len(self._queue)


def run_interactive(
    *,
    width: int = 12,
    height: int = 12,
    fps: float = 10.0,
    cell_size: int = 38,
    seed: int | None = None,
    symmetry: int = 0,
    starvation_limit: bool = False,
) -> None:
    """Launch the interactive Pygame Snake window."""
    if not has_gui_display() and os.environ.get("SDL_VIDEODRIVER") is None:
        raise RuntimeError(
            "No X11/Wayland display detected (DISPLAY and WAYLAND_DISPLAY are unset). "
            "Use `--ui tui` to play right in your terminal or `--ui web` to play in a browser."
        )
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    import pygame

    config = GameConfig(
        width=width,
        height=height,
        initial_length=min(3, width),
        symmetry=symmetry,
        action_mode="absolute",
        reverse_action_policy="ignore",
        max_steps_without_food="auto" if starvation_limit else None,
    )
    game = SnakeGame(config=config, seed=seed)
    renderer = PygameRenderer(width, height, cell_size=cell_size)
    buf = InputBuffer(max_len=2)

    key_to_dir = {
        pygame.K_UP: Direction.UP,
        pygame.K_w: Direction.UP,
        pygame.K_RIGHT: Direction.RIGHT,
        pygame.K_d: Direction.RIGHT,
        pygame.K_DOWN: Direction.DOWN,
        pygame.K_s: Direction.DOWN,
        pygame.K_LEFT: Direction.LEFT,
        pygame.K_a: Direction.LEFT,
    }

    best_score = 0
    paused = False
    running = True
    current_fps = max(2.0, min(60.0, fps))
    step_interval_ms = 1000.0 / current_fps
    accumulator_ms = 0.0
    last_ticks = pygame.time.get_ticks()

    try:
        while running:
            now = pygame.time.get_ticks()
            dt = now - last_ticks
            last_ticks = now

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_ESCAPE, pygame.K_q):
                        running = False
                    elif event.key == pygame.K_SPACE and not game.done:
                        paused = not paused
                    elif event.key == pygame.K_r:
                        game.reset()
                        buf.clear()
                        paused = False
                        accumulator_ms = 0.0
                    elif event.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                        current_fps = min(60.0, current_fps + 2.0)
                        step_interval_ms = 1000.0 / current_fps
                    elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                        current_fps = max(2.0, current_fps - 2.0)
                        step_interval_ms = 1000.0 / current_fps
                    elif event.key in key_to_dir and not paused and not game.done:
                        buf.push(key_to_dir[event.key], game.direction, game.length)

            if not paused and not game.done:
                accumulator_ms += dt
                # Cap catch-up to one tick per frame for crisp visual feedback
                if accumulator_ms >= step_interval_ms:
                    accumulator_ms %= step_interval_ms
                    action = buf.pop_action(game.direction, game.length)
                    result = game.step(int(action))
                    if result.score > best_score:
                        best_score = result.score

            renderer.draw(
                game,
                best_score=best_score,
                fps=current_fps,
                paused=paused,
                pump_events=False,
            )
            renderer.tick(60.0)
    finally:
        renderer.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Play Sapera Snake interactively.")
    parser.add_argument(
        "--ui",
        choices=("auto", "tui", "web", "pygame"),
        default="auto",
        help="UI backend (default: auto — uses pygame with display, else terminal TUI)",
    )
    parser.add_argument("--width", type=int, default=12, help="Board width (default: 12)")
    parser.add_argument("--height", type=int, default=12, help="Board height (default: 12)")
    parser.add_argument("--fps", type=float, default=10.0, help="Initial snake speed in ticks/sec")
    parser.add_argument("--cell-size", type=int, default=38, help="Cell size in pixels (pygame/web)")
    parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed")
    parser.add_argument(
        "--symmetry",
        type=int,
        default=0,
        choices=range(8),
        help="D4 board symmetry 0..7 (0=id, 1=rot90, 2=rot180, 3=rot270, 4=flipH, 6=flipV)",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host for --ui web")
    parser.add_argument("--port", type=int, default=8765, help="Bind port for --ui web")
    parser.add_argument(
        "--starvation-limit",
        action="store_true",
        help="Enable RL starvation step limit during human play",
    )
    args = parser.parse_args(argv)

    mode = resolve_ui_mode(args.ui)
    if mode == "tui":
        from sapera.tui import run_tui

        run_tui(
            width=args.width,
            height=args.height,
            fps=args.fps,
            seed=args.seed,
            symmetry=args.symmetry,
            starvation_limit=args.starvation_limit,
        )
    elif mode == "web":
        from sapera.web import run_web

        run_web(
            width=args.width,
            height=args.height,
            fps=args.fps,
            cell_size=args.cell_size,
            seed=args.seed,
            symmetry=args.symmetry,
            starvation_limit=args.starvation_limit,
            host=args.host,
            port=args.port,
        )
    else:
        run_interactive(
            width=args.width,
            height=args.height,
            fps=args.fps,
            cell_size=args.cell_size,
            seed=args.seed,
            symmetry=args.symmetry,
            starvation_limit=args.starvation_limit,
        )


if __name__ == "__main__":
    main()
