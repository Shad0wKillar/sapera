"""Dihedral (D4) board symmetries: rotations, mirrors, coordinate/action/grid transforms.

Supports all 8 D4 symmetries on square boards (and the 4 shape-preserving
symmetries IDENTITY, ROT180, FLIP_H, FLIP_V on rectangular boards).
"""

from __future__ import annotations

from enum import IntEnum

import numpy as np

from sapera.types import ActionMode, Direction


class Symmetry(IntEnum):
    """Elements of the D4 dihedral group acting on an ``(H, W)`` board."""

    IDENTITY = 0
    ROT90 = 1          # 90 degrees clockwise
    ROT180 = 2         # 180 degrees
    ROT270 = 3         # 270 degrees clockwise (90 degrees CCW)
    FLIP_H = 4         # horizontal mirror (left <-> right)
    FLIP_H_ROT90 = 5   # flip horizontal, then rotate 90 deg CW (anti-diagonal mirror)
    FLIP_V = 6         # vertical mirror (top <-> bottom)
    FLIP_H_ROT270 = 7  # flip horizontal, then rotate 270 deg CW (main-diagonal transpose)

    @property
    def is_reflection(self) -> bool:
        return self.value >= 4

    @property
    def swaps_axes(self) -> bool:
        return self.value in (1, 3, 5, 7)

    @property
    def inverse(self) -> Symmetry:
        return Symmetry(_INVERSE_MAP[self.value])


_INVERSE_MAP: tuple[int, ...] = (0, 3, 2, 1, 4, 5, 6, 7)

# Direction mapping: new_dir = _DIR_MAPS[sym][old_dir] (0=UP, 1=RIGHT, 2=DOWN, 3=LEFT)
_DIR_MAPS: tuple[tuple[int, int, int, int], ...] = (
    (0, 1, 2, 3),  # IDENTITY
    (1, 2, 3, 0),  # ROT90
    (2, 3, 0, 1),  # ROT180
    (3, 0, 1, 2),  # ROT270
    (0, 3, 2, 1),  # FLIP_H
    (1, 0, 3, 2),  # FLIP_H_ROT90
    (2, 1, 0, 3),  # FLIP_V
    (3, 2, 1, 0),  # FLIP_H_ROT270
)


def compose_symmetry(outer: Symmetry, inner: Symmetry) -> Symmetry:
    """Return ``s`` such that ``T_s(x) == T_outer(T_inner(x))`` for all coordinates."""
    # Evaluate on two asymmetric test points on a 4x4 board to uniquely identify D4 element
    p1 = transform_coord(*transform_coord(0, 1, 4, 4, inner), 4, 4, outer)
    p2 = transform_coord(*transform_coord(1, 3, 4, 4, inner), 4, 4, outer)
    for cand in Symmetry:
        if (
            transform_coord(0, 1, 4, 4, cand) == p1
            and transform_coord(1, 3, 4, 4, cand) == p2
        ):
            return cand
    raise AssertionError("Unreachable D4 composition")


def valid_symmetries_for_shape(height: int, width: int) -> tuple[Symmetry, ...]:
    """Return all shape-preserving symmetries for a board of size ``(height, width)``."""
    if height == width:
        return tuple(Symmetry)
    return (Symmetry.IDENTITY, Symmetry.ROT180, Symmetry.FLIP_H, Symmetry.FLIP_V)


def validate_symmetry_for_shape(symmetry: Symmetry, height: int, width: int) -> None:
    """Raise ValueError if ``symmetry`` does not preserve ``(height, width)``."""
    sym = Symmetry(symmetry)
    if sym.swaps_axes and height != width:
        raise ValueError(
            f"Symmetry {sym.name} swaps axes and requires a square board, "
            f"got {height}x{width}. Valid symmetries: IDENTITY, ROT180, FLIP_H, FLIP_V."
        )


def transform_coord(
    row: int, col: int, height: int, width: int, symmetry: Symmetry
) -> tuple[int, int]:
    """Map ``(row, col)`` on an ``(H, W)`` board under ``symmetry``."""
    s = int(symmetry)
    if s == 0:
        return row, col
    if s == 1:  # ROT90 CW
        return col, height - 1 - row
    if s == 2:  # ROT180
        return height - 1 - row, width - 1 - col
    if s == 3:  # ROT270 CW
        return width - 1 - col, row
    if s == 4:  # FLIP_H
        return row, width - 1 - col
    if s == 5:  # FLIP_H then ROT90
        return width - 1 - col, height - 1 - row
    if s == 6:  # FLIP_V
        return height - 1 - row, col
    if s == 7:  # FLIP_H then ROT270 (transpose)
        return col, row
    raise ValueError(f"Invalid symmetry: {symmetry!r}")


def transform_cell(cell: int, height: int, width: int, symmetry: Symmetry) -> int:
    """Map flat cell index ``row * width + col`` under a shape-preserving ``symmetry``."""
    validate_symmetry_for_shape(symmetry, height, width)
    r, c = divmod(cell, width)
    nr, nc = transform_coord(r, c, height, width, symmetry)
    return nr * width + nc


def transform_box_2x2(
    top_row: int, left_col: int, height: int, width: int, symmetry: Symmetry
) -> tuple[int, int]:
    """Map the top-left corner of a 2x2 square under ``symmetry`` to its new top-left corner."""
    corners = (
        transform_coord(top_row, left_col, height, width, symmetry),
        transform_coord(top_row, left_col + 1, height, width, symmetry),
        transform_coord(top_row + 1, left_col, height, width, symmetry),
        transform_coord(top_row + 1, left_col + 1, height, width, symmetry),
    )
    return min(r for r, _ in corners), min(c for _, c in corners)


def transform_direction(direction: Direction, symmetry: Symmetry) -> Direction:
    """Transform a cardinal ``Direction`` under ``symmetry``."""
    return Direction(_DIR_MAPS[int(symmetry)][int(direction)])


def transform_action(
    action: int, symmetry: Symmetry, action_mode: ActionMode = "absolute"
) -> int:
    """Transform an integer action under ``symmetry``."""
    sym = Symmetry(symmetry)
    act = int(action)
    if action_mode == "absolute":
        return _DIR_MAPS[int(sym)][act]
    # Relative mode: rotations preserve (0=straight, 1=right, 2=left);
    # reflections swap right (1) <-> left (2).
    if sym.is_reflection:
        if act == 1:
            return 2
        if act == 2:
            return 1
    return act


def transform_policy(
    policy: np.ndarray, symmetry: Symmetry, action_mode: ActionMode = "absolute"
) -> np.ndarray:
    """Permute a policy probability/logit vector of shape ``(A,)`` or ``(N, A)`` under ``symmetry``."""
    sym = Symmetry(symmetry)
    arr = np.asarray(policy)
    if action_mode == "absolute":
        # new_policy[new_a] = old_policy[old_a]  =>  new_policy[a] = old_policy[inv(a)]
        inv_map = _DIR_MAPS[int(sym.inverse)]
        return arr[..., list(inv_map)].copy()
    if sym.is_reflection:
        return arr[..., [0, 2, 1]].copy()
    return arr.copy()


def transform_grid(grid: np.ndarray, symmetry: Symmetry) -> np.ndarray:
    """Transform a spatial grid tensor of shape ``(..., H, W)`` under ``symmetry``."""
    s = int(symmetry)
    arr = np.asarray(grid)
    if s == 0:
        return arr.copy()
    if s == 1:  # ROT90 CW = np.rot90 k=-1
        return np.ascontiguousarray(np.rot90(arr, k=-1, axes=(-2, -1)))
    if s == 2:
        return np.ascontiguousarray(np.rot90(arr, k=2, axes=(-2, -1)))
    if s == 3:  # ROT270 CW = 90 CCW
        return np.ascontiguousarray(np.rot90(arr, k=1, axes=(-2, -1)))
    if s == 4:  # FLIP_H
        return np.ascontiguousarray(np.flip(arr, axis=-1))
    if s == 5:  # FLIP_H then ROT90 CW
        return np.ascontiguousarray(np.rot90(np.flip(arr, axis=-1), k=-1, axes=(-2, -1)))
    if s == 6:  # FLIP_V
        return np.ascontiguousarray(np.flip(arr, axis=-2))
    if s == 7:  # FLIP_H then ROT270 CW = transpose last two axes
        return np.ascontiguousarray(np.swapaxes(arr, -2, -1))
    raise ValueError(f"Invalid symmetry: {symmetry!r}")
