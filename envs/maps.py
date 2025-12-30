# navbench/envs/maps.py

from __future__ import annotations

from typing import Tuple
import numpy as np


def world_to_grid(
    x: float,
    y: float,
    *,
    origin_m: float,
    res_m: float,
) -> Tuple[int, int]:
    """
    Convert world coordinates (meters) to grid indices.
    Grid (0,0) corresponds to world (-origin_m, -origin_m).
    """
    gx = int((x + origin_m) / res_m)
    gy = int((y + origin_m) / res_m)
    return gx, gy


def grid_to_world(
    gx: int,
    gy: int,
    *,
    origin_m: float,
    res_m: float,
) -> Tuple[float, float]:
    """
    Convert grid indices to world coordinates (cell center).
    """
    x = gx * res_m - origin_m + 0.5 * res_m
    y = gy * res_m - origin_m + 0.5 * res_m
    return x, y


def in_bounds(gx: int, gy: int, W: int, H: int) -> bool:
    return 0 <= gx < W and 0 <= gy < H


def generate_occupancy_grid(
    *,
    rng: np.random.Generator,
    world_size_m: float,
    grid_res_m: float,
    wall_thickness_cells: int,
    num_rect_obstacles: int,
    rect_min_size_m: float,
    rect_max_size_m: float,
    max_place_tries: int = 2000,
    min_free_fraction: float = 0.7,
) -> np.ndarray:
    """
    Generate a square 2D occupancy grid.

    Returns:
        grid: np.ndarray of shape (W, H), dtype uint8
              0 = free, 1 = occupied
    """
    W = int(round(world_size_m / grid_res_m))
    H = W
    grid = np.zeros((W, H), dtype=np.uint8)

    # Boundary walls
    t = int(wall_thickness_cells)
    grid[:t, :] = 1
    grid[-t:, :] = 1
    grid[:, :t] = 1
    grid[:, -t:] = 1

    min_cells = max(1, int(round(rect_min_size_m / grid_res_m)))
    max_cells = max(min_cells, int(round(rect_max_size_m / grid_res_m)))

    placed = 0
    tries = 0

    while placed < num_rect_obstacles and tries < max_place_tries:
        tries += 1
        w = int(rng.integers(min_cells, max_cells + 1))
        h = int(rng.integers(min_cells, max_cells + 1))

        x0 = int(rng.integers(t, W - t - w))
        y0 = int(rng.integers(t, H - t - h))

        if np.any(grid[x0:x0 + w, y0:y0 + h] == 1):
            continue

        grid[x0:x0 + w, y0:y0 + h] = 1
        placed += 1

    free_fraction = float(np.mean(grid == 0))
    if free_fraction < min_free_fraction:
        # Fallback: only walls, guarantees connectivity
        grid[:, :] = 0
        grid[:t, :] = 1
        grid[-t:, :] = 1
        grid[:, :t] = 1
        grid[:, -t:] = 1

    return grid


def flood_fill_reachable(
    grid: np.ndarray,
    start_g: Tuple[int, int],
) -> np.ndarray:
    """
    4-connected flood fill on free space.

    Args:
        grid: occupancy grid (0 free, 1 occupied)
        start_g: (gx, gy) grid index

    Returns:
        reachable: boolean mask of reachable free cells
    """
    W, H = grid.shape
    sx, sy = start_g

    reachable = np.zeros_like(grid, dtype=bool)
    if not in_bounds(sx, sy, W, H):
        return reachable
    if grid[sx, sy] == 1:
        return reachable

    stack = [(sx, sy)]
    reachable[sx, sy] = True

    while stack:
        x, y = stack.pop()
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if in_bounds(nx, ny, W, H) and not reachable[nx, ny] and grid[nx, ny] == 0:
                reachable[nx, ny] = True
                stack.append((nx, ny))

    return reachable
