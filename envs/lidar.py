# navbench/envs/lidar.py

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
    gx = int((x + origin_m) / res_m)
    gy = int((y + origin_m) / res_m)
    return gx, gy


def in_bounds(gx: int, gy: int, W: int, H: int) -> bool:
    return 0 <= gx < W and 0 <= gy < H


def ray_cast(
    grid: np.ndarray,
    *,
    x0: float,
    y0: float,
    theta: float,
    max_range_m: float,
    origin_m: float,
    res_m: float,
    step_m: float,
) -> float:
    """
    Deterministic 2D ray casting against an occupancy grid.

    Args:
        grid: occupancy grid (0 free, 1 occupied)
        x0, y0: ray origin in world coordinates
        theta: ray angle in world frame (radians)
        max_range_m: maximum range in meters
        origin_m: world origin offset
        res_m: grid resolution (m / cell)
        step_m: ray marching step (meters)

    Returns:
        distance to first hit in meters (clipped to max_range_m)
    """
    dx = float(np.cos(theta))
    dy = float(np.sin(theta))
    dist = 0.0

    W, H = grid.shape

    while dist < max_range_m:
        px = x0 + dx * dist
        py = y0 + dy * dist
        gx, gy = world_to_grid(px, py, origin_m=origin_m, res_m=res_m)

        if not in_bounds(gx, gy, W, H):
            return min(dist, max_range_m)

        if grid[gx, gy] == 1:
            return min(dist, max_range_m)

        dist += step_m

    return max_range_m


def batch_lidar(
    grid: np.ndarray,
    *,
    pose: Tuple[float, float, float],
    num_rays: int,
    fov_rad: float,
    max_range_m: float,
    origin_m: float,
    res_m: float,
    step_m: float,
) -> np.ndarray:
    """
    Compute a full LiDAR scan from a robot pose.

    Args:
        pose: (x, y, theta)
        num_rays: number of rays
        fov_rad: field of view in radians
        max_range_m: maximum lidar range
        origin_m: world origin offset
        res_m: grid resolution
        step_m: ray marching step

    Returns:
        distances: np.ndarray shape (num_rays,), distances in meters
    """
    x, y, theta = pose
    start_angle = theta - fov_rad / 2.0
    angles = start_angle + np.arange(num_rays, dtype=np.float32) * (
        fov_rad / max(1, num_rays - 1)
    )

    dists = np.empty((num_rays,), dtype=np.float32)
    for i, a in enumerate(angles):
        dists[i] = ray_cast(
            grid,
            x0=float(x),
            y0=float(y),
            theta=float(a),
            max_range_m=max_range_m,
            origin_m=origin_m,
            res_m=res_m,
            step_m=step_m,
        )

    return dists
