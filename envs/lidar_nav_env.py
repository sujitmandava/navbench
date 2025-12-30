# navbench/envs/lidar_nav_env.py

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, List

import numpy as np

from envs.base_env import BaseNavEnv


@dataclass(frozen=True)
class LidarNavConfig:
    # World / grid
    world_size_m: float = 20.0          # square world (meters)
    grid_res_m: float = 0.10            # meters per cell
    wall_thickness_cells: int = 2

    # Obstacles
    num_rect_obstacles: int = 25
    rect_min_size_m: float = 0.5
    rect_max_size_m: float = 2.0
    max_place_tries: int = 2000
    min_free_fraction: float = 0.70

    # Robot
    robot_radius_m: float = 0.25
    v_max: float = 1.0
    w_max: float = 1.5
    dt: float = 0.10                   # 10 Hz control

    # Episode
    max_steps: int = 500
    goal_radius_m: float = 0.50
    min_start_goal_dist_m: float = 4.0

    # LiDAR
    num_rays: int = 72
    fov_deg: float = 270.0
    lidar_max_range_m: float = 10.0

    # Sampling / termination
    stuck_window: int = 0              # 0 disables stuck detection
    stuck_eps_m: float = 0.05          # progress threshold if enabled


def _wrap_angle(theta: float) -> float:
    return (theta + np.pi) % (2 * np.pi) - np.pi


def _world_to_grid(x: float, y: float, origin_m: float, res_m: float) -> Tuple[int, int]:
    # origin_m: world coordinates at grid (0,0) -> (-origin_m, -origin_m)
    gx = int((x + origin_m) / res_m)
    gy = int((y + origin_m) / res_m)
    return gx, gy


def _grid_to_world(gx: int, gy: int, origin_m: float, res_m: float) -> Tuple[float, float]:
    x = gx * res_m - origin_m + 0.5 * res_m
    y = gy * res_m - origin_m + 0.5 * res_m
    return x, y


def _in_bounds(gx: int, gy: int, W: int, H: int) -> bool:
    return 0 <= gx < W and 0 <= gy < H


def _bresenham_ray(grid: np.ndarray, x0: float, y0: float, theta: float, max_range: float,
                   origin_m: float, res_m: float, step_m: float) -> float:
    """
    Simple incremental ray march against occupancy grid.
    Returns hit distance in meters (clipped to max_range).
    """
    # March in small increments (step_m). Deterministic and easy to debug.
    dx = np.cos(theta)
    dy = np.sin(theta)
    dist = 0.0

    W, H = grid.shape
    while dist < max_range:
        px = x0 + dx * dist
        py = y0 + dy * dist
        gx, gy = _world_to_grid(px, py, origin_m, res_m)
        if not _in_bounds(gx, gy, W, H):
            return min(dist, max_range)
        if grid[gx, gy] == 1:
            return min(dist, max_range)
        dist += step_m
    return max_range


def _circle_collision(grid: np.ndarray, x: float, y: float, radius_m: float,
                      origin_m: float, res_m: float) -> bool:
    """
    Conservative collision check: sample grid cells within robot radius.
    """
    W, H = grid.shape
    gx_c, gy_c = _world_to_grid(x, y, origin_m, res_m)
    r_cells = int(np.ceil(radius_m / res_m)) + 1
    for dx in range(-r_cells, r_cells + 1):
        for dy in range(-r_cells, r_cells + 1):
            gx = gx_c + dx
            gy = gy_c + dy
            if not _in_bounds(gx, gy, W, H):
                return True  # outside world treated as collision
            cx, cy = _grid_to_world(gx, gy, origin_m, res_m)
            if (cx - x) ** 2 + (cy - y) ** 2 <= radius_m ** 2:
                if grid[gx, gy] == 1:
                    return True
    return False


def _flood_fill_reachable(grid: np.ndarray, start_g: Tuple[int, int]) -> np.ndarray:
    """
    4-connected flood fill. Returns boolean reachable mask for free cells.
    """
    W, H = grid.shape
    sx, sy = start_g
    if not _in_bounds(sx, sy, W, H) or grid[sx, sy] == 1:
        return np.zeros_like(grid, dtype=bool)

    reachable = np.zeros_like(grid, dtype=bool)
    q: List[Tuple[int, int]] = [(sx, sy)]
    reachable[sx, sy] = True
    while q:
        x, y = q.pop()
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if _in_bounds(nx, ny, W, H) and (not reachable[nx, ny]) and grid[nx, ny] == 0:
                reachable[nx, ny] = True
                q.append((nx, ny))
    return reachable


def _place_rect(grid: np.ndarray, x0: int, y0: int, w: int, h: int) -> None:
    grid[x0:x0 + w, y0:y0 + h] = 1


def _rect_overlaps(grid: np.ndarray, x0: int, y0: int, w: int, h: int) -> bool:
    return np.any(grid[x0:x0 + w, y0:y0 + h] == 1)


def _generate_map(rng: np.random.Generator, cfg: LidarNavConfig) -> np.ndarray:
    """
    Procedurally generates a square occupancy grid with boundary walls + rectangles.
    Returns grid with shape (W, H) where 1 = occupied, 0 = free.
    """
    W = int(round(cfg.world_size_m / cfg.grid_res_m))
    H = W
    grid = np.zeros((W, H), dtype=np.uint8)

    # Boundary walls
    t = cfg.wall_thickness_cells
    grid[:t, :] = 1
    grid[-t:, :] = 1
    grid[:, :t] = 1
    grid[:, -t:] = 1

    # Random rectangles
    min_cells = max(1, int(round(cfg.rect_min_size_m / cfg.grid_res_m)))
    max_cells = max(min_cells, int(round(cfg.rect_max_size_m / cfg.grid_res_m)))

    placed = 0
    tries = 0
    while placed < cfg.num_rect_obstacles and tries < cfg.max_place_tries:
        tries += 1
        w = int(rng.integers(min_cells, max_cells + 1))
        h = int(rng.integers(min_cells, max_cells + 1))
        # Keep within bounds excluding walls
        x0 = int(rng.integers(t, W - t - w))
        y0 = int(rng.integers(t, H - t - h))
        if _rect_overlaps(grid, x0, y0, w, h):
            continue
        _place_rect(grid, x0, y0, w, h)
        placed += 1

    # Basic sanity: enough free space
    free_frac = float(np.mean(grid == 0))
    if free_frac < cfg.min_free_fraction:
        # regenerate deterministically by perturbing RNG state (caller controls seed)
        # Here: clear and keep only walls (minimal guarantee)
        grid[:, :] = 0
        grid[:t, :] = 1
        grid[-t:, :] = 1
        grid[:, :t] = 1
        grid[:, -t:] = 1

    return grid


class LidarNavEnv(BaseNavEnv):
    """
    Minimal 2D navigation environment with LiDAR observations and (v, w) actions.

    Notes:
    - This implementation is physics-light (unicycle kinematics + occupancy collisions) so the
      environment is usable immediately. You can later replace the kinematics + collision with
      Isaac Gym actors while preserving the same interface and metrics.

    reset(options=...) supports:
      - map_seed: int
      - start_pose: (x, y, theta)
      - goal_pos: (xg, yg)
    """

    def __init__(self, cfg: Optional[LidarNavConfig] = None, seed: Optional[int] = None):
        self.cfg = cfg or LidarNavConfig()

        # Obs: lidar + rho + sin/cos(phi) + v + w
        obs_dim = self.cfg.num_rays + 1 + 2 + 2

        super().__init__(
            obs_dim=obs_dim,
            action_low=(0.0, -self.cfg.w_max),
            action_high=(self.cfg.v_max, self.cfg.w_max),
            max_steps=self.cfg.max_steps,
            seed=seed,
        )

        self._origin_m = self.cfg.world_size_m / 2.0

        # State
        self._grid: Optional[np.ndarray] = None
        self._pose = np.zeros(3, dtype=np.float32)   # x, y, theta
        self._vel = np.zeros(2, dtype=np.float32)    # v, w
        self._goal = np.zeros(2, dtype=np.float32)   # xg, yg

        # Optional stuck tracking
        self._dist_hist: List[float] = []

    # ------------------------
    # BaseNavEnv hooks
    # ------------------------

    def _reset_sim(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        options = options or {}

        # Map seed can be different from env RNG seed; keep deterministic if provided.
        map_seed = options.get("map_seed", None)
        map_rng = self.rng if map_seed is None else np.random.default_rng(int(map_seed))

        self._grid = _generate_map(map_rng, self.cfg)

        # Sample / set start and goal
        if "start_pose" in options:
            sx, sy, st = options["start_pose"]
            start_pose = (float(sx), float(sy), float(st))
        else:
            start_pose = self._sample_free_pose(map_rng)

        if "goal_pos" in options:
            gx, gy = options["goal_pos"]
            goal_pos = (float(gx), float(gy))
        else:
            goal_pos = self._sample_free_goal(map_rng, start_pose)

        # Enforce reachability if not user-specified goal/start
        if ("start_pose" not in options) or ("goal_pos" not in options):
            start_pose, goal_pos = self._resample_until_reachable(map_rng, start_pose, goal_pos)

        self._pose[:] = np.array(start_pose, dtype=np.float32)
        self._vel[:] = 0.0
        self._goal[:] = np.array(goal_pos, dtype=np.float32)

        self._dist_hist = []

        obs = self._get_obs()
        info = self._get_info(collision=False, success=False)
        return {"obs": obs, "info": info}

    def _step_sim(self, action: np.ndarray) -> Dict[str, Any]:
        assert self._grid is not None, "Environment not reset"

        v_cmd = float(action[0])
        w_cmd = float(action[1])

        # Apply kinematic update (unicycle)
        x, y, th = map(float, self._pose)
        dt = self.cfg.dt

        x2 = x + v_cmd * np.cos(th) * dt
        y2 = y + v_cmd * np.sin(th) * dt
        th2 = _wrap_angle(th + w_cmd * dt)

        self._pose[:] = (x2, y2, th2)
        self._vel[:] = (v_cmd, w_cmd)

        collision = _circle_collision(
            self._grid,
            x=float(self._pose[0]),
            y=float(self._pose[1]),
            radius_m=self.cfg.robot_radius_m,
            origin_m=self._origin_m,
            res_m=self.cfg.grid_res_m,
        )

        dist = self._distance_to_goal()
        success = (dist < self.cfg.goal_radius_m) and (not collision)

        # Step-1 reward placeholder (per spec)
        reward = 0.0

        terminated = bool(success or collision)
        truncated = False  # BaseNavEnv enforces max_steps

        obs = self._get_obs()
        info = self._get_info(collision=collision, success=success)

        return {
            "obs": obs,
            "reward": reward,
            "terminated": terminated,
            "truncated": truncated,
            "info": info,
        }

    # ------------------------
    # Sampling helpers
    # ------------------------

    def _sample_free_pose(self, rng: np.random.Generator) -> Tuple[float, float, float]:
        assert self._grid is not None
        for _ in range(5000):
            x = float(rng.uniform(-self._origin_m + 1.0, self._origin_m - 1.0))
            y = float(rng.uniform(-self._origin_m + 1.0, self._origin_m - 1.0))
            th = float(rng.uniform(-np.pi, np.pi))
            if not _circle_collision(self._grid, x, y, self.cfg.robot_radius_m, self._origin_m, self.cfg.grid_res_m):
                return (x, y, th)
        # Fallback: center
        return (0.0, 0.0, 0.0)

    def _sample_free_goal(
        self, rng: np.random.Generator, start_pose: Tuple[float, float, float]
    ) -> Tuple[float, float]:
        assert self._grid is not None
        sx, sy, _ = start_pose
        for _ in range(5000):
            xg = float(rng.uniform(-self._origin_m + 1.0, self._origin_m - 1.0))
            yg = float(rng.uniform(-self._origin_m + 1.0, self._origin_m - 1.0))
            if (xg - sx) ** 2 + (yg - sy) ** 2 < self.cfg.min_start_goal_dist_m ** 2:
                continue
            # treat goal as a point; still ensure free around it
            if not _circle_collision(self._grid, xg, yg, self.cfg.robot_radius_m, self._origin_m, self.cfg.grid_res_m):
                return (xg, yg)
        return (min(sx + self.cfg.min_start_goal_dist_m, self._origin_m - 1.0), sy)

    def _resample_until_reachable(
        self,
        rng: np.random.Generator,
        start_pose: Tuple[float, float, float],
        goal_pos: Tuple[float, float],
    ) -> Tuple[Tuple[float, float, float], Tuple[float, float]]:
        assert self._grid is not None
        W, H = self._grid.shape
        for _ in range(2000):
            sx, sy, st = start_pose
            gx, gy = goal_pos
            sg = _world_to_grid(sx, sy, self._origin_m, self.cfg.grid_res_m)
            gg = _world_to_grid(gx, gy, self._origin_m, self.cfg.grid_res_m)
            if _in_bounds(*sg, W, H) and _in_bounds(*gg, W, H) and self._grid[sg[0], sg[1]] == 0 and self._grid[gg[0], gg[1]] == 0:
                reachable = _flood_fill_reachable(self._grid, sg)
                if reachable[gg[0], gg[1]]:
                    return start_pose, goal_pos

            start_pose = self._sample_free_pose(rng)
            goal_pos = self._sample_free_goal(rng, start_pose)

        # If somehow unreachable, return last sampled
        return start_pose, goal_pos

    # ------------------------
    # Observation + info
    # ------------------------

    def _distance_to_goal(self) -> float:
        dx = float(self._goal[0] - self._pose[0])
        dy = float(self._goal[1] - self._pose[1])
        return float(np.hypot(dx, dy))

    def _get_obs(self) -> np.ndarray:
        assert self._grid is not None

        x, y, th = map(float, self._pose)
        # LiDAR rays
        fov = np.deg2rad(self.cfg.fov_deg)
        n = self.cfg.num_rays
        start_ang = th - fov / 2.0
        angs = start_ang + np.arange(n, dtype=np.float32) * (fov / max(1, n - 1))

        # Ray marching step: tie to grid resolution for determinism
        step_m = max(0.02, 0.5 * self.cfg.grid_res_m)

        dists = np.empty((n,), dtype=np.float32)
        for i, a in enumerate(angs):
            d = _bresenham_ray(
                self._grid,
                x0=x,
                y0=y,
                theta=float(a),
                max_range=self.cfg.lidar_max_range_m,
                origin_m=self._origin_m,
                res_m=self.cfg.grid_res_m,
                step_m=step_m,
            )
            dists[i] = np.float32(d / self.cfg.lidar_max_range_m)

        # Goal in robot frame
        dx_w = float(self._goal[0] - x)
        dy_w = float(self._goal[1] - y)
        # rotate world -> body (yaw = th)
        c = np.cos(th)
        s = np.sin(th)
        dx_b = c * dx_w + s * dy_w
        dy_b = -s * dx_w + c * dy_w

        rho = np.float32(np.hypot(dx_b, dy_b))
        phi = float(np.arctan2(dy_b, dx_b))
        sin_phi = np.float32(np.sin(phi))
        cos_phi = np.float32(np.cos(phi))

        v, w = map(float, self._vel)

        obs = np.concatenate(
            [
                dists.astype(np.float32, copy=False),
                np.array([rho, sin_phi, cos_phi, np.float32(v), np.float32(w)], dtype=np.float32),
            ],
            axis=0,
        )

        return obs.astype(np.float32, copy=False)

    def _get_info(self, *, collision: bool, success: bool) -> Dict[str, Any]:
        assert self._grid is not None
        obs = None  # avoid recompute unless needed
        dist = self._distance_to_goal()

        # min lidar from last obs if computed; otherwise compute quickly
        # (we avoid calling _get_obs here to keep step cheap)
        # Use conservative min distance from occupancy around robot instead
        min_lidar = None
        try:
            # Approximate by sampling 8 directions at short increments
            x, y, th = map(float, self._pose)
            dirs = np.linspace(0.0, 2 * np.pi, 8, endpoint=False)
            step_m = max(0.02, 0.5 * self.cfg.grid_res_m)
            md = self.cfg.lidar_max_range_m
            for a in dirs:
                d = _bresenham_ray(
                    self._grid, x0=x, y0=y, theta=float(a),
                    max_range=self.cfg.lidar_max_range_m,
                    origin_m=self._origin_m, res_m=self.cfg.grid_res_m, step_m=step_m
                )
                md = min(md, d)
            min_lidar = float(md)
        except Exception:
            min_lidar = float("nan")

        return {
            "collision": bool(collision),
            "success": bool(success),
            "distance_to_goal": float(dist),
            "min_lidar": float(min_lidar),
            "pose": (float(self._pose[0]), float(self._pose[1]), float(self._pose[2])),
            "goal": (float(self._goal[0]), float(self._goal[1])),
        }
