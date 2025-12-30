# navbench/envs/base_env.py

from __future__ import annotations

import numpy as np
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
from gymnasium import spaces


class BaseNavEnv(gym.Env):
    """
    Gymnasium-style base environment for 2D navigation.

    This class defines the interface and common bookkeeping.
    Subclasses must implement the following internal methods:

        _reset_sim(seed) -> Dict[str, Any]
        _step_sim(action) -> Dict[str, Any]

    where returned dicts must contain:
        - obs: np.ndarray
        - info: Dict[str, Any]
        - (for step) done flags + reward components
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        obs_dim: int,
        action_low: Tuple[float, float],
        action_high: Tuple[float, float],
        max_steps: int = 500,
        seed: Optional[int] = None,
    ):
        super().__init__()

        self.obs_dim = obs_dim
        self.max_steps = max_steps

        # Action: (v, omega)
        self.action_space = spaces.Box(
            low=np.array(action_low, dtype=np.float32),
            high=np.array(action_high, dtype=np.float32),
            dtype=np.float32,
        )

        # Observation: flat vector
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim,),
            dtype=np.float32,
        )

        self._step_count = 0
        self._rng = np.random.default_rng(seed)

    # ------------------------
    # Gym API
    # ------------------------

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        self._step_count = 0

        out = self._reset_sim(seed=seed, options=options)

        obs = np.asarray(out["obs"], dtype=np.float32)
        info = out.get("info", {})

        self._validate_obs(obs)
        return obs, info

    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self._step_count += 1

        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, self.action_space.low, self.action_space.high)

        out = self._step_sim(action)

        obs = np.asarray(out["obs"], dtype=np.float32)
        reward = float(out.get("reward", 0.0))
        terminated = bool(out.get("terminated", False))
        truncated = bool(out.get("truncated", False))
        info = out.get("info", {})

        if self._step_count >= self.max_steps:
            truncated = True

        self._validate_obs(obs)
        return obs, reward, terminated, truncated, info

    # ------------------------
    # Internal API (to override)
    # ------------------------

    def _reset_sim(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        raise NotImplementedError

    def _step_sim(self, action: np.ndarray) -> Dict[str, Any]:
        raise NotImplementedError

    # ------------------------
    # Utilities
    # ------------------------

    def _validate_obs(self, obs: np.ndarray):
        if obs.shape != (self.obs_dim,):
            raise ValueError(
                f"Invalid observation shape: expected {(self.obs_dim,)}, got {obs.shape}"
            )
        if not np.isfinite(obs).all():
            raise ValueError("Observation contains NaN or Inf")

    @property
    def rng(self) -> np.random.Generator:
        return self._rng
