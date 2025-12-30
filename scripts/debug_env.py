import numpy as np
from envs.lidar_nav_env import LidarNavEnv, LidarNavConfig

env = LidarNavEnv(seed=42)

for i in range(100):
    obs, info = env.reset(seed=i)
    sx, sy, _ = info["pose"]
    gx, gy = info["goal"]

    dist = ((sx - gx)**2 + (sy - gy)**2) ** 0.5
    assert dist > env.cfg.min_start_goal_dist_m, "Start–goal too close"
    assert not info["collision"], "Collision at reset"

print("✓ Reset validity passed")

obs, info = env.reset(seed=0)

num_rays = env.cfg.num_rays
lidar = obs[:num_rays]

assert np.all(lidar >= 0.0) and np.all(lidar <= 1.0), "LiDAR not normalized"
assert np.any(lidar < 0.99), "LiDAR sees no obstacles (suspicious)"

print("✓ LiDAR numeric sanity passed")

import matplotlib.pyplot as plt
import numpy as np

def plot_lidar(env):
    obs, info = env.reset(seed=1)
    lidar = obs[:env.cfg.num_rays]
    angles = np.linspace(
        -env.cfg.fov_deg/2,
        env.cfg.fov_deg/2,
        env.cfg.num_rays
    ) * np.pi / 180.0

    r = lidar * env.cfg.lidar_max_range_m
    plt.polar(angles, r)
    plt.title("LiDAR scan")
    plt.show()

plot_lidar(env)

obs, info = env.reset(seed=3)

done = False
for _ in range(50):
    # Drive forward blindly
    obs, reward, terminated, truncated, info = env.step(np.array([1.0, 0.0]))
    if info["collision"]:
        print("✓ Collision detected")
        done = True
        break

assert done, "Robot never collided (suspicious)"

import numpy as np

obs, info = env.reset(seed=5)

for step in range(300):
    x, y, theta = info["pose"]
    gx, gy = info["goal"]

    dx = gx - x
    dy = gy - y
    goal_angle = np.arctan2(dy, dx)
    ang_err = ((goal_angle - theta + np.pi) % (2*np.pi)) - np.pi

    v = 0.5
    w = 1.5 * ang_err

    obs, reward, terminated, truncated, info = env.step(np.array([v, w]))

    if info["success"]:
        print(f"✓ Reached goal in {step} steps")
        break

assert info["success"], "Manual controller failed to reach goal"

def rollout(seed):
    env = LidarNavEnv(seed=seed)
    obs, info = env.reset(seed=seed)
    traj = []

    for _ in range(20):
        obs, reward, terminated, truncated, info = env.step(np.array([0.3, 0.1]))
        traj.append(info["pose"])
    return traj

t1 = rollout(123)
t2 = rollout(123)

assert np.allclose(t1, t2), "Environment is not deterministic"
print("✓ Determinism passed")

import time
import numpy as np

env = LidarNavEnv(seed=0)
env.reset()

t0 = time.time()
N = 100

for _ in range(N):
    env.step(np.array([0.5, 0.0]))

elapsed = time.time() - t0
hz = N / elapsed

print(f"Step rate: {hz:.1f} Hz")
assert hz >= 10.0, "Step loop slower than real-time"
