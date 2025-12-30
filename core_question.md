# Core Question: When do learned navigation policies outperform classical planners, and where do they fail under real-time constraints?
This project evaluates classical and learned navigation approaches under controlled simulation and deployment-inspired constraints. Rather than optimizing for peak success rate, we focus on latency, robustness, and failure modes relevant to real-world robot autonomy.


# Tech Stack
| Component          | Choice                                          | Reason                         |
| ------------------ | ----------------------------------------------- | ------------------------------ |
| Simulator          | **Gymnasium + Nav2-style env** or **Isaac Gym** | Industry-standard abstractions |
| Classical baseline | A* + DWA                                        | Interpretable, strong baseline |
| Learned policy     | PPO (SB3)                                       | Stable, reproducible           |
| Observation        | LiDAR-like rays + goal vector                   | Realistic, minimal             |
| Output             | (v, ω)                                          | Control-level, not waypoints   |
| Metrics            | Success, collisions, latency                    | Deployment-relevant            |


## Project Setup
- Baseline Models
    - Classical Planner: A* Planner + Dynamic Window Approach
    - Learning Algorithm: PPO (Proximal Policy Optimization)
- Environment Variations
    - Map layouts (seen vs unseen)
    - Obstacle density
    - Sensor noise
    - Inference budget (FP32 vs FP16)
- Metrics (Non-Negotiable)
    - Success rate
    - Collision rate
    - Mean time to goal
    - Inference latency (ms)
    - Failure taxonomy (stuck, oscillation, collision)
