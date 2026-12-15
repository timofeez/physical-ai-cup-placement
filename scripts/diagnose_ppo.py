import json
from pathlib import Path

import numpy as np

from physical_ai.env import ManipulationEnv
from physical_ai.rl import load_rl


results = []
for variant in ("ppo", "ppo_lr_half"):
    checkpoint = Path("runs") / variant / "experts/ur5e/cup_plate/last.zip"
    policy, _ = load_rl(checkpoint, "ur5e", "cup_plate")
    with ManipulationEnv("ur5e", "cup_plate") as env:
        for seed in range(50000, 50003):
            obs, _ = env.reset(seed=seed)
            start = env.data.body("cup0").xpos.copy()
            distances, heights, movements, goal_distances = [], [], [], []
            for step in range(1000):
                obs, _, done, truncated, info = env.step(
                    policy.predict(obs, deterministic=True)[0]
                )
                cup = env.data.body("cup0").xpos.copy()
                distances.append(np.linalg.norm(env.data.site("grasp").xpos - cup))
                heights.append(cup[2] - start[2])
                movements.append(np.linalg.norm(cup[:2] - start[:2]))
                goal_distances.append(np.linalg.norm(cup - env.goals[0]))
                if done or truncated:
                    break
            results.append(dict(
                variant=variant, seed=seed, failure=info["failure"],
                closest_grasp_m=float(min(distances)), cup_lift_m=float(max(heights)),
                max_cup_xy_m=float(max(movements)), closest_goal_m=float(min(goal_distances)),
            ))
report = json.dumps(results, indent=2)
Path("runs/ur5e/cup_plate/ppo_trace_50000.json").write_text(report)
print(report)
