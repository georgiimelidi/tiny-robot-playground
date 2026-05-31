from __future__ import annotations

from typing import Any

import numpy as np


def run_episode(env, policy, render: bool = False) -> dict[str, Any]:
    if hasattr(policy, "reset"):
        policy.reset()

    obs = env.reset()
    done = False

    total_reward = 0.0
    steps = 0
    collisions = 0
    nodes_expanded = 0
    frames = []

    if render:
        frames.append(env.render_array())

    result = None
    while not done:
        action = policy.act(obs, env=env)
        result = env.step(action)
        obs = result.observation
        done = result.done

        total_reward += result.reward
        steps += 1
        collisions += int(result.info["collision"])
        nodes_expanded += int(getattr(policy, "last_nodes_expanded", 0))

        if render:
            frames.append(env.render_array())

    assert result is not None

    return {
        "success": bool(result.info["reached_target"]),
        "steps": steps,
        "reward": total_reward,
        "collisions": collisions,
        "nodes_expanded": nodes_expanded,
        "frames": frames,
    }


def evaluate_policy(env, policy, episodes: int = 100) -> dict[str, float]:
    results = [run_episode(env, policy, render=False) for _ in range(episodes)]

    metrics = {
        "success_rate": float(np.mean([r["success"] for r in results])),
        "avg_steps": float(np.mean([r["steps"] for r in results])),
        "avg_reward": float(np.mean([r["reward"] for r in results])),
        "avg_collisions": float(np.mean([r["collisions"] for r in results])),
    }

    if any(r["nodes_expanded"] > 0 for r in results):
        metrics["avg_nodes_expanded"] = float(np.mean([r["nodes_expanded"] for r in results]))

    return metrics
