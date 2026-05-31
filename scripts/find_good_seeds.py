from __future__ import annotations

from pathlib import Path

import torch

from robot_playground.env import GridWorldEnv
from robot_playground.policies import (
    AStarPolicy,
    MLPPolicyNet,
    NeuralPolicy,
    OptimalPathPolicy,
    RandomPolicy,
)


def build_policy(name: str):
    if name == "random":
        return RandomPolicy(seed=42)

    if name == "optimal":
        return OptimalPathPolicy()

    if name == "astar":
        return AStarPolicy()

    if name == "neural":
        model = MLPPolicyNet()
        model_path = Path("artifacts/neural_policy.pt")
        if not model_path.exists():
            raise FileNotFoundError(
                "Missing artifacts/neural_policy.pt. Run: python scripts/train_neural.py"
            )
        state_dict = torch.load(model_path, map_location="cpu")
        model.load_state_dict(state_dict)
        return NeuralPolicy(model=model)

    raise ValueError(f"Unknown policy: {name}")


def setup_env_from_snapshot(grid, robot_pos, target_pos, max_steps):
    env = GridWorldEnv(
        size=grid.shape[0],
        obstacle_prob=0.0,
        max_steps=max_steps,
        seed=999,
    )
    env.grid = grid.copy()
    env.robot_pos = tuple(robot_pos)
    env.target_pos = tuple(target_pos)
    env.steps = 0
    return env


def run_episode_on_fixed_world(policy, grid, robot_pos, target_pos, max_steps):
    if hasattr(policy, "reset"):
        policy.reset()

    env = setup_env_from_snapshot(grid, robot_pos, target_pos, max_steps)
    obs = env._get_obs()
    done = False

    total_reward = 0.0
    collisions = 0
    steps = 0
    success = False

    while not done:
        action = policy.act(obs, env=env)
        result = env.step(action)
        obs = result.observation
        done = result.done

        total_reward += result.reward
        collisions += int(result.info["collision"])
        steps += 1
        success = bool(result.info["reached_target"])

    return {
        "success": success,
        "steps": steps,
        "reward": total_reward,
        "collisions": collisions,
    }


def evaluate_seed(seed: int, size: int, obstacle_prob: float, max_steps: int, min_distance: int):
    template_env = GridWorldEnv(
        size=size,
        obstacle_prob=obstacle_prob,
        max_steps=max_steps,
        seed=seed,
    )
    template_env.reset(min_distance=min_distance)

    grid = template_env.grid.copy()
    robot_pos = template_env.robot_pos
    target_pos = template_env.target_pos

    assert robot_pos is not None
    assert target_pos is not None

    results = {}
    for name in ["random", "optimal", "neural"]:
        policy = build_policy(name)
        results[name] = run_episode_on_fixed_world(
            policy=policy,
            grid=grid,
            robot_pos=robot_pos,
            target_pos=target_pos,
            max_steps=max_steps,
        )

    return results


def is_good(results: dict, max_steps: int) -> bool:
    names = ["random", "optimal", "neural"]

    if not all(results[name]["success"] for name in names):
        return False

    steps = [results[name]["steps"] for name in names]

    if not all(s <= max_steps for s in steps):
        return False

    if len(set(steps)) != 3:
        return False

    return True


def main() -> None:
    size = 16
    obstacle_prob = 0.18
    max_steps = 60
    min_distance = 10

    good = []

    for seed in range(1, 501):
        results = evaluate_seed(
            seed=seed,
            size=size,
            obstacle_prob=obstacle_prob,
            max_steps=max_steps,
            min_distance=min_distance,
        )

        if is_good(results, max_steps=max_steps):
            good.append(
                {
                    "seed": seed,
                    "random_steps": results["random"]["steps"],
                    "optimal_steps": results["optimal"]["steps"],
                    "neural_steps": results["neural"]["steps"],
                    "random_collisions": results["random"]["collisions"],
                    "optimal_collisions": results["optimal"]["collisions"],
                    "neural_collisions": results["neural"]["collisions"],
                }
            )

    print("\nGood seeds:\n")
    for row in good[:30]:
        print(
            f"seed={row['seed']:>3} | "
            f"random={row['random_steps']:>2} | "
            f"optimal={row['optimal_steps']:>2} | "
            f"neural={row['neural_steps']:>2} | "
            f"collisions=({row['random_collisions']}, {row['optimal_collisions']}, {row['neural_collisions']})"
        )

    print(f"\nFound {len(good)} matching seeds in range 1..500")


if __name__ == "__main__":
    main()
