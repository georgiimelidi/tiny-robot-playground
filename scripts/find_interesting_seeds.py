from __future__ import annotations

import argparse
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


def setup_env_from_snapshot(
    grid,
    robot_pos: tuple[int, int],
    target_pos: tuple[int, int],
    max_steps: int,
) -> GridWorldEnv:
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


def run_episode_on_fixed_world(
    policy,
    grid,
    robot_pos: tuple[int, int],
    target_pos: tuple[int, int],
    max_steps: int,
):
    if hasattr(policy, "reset"):
        policy.reset()

    env = setup_env_from_snapshot(grid, robot_pos, target_pos, max_steps)
    positions = [tuple(env.robot_pos)]
    obs = env._get_obs()
    done = False

    steps = 0
    collisions = 0
    success = False

    while not done:
        action = policy.act(obs, env=env)
        result = env.step(action)
        obs = result.observation
        done = result.done

        steps += 1
        collisions += int(result.info["collision"])
        success = bool(result.info["reached_target"])
        positions.append(tuple(env.robot_pos))

    return {
        "positions": positions,
        "success": success,
        "steps": steps,
        "collisions": collisions,
    }


def score_seed(
    seed: int,
    size: int,
    obstacle_prob: float,
    max_steps: int,
    min_distance: int,
    require_neural_success: bool,
) -> dict | None:
    template_env = GridWorldEnv(
        size=size,
        obstacle_prob=obstacle_prob,
        max_steps=max_steps,
        seed=seed,
    )

    try:
        template_env.reset(min_distance=min_distance)
    except ValueError:
        return None

    grid = template_env.grid.copy()
    robot_pos = template_env.robot_pos
    target_pos = template_env.target_pos

    assert robot_pos is not None
    assert target_pos is not None

    policy_names = ["random", "optimal", "astar", "neural"]
    results = {}

    for name in policy_names:
        policy = build_policy(name)
        results[name] = run_episode_on_fixed_world(
            policy=policy,
            grid=grid,
            robot_pos=robot_pos,
            target_pos=target_pos,
            max_steps=max_steps,
        )

    if not (results["optimal"]["success"] and results["astar"]["success"]):
        return None

    if require_neural_success and not results["neural"]["success"]:
        return None

    if results["optimal"]["steps"] != results["astar"]["steps"]:
        return None

    bfs_path = results["optimal"]["positions"]
    astar_path = results["astar"]["positions"]

    diff_positions = sum(1 for bfs, astar in zip(bfs_path, astar_path) if bfs != astar)
    unique_gap = len(set(bfs_path).symmetric_difference(set(astar_path)))

    if diff_positions == 0:
        return None

    random_steps = results["random"]["steps"]
    if not results["random"]["success"]:
        random_steps = max_steps

    return {
        "seed": seed,
        "unique_gap": unique_gap,
        "diff_positions": diff_positions,
        "random_success": results["random"]["success"],
        "random_steps": random_steps,
        "bfs_steps": results["optimal"]["steps"],
        "astar_steps": results["astar"]["steps"],
        "neural_success": results["neural"]["success"],
        "neural_steps": results["neural"]["steps"],
        "collisions": (
            results["random"]["collisions"],
            results["optimal"]["collisions"],
            results["astar"]["collisions"],
            results["neural"]["collisions"],
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Find seeds where BFS and A* choose different optimal paths."
    )
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--stop", type=int, default=1500)
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--size", type=int, default=16)
    parser.add_argument("--obstacle-prob", type=float, default=0.18)
    parser.add_argument("--max-steps", type=int, default=60)
    parser.add_argument("--min-distance", type=int, default=10)
    parser.add_argument("--allow-neural-failures", action="store_true")
    args = parser.parse_args()

    scored = []
    for seed in range(args.start, args.stop + 1):
        row = score_seed(
            seed=seed,
            size=args.size,
            obstacle_prob=args.obstacle_prob,
            max_steps=args.max_steps,
            min_distance=args.min_distance,
            require_neural_success=not args.allow_neural_failures,
        )
        if row is not None:
            scored.append(row)

    scored.sort(
        key=lambda row: (
            row["unique_gap"],
            row["diff_positions"],
            row["random_steps"],
            row["neural_steps"],
        ),
        reverse=True,
    )

    print("\nInteresting seeds where BFS and A* take different optimal paths:\n")
    for row in scored[: args.top]:
        print(
            f"seed={row['seed']:>4} | "
            f"path_gap={row['unique_gap']:>2} | "
            f"time_diff={row['diff_positions']:>2} | "
            f"random={row['random_steps']:>2}"
            f"{'' if row['random_success'] else '*'} | "
            f"bfs={row['bfs_steps']:>2} | "
            f"astar={row['astar_steps']:>2} | "
            f"neural={row['neural_steps']:>2}"
            f"{'' if row['neural_success'] else '*'} | "
            f"collisions={row['collisions']}"
        )

    print(f"\nFound {len(scored)} matching seeds in range {args.start}..{args.stop}")
    print("* means the policy timed out before reaching the target.")


if __name__ == "__main__":
    main()
