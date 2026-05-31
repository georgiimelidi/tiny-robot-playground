from __future__ import annotations

import argparse
from pathlib import Path

import torch

from robot_playground.env import GridWorldEnv
from robot_playground.eval import evaluate_policy, run_episode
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Run tiny robot playground experiments.")
    parser.add_argument(
        "--policy",
        choices=["random", "optimal", "astar", "neural"],
        default="optimal",
    )
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--size", type=int, default=8)
    parser.add_argument("--obstacle-prob", type=float, default=0.15)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--gif", action="store_true", help="Save one rollout as a GIF")
    args = parser.parse_args()

    env = GridWorldEnv(
        size=args.size,
        obstacle_prob=args.obstacle_prob,
        max_steps=args.max_steps,
        seed=42,
    )
    policy = build_policy(args.policy)

    metrics = evaluate_policy(env, policy, episodes=args.episodes)

    print(f"Policy: {args.policy}")
    for key, value in metrics.items():
        print(f"{key}: {value:.3f}")

    if args.gif:
        from robot_playground.viz import save_episode_gif

        result = run_episode(env, policy, render=True)
        output_path = Path("artifacts") / f"{args.policy}_rollout.gif"
        save_episode_gif(result["frames"], output_path)
        print(f"Saved GIF to {output_path}")


if __name__ == "__main__":
    main()
