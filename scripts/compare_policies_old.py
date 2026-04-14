from __future__ import annotations

from pathlib import Path

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
import torch

from robot_playground.env import GridWorldEnv
from robot_playground.policies import GreedyPolicy, MLPPolicyNet, NeuralPolicy, RandomPolicy


def build_policy(name: str):
    if name == "random":
        return RandomPolicy(seed=42)

    if name == "greedy":
        return GreedyPolicy()

    if name == "neural":
        model = MLPPolicyNet()
        model_path = Path("artifacts/neural_policy.pt")
        if not model_path.exists():
            raise FileNotFoundError(
                "Neural model not found. Run: python scripts/train_neural.py"
            )
        state_dict = torch.load(model_path, map_location="cpu")
        model.load_state_dict(state_dict)
        return NeuralPolicy(model=model)

    raise ValueError(f"Unknown policy: {name}")


def setup_env_from_snapshot(
    grid: np.ndarray,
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
    grid: np.ndarray,
    robot_pos: tuple[int, int],
    target_pos: tuple[int, int],
    max_steps: int,
):
    env = setup_env_from_snapshot(grid, robot_pos, target_pos, max_steps)

    frames = [env.render_array()]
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

        frames.append(env.render_array())

    return {
        "frames": frames,
        "success": success,
        "steps": steps,
        "reward": total_reward,
        "collisions": collisions,
    }


def pad_frames(frames: list[np.ndarray], target_len: int) -> list[np.ndarray]:
    if len(frames) >= target_len:
        return frames
    return frames + [frames[-1]] * (target_len - len(frames))


def save_side_by_side_gif(results: dict, output_path: str | Path, interval: int = 400) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    policy_names = ["random", "greedy", "neural"]
    max_len = max(len(results[name]["frames"]) for name in policy_names)

    padded_frames = {
        name: pad_frames(results[name]["frames"], max_len) for name in policy_names
    }

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    images = []

    for ax, name in zip(axes, policy_names):
        first_frame = padded_frames[name][0]
        img = ax.imshow(first_frame, interpolation="nearest", vmin=0, vmax=3)
        ax.set_title(name.capitalize())
        ax.set_xticks([])
        ax.set_yticks([])
        images.append(img)

    def update(frame_idx: int):
        artists = []
        for ax, img, name in zip(axes, images, policy_names):
            frame = padded_frames[name][frame_idx]
            img.set_array(frame)

            steps = results[name]["steps"]
            success = results[name]["success"]
            ax.set_xlabel(
                f"steps={steps} | success={success}",
                fontsize=9,
            )
            artists.append(img)
        return artists

    anim = animation.FuncAnimation(
        fig,
        update,
        frames=max_len,
        interval=interval,
        blit=False,
    )

    anim.save(output_path, writer="pillow")
    plt.close(fig)


def main() -> None:
    size = 12
    obstacle_prob = 0.2
    max_steps = 40

    # Generate one fixed world snapshot
    template_env = GridWorldEnv(
        size=size,
        obstacle_prob=obstacle_prob,
        max_steps=max_steps,
        seed=21,
    )
    template_env.reset()

    grid = template_env.grid.copy()
    robot_pos = template_env.robot_pos
    target_pos = template_env.target_pos

    assert robot_pos is not None
    assert target_pos is not None

    policy_names = ["random", "greedy", "neural"]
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

    print("\nSide-by-side comparison on the same world:\n")
    print(f"{'Policy':<10} {'Success':<10} {'Steps':<10} {'Reward':<10} {'Collisions':<10}")
    print("-" * 54)

    for name in policy_names:
        r = results[name]
        print(
            f"{name:<10} "
            f"{str(r['success']):<10} "
            f"{r['steps']:<10} "
            f"{r['reward']:<10.3f} "
            f"{r['collisions']:<10}"
        )

    output_path = Path("assets/policy_comparison.gif")
    save_side_by_side_gif(results, output_path)
    print(f"\nSaved side-by-side GIF to {output_path}")


if __name__ == "__main__":
    main()