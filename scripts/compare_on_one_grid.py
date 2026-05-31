from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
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
    if hasattr(policy, "reset"):
        policy.reset()

    env = setup_env_from_snapshot(grid, robot_pos, target_pos, max_steps)

    positions = [tuple(env.robot_pos)]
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
        positions.append(tuple(env.robot_pos))

    return {
        "positions": positions,
        "success": success,
        "steps": steps,
        "reward": total_reward,
        "collisions": collisions,
    }


def pad_positions(positions: list[tuple[int, int]], target_len: int) -> list[tuple[int, int]]:
    if len(positions) >= target_len:
        return positions
    return positions + [positions[-1]] * (target_len - len(positions))


def make_frame(
    base_grid: np.ndarray,
    target_pos: tuple[int, int],
    robot_positions: dict[str, tuple[int, int]],
) -> np.ndarray:
    """
    Encoded values:
        0 = free
        1 = obstacle
        2 = target
        3 = random robot
        4 = optimal robot
        5 = astar robot
        6 = neural robot
        7 = overlap of multiple robots
    """
    frame = np.zeros_like(base_grid, dtype=np.int8)
    frame[base_grid == 1] = 1

    tr, tc = target_pos
    frame[tr, tc] = 2

    value_map = {
        "random": 3,
        "optimal": 4,
        "astar": 5,
        "neural": 6,
    }

    occupied = {}
    for name, pos in robot_positions.items():
        occupied.setdefault(pos, []).append(name)

    for pos, names in occupied.items():
        r, c = pos
        if len(names) == 1:
            frame[r, c] = value_map[names[0]]
        else:
            frame[r, c] = 7

    return frame


def save_one_grid_comparison_gif(
    grid: np.ndarray,
    target_pos: tuple[int, int],
    results: dict,
    output_path: str | Path,
    interval: int = 300,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    policy_names = ["random", "optimal", "astar", "neural"]
    max_len = max(len(results[name]["positions"]) for name in policy_names)

    padded_positions = {
        name: pad_positions(results[name]["positions"], max_len)
        for name in policy_names
    }

    # Keynote-like soft palette
    FREE_COLOR = "#F7F7FB"
    OBSTACLE_COLOR = "#A7B3C2"
    TARGET_COLOR = "#33C27F"

    ROBOT_COLORS = {
        "random": "#4F86F7",   # soft blue
        "optimal": "#FF5A5F",  # coral red
        "astar": "#8E6AD8",    # violet
        "neural": "#F6A623",   # warm orange
    }

    ROBOT_LABELS = {
        "random": "Smart Random",
        "optimal": "Optimal Path",
        "astar": "A* Search",
        "neural": "Neural",
    }

    # Tiny drawing offsets reveal policies that take identical paths.
    VISUAL_OFFSETS = {
        "random": (-0.08, -0.08),
        "optimal": (-0.08, 0.08),
        "astar": (0.08, -0.08),
        "neural": (0.08, 0.08),
    }

    # Build a nicer-looking background image from the binary grid
    # 0 = free, 1 = obstacle
    rgb = np.zeros((grid.shape[0], grid.shape[1], 3), dtype=float)

    def hex_to_rgb01(hex_color: str):
        hex_color = hex_color.lstrip("#")
        return tuple(int(hex_color[i:i+2], 16) / 255.0 for i in (0, 2, 4))

    free_rgb = hex_to_rgb01(FREE_COLOR)
    obstacle_rgb = hex_to_rgb01(OBSTACLE_COLOR)

    rgb[grid == 0] = free_rgb
    rgb[grid == 1] = obstacle_rgb

    fig, ax = plt.subplots(figsize=(8.8, 9.6), facecolor="white")

    image = ax.imshow(rgb, interpolation="nearest")
    ax.set_xticks(np.arange(-0.5, grid.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, grid.shape[0], 1), minor=True)
    ax.grid(which="minor", color="#E3E8EF", linewidth=0.8)
    ax.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)

    for spine in ax.spines.values():
        spine.set_visible(False)

    # Target marker
    tr, tc = target_pos
    target_scatter = ax.scatter(
        [tc],
        [tr],
        s=250,
        marker="s",
        c=[TARGET_COLOR],
        edgecolors="white",
        linewidths=2.0,
        zorder=7,
    )

    # One trail + one robot marker per policy
    lines = {}
    points = {}

    for name in policy_names:
        start_pos = padded_positions[name][0]
        row_offset, col_offset = VISUAL_OFFSETS[name]

        line, = ax.plot(
            [start_pos[1] + col_offset],
            [start_pos[0] + row_offset],
            color=ROBOT_COLORS[name],
            linewidth=4.0,
            alpha=0.28,
            solid_capstyle="round",
            zorder=4,
        )

        point = ax.scatter(
            [start_pos[1] + col_offset],
            [start_pos[0] + row_offset],
            s=160,
            marker="o",
            c=[ROBOT_COLORS[name]],
            edgecolors="white",
            linewidths=2.2,
            zorder=8,
        )

        lines[name] = line
        points[name] = point

    # Colored step text under the plot
    text_y = -0.075
    step_texts = {}

    text_x = {
        "random": 0.125,
        "optimal": 0.375,
        "astar": 0.625,
        "neural": 0.875,
    }

    for name in policy_names:
        step_texts[name] = ax.text(
            text_x[name],
            text_y,
            "",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=10,
            fontweight="semibold",
            color=ROBOT_COLORS[name],
        )

    # Legend under that
    legend_handles = [
        plt.Line2D(
            [0], [0],
            color=ROBOT_COLORS[name],
            marker="o",
            markerfacecolor=ROBOT_COLORS[name],
            markeredgecolor="white",
            markeredgewidth=2,
            linewidth=3,
            alpha=0.7,
            markersize=9,
            label=ROBOT_LABELS[name],
        )
        for name in policy_names
    ]
    legend_handles.append(
        plt.Line2D(
            [0], [0],
            color=TARGET_COLOR,
            marker="s",
            markerfacecolor=TARGET_COLOR,
            markeredgecolor="white",
            markeredgewidth=2,
            linewidth=0,
            markersize=9,
            label="Target",
        ),
    )

    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.135),
        ncol=5,
        frameon=False,
        fontsize=10,
        handlelength=1.8,
        columnspacing=1.8,
    )

    plt.subplots_adjust(bottom=0.2, top=0.98)

    def update(frame_idx: int):
        artists = [image, target_scatter]

        for name in policy_names:
            positions = padded_positions[name][: frame_idx + 1]
            row_offset, col_offset = VISUAL_OFFSETS[name]
            xs = [p[1] + col_offset for p in positions]
            ys = [p[0] + row_offset for p in positions]

            lines[name].set_data(xs, ys)
            points[name].set_offsets([[xs[-1], ys[-1]]])

            current_step = min(frame_idx, results[name]["steps"])
            step_texts[name].set_text(
                f"{ROBOT_LABELS[name]}: {current_step}/{results[name]['steps']}"
            )

            artists.append(lines[name])
            artists.append(points[name])
            artists.append(step_texts[name])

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
    parser = argparse.ArgumentParser(description="Generate a four-policy shared-grid GIF.")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--size", type=int, default=16)
    parser.add_argument("--obstacle-prob", type=float, default=0.18)
    parser.add_argument("--max-steps", type=int, default=60)
    parser.add_argument("--min-distance", type=int, default=10)
    parser.add_argument("--interval", type=int, default=300)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    size = args.size
    obstacle_prob = args.obstacle_prob
    max_steps = args.max_steps
    seed = args.seed
    min_distance = args.min_distance

    # Good
    # seeds:
    #
    # seed = 46 | random = 56 | optimal = 16 | neural = 26 | collisions = (0, 0, 0)
    # seed = 84 | random = 52 | optimal = 12 | neural = 14 | collisions = (0, 0, 0)
    # seed = 90 | random = 49 | optimal = 11 | neural = 23 | collisions = (0, 0, 0)
    # seed = 127 | random = 49 | optimal = 13 | neural = 25 | collisions = (0, 0, 0)
    # seed = 166 | random = 46 | optimal = 10 | neural = 14 | collisions = (0, 0, 0)
    # seed = 170 | random = 51 | optimal = 13 | neural = 25 | collisions = (0, 0, 0)
    # seed = 259 | random = 49 | optimal = 11 | neural = 13 | collisions = (0, 0, 0)
    # seed = 260 | random = 30 | optimal = 12 | neural = 20 | collisions = (0, 0, 0)
    # seed = 265 | random = 48 | optimal = 12 | neural = 14 | collisions = (0, 0, 0)
    # good seed = 268 | random = 54 | optimal = 20 | neural = 26 | collisions = (0, 0, 0)
    # good seed = 302 | random = 59 | optimal = 19 | neural = 33 | collisions = (0, 0, 0)
    # seed = 342 | random = 41 | optimal = 15 | neural = 23 | collisions = (0, 0, 0)
    # seed = 343 | random = 39 | optimal = 13 | neural = 15 | collisions = (0, 0, 0)
    # seed = 437 | random = 30 | optimal = 12 | neural = 20 | collisions = (0, 0, 0)
    # NO seed = 459 | random = 33 | optimal = 11 | neural = 15 | collisions = (0, 0, 0)
    # almost identical seed = 465 | random = 37 | optimal = 19 | neural = 23 | collisions = (0, 0, 0)
    # NO seed = 498 | random = 26 | optimal = 12 | neural = 16 | collisions = (0, 0, 0)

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

    print("\nComparison on one shared grid:\n")
    print(
        f"Grid size: {size}x{size} | obstacle_prob={obstacle_prob} | "
        f"seed={seed} | min_distance={min_distance}\n"
    )
    print(f"{'Policy':<12} {'Success':<10} {'Steps':<10} {'Reward':<10} {'Collisions':<10}")
    print("-" * 58)

    for name in policy_names:
        r = results[name]
        print(
            f"{name:<12} "
            f"{str(r['success']):<10} "
            f"{r['steps']:<10} "
            f"{r['reward']:<10.3f} "
            f"{r['collisions']:<10}"
        )

    output_path = args.output or Path(f"assets/one_grid_four_robots_seed{seed}.gif")
    save_one_grid_comparison_gif(
        grid=grid,
        target_pos=target_pos,
        results=results,
        output_path=output_path,
        interval=args.interval,
    )
    print(f"\nSaved GIF to {output_path}")


if __name__ == "__main__":
    main()
