from __future__ import annotations

from pathlib import Path

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np


def plot_grid(grid: np.ndarray, title: str = "Grid World") -> None:
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(grid, interpolation="nearest")
    ax.set_title(title)
    ax.set_xticks(range(grid.shape[1]))
    ax.set_yticks(range(grid.shape[0]))
    ax.grid(True)
    plt.tight_layout()
    plt.show()


def save_episode_gif(frames: list[np.ndarray], output_path: str | Path, interval: int = 250) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5, 5))
    image = ax.imshow(frames[0], interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])

    def update(frame: np.ndarray):
        image.set_array(frame)
        return [image]

    anim = animation.FuncAnimation(
        fig,
        update,
        frames=frames,
        interval=interval,
        blit=True,
    )
    anim.save(output_path, writer="pillow")
    plt.close(fig)