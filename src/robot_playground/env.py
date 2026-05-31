from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np


ACTION_DELTAS = {
    0: (-1, 0),
    1: (1, 0),
    2: (0, -1),
    3: (0, 1),
}


@dataclass
class StepResult:
    observation: np.ndarray
    reward: float
    done: bool
    info: dict


class GridWorldEnv:
    """
    Tiny 2D grid world with obstacles, one robot, and one target.

    Observation:
        [
            robot_row,
            robot_col,
            target_row,
            target_col,
            can_move_up,
            can_move_down,
            can_move_left,
            can_move_right,
        ]

        Position values are normalized to [0, 1]. Local move flags are 1.0 for
        free neighboring cells and 0.0 for blocked or out-of-bounds neighbors.

    Actions:
        0 = up
        1 = down
        2 = left
        3 = right
    """

    def __init__(
        self,
        size: int = 8,
        obstacle_prob: float = 0.15,
        max_steps: int = 50,
        seed: Optional[int] = None,
    ) -> None:
        self.size = size
        self.obstacle_prob = obstacle_prob
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)

        self.grid: np.ndarray | None = None
        self.robot_pos: tuple[int, int] | None = None
        self.target_pos: tuple[int, int] | None = None
        self.steps = 0

    def reset(self, min_distance: int = 5, max_attempts: int = 1_000) -> np.ndarray:
        for _ in range(max_attempts):
            self.steps = 0
            self.grid = np.zeros((self.size, self.size), dtype=np.int8)

            obstacle_mask = self.rng.random((self.size, self.size)) < self.obstacle_prob
            self.grid[obstacle_mask] = 1

            free_cells = list(zip(*np.where(self.grid == 0)))
            if len(free_cells) < 2:
                continue

            self.robot_pos = free_cells[int(self.rng.integers(len(free_cells)))]
            self.target_pos = free_cells[int(self.rng.integers(len(free_cells)))]

            while self.target_pos == self.robot_pos:
                self.target_pos = free_cells[int(self.rng.integers(len(free_cells)))]

            dist = self._shortest_path_length(self.robot_pos, self.target_pos)

            if dist is not None and dist >= min_distance:
                return self._get_obs()

        raise ValueError(
            "Could not sample a reachable start/target pair with "
            f"min_distance={min_distance} after {max_attempts} attempts. "
            "Try lowering min_distance or obstacle_prob."
        )

    def _get_obs(self) -> np.ndarray:
        assert self.robot_pos is not None and self.target_pos is not None

        r, c = self.robot_pos
        tr, tc = self.target_pos
        denom = max(self.size - 1, 1)

        local_free = [
            float(self._valid_cell(r - 1, c)),  # up
            float(self._valid_cell(r + 1, c)),  # down
            float(self._valid_cell(r, c - 1)),  # left
            float(self._valid_cell(r, c + 1)),  # right
        ]

        return np.array(
            [
                r / denom,
                c / denom,
                tr / denom,
                tc / denom,
                *local_free,
            ],
            dtype=np.float32,
        )

    def _valid_cell(self, row: int, col: int) -> bool:
        if not (0 <= row < self.size and 0 <= col < self.size):
            return False
        assert self.grid is not None
        return self.grid[row, col] == 0

    def _path_exists(self, start: tuple[int, int], goal: tuple[int, int]) -> bool:
        queue = deque([start])
        visited = {start}

        while queue:
            current = queue.popleft()
            if current == goal:
                return True

            for dr, dc in ACTION_DELTAS.values():
                nr, nc = current[0] + dr, current[1] + dc
                nxt = (nr, nc)
                if nxt not in visited and self._valid_cell(nr, nc):
                    visited.add(nxt)
                    queue.append(nxt)

        return False

    def step(self, action: int) -> StepResult:
        assert self.robot_pos is not None and self.target_pos is not None

        if action not in ACTION_DELTAS:
            valid_actions = sorted(ACTION_DELTAS)
            raise ValueError(f"Invalid action {action}. Expected one of {valid_actions}.")

        self.steps += 1
        dr, dc = ACTION_DELTAS[action]
        nr = self.robot_pos[0] + dr
        nc = self.robot_pos[1] + dc

        collision = False
        if self._valid_cell(nr, nc):
            self.robot_pos = (nr, nc)
        else:
            collision = True

        reached = self.robot_pos == self.target_pos
        timeout = self.steps >= self.max_steps
        done = reached or timeout

        reward = -0.1
        if collision:
            reward -= 0.3
        if reached:
            reward += 1.0

        return StepResult(
            observation=self._get_obs(),
            reward=reward,
            done=done,
            info={
                "reached_target": reached,
                "collision": collision,
                "steps": self.steps,
            },
        )

    def render_array(self) -> np.ndarray:
        """
        Encodes the current grid as integers:
            0 empty
            1 obstacle
            2 target
            3 robot
        """
        assert self.grid is not None and self.robot_pos is not None and self.target_pos is not None
        canvas = self.grid.copy()
        tr, tc = self.target_pos
        rr, rc = self.robot_pos
        canvas[tr, tc] = 2
        canvas[rr, rc] = 3
        return canvas

    def _shortest_path_length(self, start: tuple[int, int], goal: tuple[int, int]) -> int | None:
        from collections import deque

        queue = deque([(start, 0)])
        visited = {start}

        while queue:
            current, dist = queue.popleft()

            if current == goal:
                return dist

            for dr, dc in ACTION_DELTAS.values():
                nr, nc = current[0] + dr, current[1] + dc
                nxt = (nr, nc)

                if nxt not in visited and self._valid_cell(nr, nc):
                    visited.add(nxt)
                    queue.append((nxt, dist + 1))

        return None  # no path
