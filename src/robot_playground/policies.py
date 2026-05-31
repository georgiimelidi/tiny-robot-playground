from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import heapq

import numpy as np
import torch
import torch.nn as nn


ACTION_TO_DELTA = {
    0: (-1, 0),   # up
    1: (1, 0),    # down
    2: (0, -1),   # left
    3: (0, 1),    # right
}

OPPOSITE_ACTION = {
    0: 1,
    1: 0,
    2: 3,
    3: 2,
}


class BasePolicy:
    def reset(self) -> None:
        pass

    def act(self, obs: np.ndarray, env=None) -> int:
        raise NotImplementedError

    def _valid_actions(self, env) -> list[int]:
        if env is None or env.robot_pos is None:
            return [0, 1, 2, 3]

        rr, rc = env.robot_pos
        valid_actions = []

        for action, (dr, dc) in ACTION_TO_DELTA.items():
            nr, nc = rr + dr, rc + dc
            if env._valid_cell(nr, nc):
                valid_actions.append(action)

        return valid_actions


@dataclass
class RandomPolicy(BasePolicy):
    seed: int | None = None
    last_action: int | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)

    def reset(self) -> None:
        self.last_action = None

    def act(self, obs: np.ndarray, env=None) -> int:
        valid_actions = self._valid_actions(env)
        if not valid_actions:
            return 0

        candidates = valid_actions

        if self.last_action is not None:
            reverse_action = OPPOSITE_ACTION[self.last_action]
            non_reverse = [a for a in valid_actions if a != reverse_action]
            if non_reverse:
                candidates = non_reverse

        action = int(self.rng.choice(candidates))
        self.last_action = action
        return action


class OptimalPathPolicy(BasePolicy):
    """
    Shortest-path planner using BFS.
    On this grid with unit-cost moves, this is optimal in number of steps.
    """

    def act(self, obs: np.ndarray, env=None) -> int:
        if env is None or env.grid is None or env.robot_pos is None or env.target_pos is None:
            return 0

        start = env.robot_pos
        goal = env.target_pos

        if start == goal:
            return 0

        queue = deque([start])
        parents: dict[tuple[int, int], tuple[tuple[int, int], int] | None] = {start: None}

        while queue:
            current = queue.popleft()

            if current == goal:
                break

            for action, (dr, dc) in ACTION_TO_DELTA.items():
                nr, nc = current[0] + dr, current[1] + dc
                nxt = (nr, nc)

                if nxt in parents:
                    continue

                if env._valid_cell(nr, nc):
                    parents[nxt] = (current, action)
                    queue.append(nxt)

        if goal not in parents:
            valid_actions = self._valid_actions(env)
            return valid_actions[0] if valid_actions else 0

        node = goal
        actions = []

        while parents[node] is not None:
            parent, action = parents[node]
            actions.append(action)
            node = parent

        actions.reverse()
        return actions[0] if actions else 0


class AStarPolicy(BasePolicy):
    """
    Shortest-path planner using A* search with a Manhattan-distance heuristic.
    The heuristic is admissible on this 4-connected unit-cost grid, so A* still
    returns an optimal path while usually expanding fewer cells than BFS.
    """

    def __init__(self) -> None:
        self.last_nodes_expanded = 0

    def reset(self) -> None:
        self.last_nodes_expanded = 0

    def act(self, obs: np.ndarray, env=None) -> int:
        if env is None or env.grid is None or env.robot_pos is None or env.target_pos is None:
            return 0

        start = env.robot_pos
        goal = env.target_pos

        if start == goal:
            return 0

        self.last_nodes_expanded = 0
        frontier: list[tuple[int, int, tuple[int, int]]] = []
        heapq.heappush(frontier, (self._heuristic(start, goal), 0, start))

        parents: dict[tuple[int, int], tuple[tuple[int, int], int] | None] = {start: None}
        costs: dict[tuple[int, int], int] = {start: 0}

        while frontier:
            _, current_cost, current = heapq.heappop(frontier)

            if current_cost != costs[current]:
                continue

            self.last_nodes_expanded += 1

            if current == goal:
                break

            for action, (dr, dc) in ACTION_TO_DELTA.items():
                nr, nc = current[0] + dr, current[1] + dc
                nxt = (nr, nc)

                if not env._valid_cell(nr, nc):
                    continue

                new_cost = current_cost + 1
                if new_cost >= costs.get(nxt, 1_000_000_000):
                    continue

                costs[nxt] = new_cost
                parents[nxt] = (current, action)
                priority = new_cost + self._heuristic(nxt, goal)
                heapq.heappush(frontier, (priority, new_cost, nxt))

        if goal not in parents:
            valid_actions = self._valid_actions(env)
            return valid_actions[0] if valid_actions else 0

        node = goal
        actions = []

        while parents[node] is not None:
            parent, action = parents[node]
            actions.append(action)
            node = parent

        actions.reverse()
        return actions[0] if actions else 0

    @staticmethod
    def _heuristic(pos: tuple[int, int], goal: tuple[int, int]) -> int:
        return abs(pos[0] - goal[0]) + abs(pos[1] - goal[1])


class MLPPolicyNet(nn.Module):
    def __init__(self, input_dim: int = 8, hidden_dim: int = 32, output_dim: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class NeuralPolicy(BasePolicy):
    model: nn.Module
    device: str = "cpu"
    avoid_reverse: bool = True
    last_action: int | None = field(default=None, init=False)

    def reset(self) -> None:
        self.last_action = None

    def act(self, obs: np.ndarray, env=None) -> int:
        self.model.eval()

        with torch.no_grad():
            x = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            logits = self.model(x).squeeze(0).cpu().numpy()

        valid_actions = self._valid_actions(env)
        if not valid_actions:
            return 0

        masked_logits = np.full(4, -1e9, dtype=np.float32)
        for action in valid_actions:
            masked_logits[action] = logits[action]

        if self.avoid_reverse and self.last_action is not None:
            reverse_action = OPPOSITE_ACTION[self.last_action]
            non_reverse = [a for a in valid_actions if a != reverse_action]
            if non_reverse:
                masked_logits[reverse_action] = -1e9

        action = int(np.argmax(masked_logits))
        self.last_action = action
        return action
