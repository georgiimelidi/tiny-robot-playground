import numpy as np
import pytest

from robot_playground.cli import build_policy
from robot_playground.env import GridWorldEnv
from robot_playground.policies import AStarPolicy, OptimalPathPolicy


def make_fixed_env() -> GridWorldEnv:
    env = GridWorldEnv(size=5, obstacle_prob=0.0, max_steps=20, seed=0)
    env.grid = np.array(
        [
            [0, 0, 0, 0, 0],
            [1, 1, 1, 1, 0],
            [0, 0, 0, 0, 0],
            [0, 1, 1, 1, 1],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.int8,
    )
    env.robot_pos = (0, 0)
    env.target_pos = (4, 4)
    env.steps = 0
    return env


def run_fixed_episode(env: GridWorldEnv, policy) -> dict[str, int | bool]:
    policy.reset()
    obs = env._get_obs()
    done = False
    steps = 0
    nodes_expanded = 0
    success = False

    while not done:
        action = policy.act(obs, env=env)
        result = env.step(action)
        obs = result.observation
        done = result.done
        steps += 1
        nodes_expanded += int(getattr(policy, "last_nodes_expanded", 0))
        success = bool(result.info["reached_target"])

    return {
        "success": success,
        "steps": steps,
        "nodes_expanded": nodes_expanded,
    }


def test_astar_finds_same_shortest_path_length_as_bfs():
    bfs_env = make_fixed_env()
    astar_env = make_fixed_env()

    bfs_result = run_fixed_episode(bfs_env, OptimalPathPolicy())
    astar_result = run_fixed_episode(astar_env, AStarPolicy())

    assert bfs_result["success"]
    assert astar_result["success"]
    assert astar_result["steps"] == bfs_result["steps"]
    assert astar_result["nodes_expanded"] > 0


def test_cli_refuses_missing_neural_checkpoint(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    with pytest.raises(FileNotFoundError, match="train_neural.py"):
        build_policy("neural")
