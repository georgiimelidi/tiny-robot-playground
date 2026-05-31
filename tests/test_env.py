import numpy as np
import pytest

from robot_playground.env import GridWorldEnv


def test_reset_returns_valid_observation():
    env = GridWorldEnv(size=6, obstacle_prob=0.1, max_steps=20, seed=0)
    obs = env.reset()

    assert isinstance(obs, np.ndarray)
    assert obs.shape == (8,)
    assert np.all(obs >= 0.0)
    assert np.all(obs <= 1.0)


def test_step_returns_expected_fields():
    env = GridWorldEnv(size=6, obstacle_prob=0.1, max_steps=20, seed=0)
    env.reset()
    result = env.step(0)

    assert result.observation.shape == (8,)
    assert isinstance(result.reward, float)
    assert isinstance(result.done, bool)
    assert "reached_target" in result.info
    assert "collision" in result.info


def test_reset_raises_when_constraints_are_impossible():
    env = GridWorldEnv(size=2, obstacle_prob=0.0, max_steps=20, seed=0)

    with pytest.raises(ValueError, match="Could not sample"):
        env.reset(min_distance=10, max_attempts=5)


def test_step_rejects_invalid_actions():
    env = GridWorldEnv(size=6, obstacle_prob=0.1, max_steps=20, seed=0)
    env.reset()

    with pytest.raises(ValueError, match="Invalid action"):
        env.step(99)
