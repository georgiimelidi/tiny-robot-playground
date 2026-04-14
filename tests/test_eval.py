from robot_playground.env import GridWorldEnv
from robot_playground.eval import evaluate_policy
from robot_playground.policies import RandomPolicy


def test_evaluate_policy_returns_metrics():
    env = GridWorldEnv(size=6, obstacle_prob=0.1, max_steps=20, seed=0)
    policy = RandomPolicy(seed=0)

    metrics = evaluate_policy(env, policy, episodes=5)

    assert "success_rate" in metrics
    assert "avg_steps" in metrics
    assert "avg_reward" in metrics
    assert "avg_collisions" in metrics