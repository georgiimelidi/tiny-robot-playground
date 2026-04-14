from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from robot_playground.env import GridWorldEnv
from robot_playground.policies import OptimalPathPolicy, MLPPolicyNet


def generate_dataset(num_samples: int = 15000) -> tuple[np.ndarray, np.ndarray]:
    env = GridWorldEnv(size=16, obstacle_prob=0.18, max_steps=80, seed=123)
    teacher = OptimalPathPolicy()

    observations = []
    actions = []

    while len(observations) < num_samples:
        obs = env.reset()
        done = False

        while not done and len(observations) < num_samples:
            action = teacher.act(obs, env=env)

            observations.append(obs.copy())
            actions.append(action)

            step_result = env.step(action)
            obs = step_result.observation
            done = step_result.done

    return np.array(observations, dtype=np.float32), np.array(actions, dtype=np.int64)


def main() -> None:
    X, y = generate_dataset(num_samples=5000)

    model = MLPPolicyNet()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    X_tensor = torch.tensor(X)
    y_tensor = torch.tensor(y)

    batch_size = 64
    epochs = 20

    model.train()
    for epoch in range(epochs):
        indices = torch.randperm(len(X_tensor))
        X_epoch = X_tensor[indices]
        y_epoch = y_tensor[indices]

        losses = []
        for i in range(0, len(X_epoch), batch_size):
            xb = X_epoch[i : i + batch_size]
            yb = y_epoch[i : i + batch_size]

            logits = model(xb)
            loss = criterion(logits, yb)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            losses.append(loss.item())

        print(f"Epoch {epoch + 1:02d} | loss={np.mean(losses):.4f}")

    output_dir = Path("artifacts")
    output_dir.mkdir(exist_ok=True)
    torch.save(model.state_dict(), output_dir / "neural_policy.pt")
    print("Saved model to artifacts/neural_policy.pt")


if __name__ == "__main__":
    main()