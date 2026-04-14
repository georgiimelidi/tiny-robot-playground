# Tiny Robot Playground

A small 2D robot navigation environment to compare simple decision-making strategies.

The goal is straightforward: a robot must reach a target on a grid while avoiding obstacles.  
We compare three policies with very different levels of information and reasoning.

---

## 🎥 Demo

All policies operate on the **same grid, same start, same target**.

![Comparison](assets/one_grid_three_robots_seed260.gif)

All policies solve the same task but exhibit very different behaviors and efficiency.

---

## 🧠 Policies

### Smart Random
A simple baseline:
- chooses randomly among valid moves
- avoids immediate backtracking

---

### Optimal Path
A shortest-path planner using BFS:
- has access to the full grid
- computes an optimal path to the target

---

### Neural Policy
A small neural network trained via imitation learning:
- only observes local information
- learns to mimic the optimal policy
- implemented in PyTorch

---

## 🧩 Environment

- 2D grid world  
- obstacles randomly generated  
- guaranteed reachable target  
- configurable difficulty via:
  - grid size  
  - obstacle density  
  - minimum start-to-target distance  

---

## 📊 Evaluation

We compare policies using:
- success rate  
- number of steps  
- collisions  
- reward  

---

## 🚀 Quick Start

### Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### Run evaluation

```bash
robot-playground --policy optimal --episodes 50
robot-playground --policy random --episodes 50
robot-playground --policy neural --episodes 50
```

### Train the neural policy

```bash
python scripts/train_neural.py
```

### Generate comparison GIF

```bash
python scripts/compare_on_one_grid.py
```

---

## 🛠 Project Structure

```text
src/robot_playground/
    env.py          # grid world
    policies.py     # random / optimal / neural
    eval.py         # evaluation loop
    viz.py          # visualization

scripts/
    train_neural.py
    compare_on_one_grid.py
    find_good_seeds.py

tests/
    test_env.py
    test_eval.py
```

---

## 💡 Notes

- The neural policy uses **normalized coordinates**, allowing it to generalize across grid sizes.  
- The comparison GIF uses a fixed seed to ensure a fair side-by-side evaluation.  
- The optimal policy has full knowledge of the environment, while the neural policy operates with limited local observations.  

---

## © Author

Melidi Georgii, 2026

This project is released under the MIT License.
