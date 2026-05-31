# Tiny Robot Playground

A small Python playground for comparing navigation policies in a 2D grid world.

The setup is intentionally simple: a robot starts somewhere on a grid, a target is placed somewhere else, and obstacles block some cells. The interesting part is watching different policies solve the same world in different ways.

![Four-policy comparison](assets/one_grid_four_robots_seed851.gif)

In the demo above, all policies use the same grid, start, and target. BFS and A* both find an optimal path, but they can still choose different routes when there are multiple shortest paths.

## Policies

### Smart Random

A baseline policy. It chooses among valid moves at random and avoids immediately undoing its previous move when it has another option.

### Optimal Path, BFS

A shortest-path planner using breadth-first search. Since every move has the same cost, BFS gives an optimal path in number of steps. It has full access to the grid.

### A* Search

A heuristic shortest-path planner using Manhattan distance. On this 4-connected unit-cost grid, the heuristic is admissible, so A* still finds an optimal path. It also reports how many search nodes it expanded, which makes it useful for comparing search effort, not just final path length.

Reference: Hart, Nilsson, and Raphael, "A Formal Basis for the Heuristic Determination of Minimum Cost Paths" (1968).

### Neural Policy

A small PyTorch MLP trained by imitation learning. It observes normalized robot and target coordinates plus four local free-space flags. During action selection, invalid moves are masked out.

This is not meant to be a state-of-the-art robotics model. It is more of a compact experiment: can a tiny network imitate the planner well enough on these generated grids?

## What Gets Measured

The evaluation loop reports:

- success rate
- average number of steps
- average reward
- average collisions
- average expanded search nodes, for policies that expose that metric

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

After installing with `pip install -e`, the `robot-playground` command should be available.

## Run A Policy

```bash
robot-playground --policy random --episodes 50
robot-playground --policy optimal --episodes 50
robot-playground --policy astar --episodes 50
robot-playground --policy neural --episodes 50
```

If you have not installed the package yet, use:

```bash
PYTHONPATH=src python -m robot_playground.cli --policy astar --episodes 50
```

## Train The Neural Policy

```bash
python scripts/train_neural.py
```

This writes the model checkpoint to:

```text
artifacts/neural_policy.pt
```

The neural policy will refuse to run from the CLI if that checkpoint is missing.

## Make A Comparison GIF

Generate the default four-policy GIF:

```bash
python scripts/compare_on_one_grid.py
```

Generate a specific seed:

```bash
python scripts/compare_on_one_grid.py --seed 851 --output assets/one_grid_four_robots_seed851.gif
```

Seed `851` is currently a nice example because BFS and A* take different optimal paths with the same path length.

## Find Better Demo Seeds

The repository includes a helper for finding seeds where BFS and A* choose different shortest paths:

```bash
python scripts/find_interesting_seeds.py --stop 1500 --top 20
```

The ranking favors examples where the BFS and A* paths differ more visibly. A `*` in the output means that policy timed out before reaching the target.

## Project Layout

```text
src/robot_playground/
    env.py          # grid world
    policies.py     # random, BFS, A*, neural
    eval.py         # rollout and metrics
    viz.py          # GIF helpers

scripts/
    train_neural.py
    compare_on_one_grid.py
    compare_policies.py
    find_good_seeds.py
    find_interesting_seeds.py

tests/
    test_env.py
    test_eval.py
    test_policies.py
```

## Tests

```bash
pytest -q
```

## Notes

- The grid generator retries until it finds a reachable start/target pair with the requested minimum distance.
- BFS and A* are privileged planners: they can inspect the full grid.
- The neural policy sees a compact observation vector and uses action masking to avoid invalid moves.
- BFS and A* can have the same optimal path length but different-looking paths because tie-breaking differs when several shortest paths exist.

## License

MIT License. See [LICENSE](LICENSE).
