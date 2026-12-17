# Joint Placement and Energy Optimization

This project implements the energy-aware joint placement and parallelization
MILP described in `JPASE-SOTA.pdf`. The model assigns ordered transformer
layers to contiguous pipeline stages, selects heterogeneous GPU and tensor
parallel configurations, enforces memory and iteration-time limits, and
minimizes estimated iteration energy.

The first implementation uses the full linearization in Section VIII, the
paper's LLaMA-style memory profile, and GurobiPy/Gurobi. A seeded synthetic
generator creates example inputs; its timing and communication data are for
workflow development, not hardware performance claims. The Colab memory loader
is only a stub.

## Run an experiment

Install the project and run the included synthetic study:

```sh
uv sync
uv run llm-joint-placement-and-energy-optimization run \
  --experiment configs/experiments/synthetic-study.yaml \
  --solver-config configs/solvers/gurobi-default.yaml \
  --formulation full-linearization
```

Gurobi requires a valid license. Runs, configurations, logs, instances, and
results are saved under `experiments/`. Run and customization details are in
[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Validate and visualize a saved solution

`SolutionValidator` reloads the coefficients from an `instance.json`, checks
the saved `result.json` against the placement, communication, time, memory,
capacity, and energy constraints, and logs each check. Pass either the JSON
files or their containing directories:

```python
from llm_joint_placement_and_energy_optimization.solution_validator import (
    SolutionValidator,
)

validator = SolutionValidator("path/to/instance", "path/to/run")
valid = validator.validate()
validator.visualize_placement("placement.png")
```

The diagram maps data centers and GPU types and marks the stage endpoints,
forward path, and backward path. Instances do not store physical network
coordinates, so this is a logical network view.
