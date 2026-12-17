# Running and customizing experiments

## Install and run

From the repository root, install the locked dependencies and launch the sample
study:

```sh
uv sync
uv run llm-joint-placement-and-energy-optimization run \
  --experiment configs/experiments/synthetic-study.yaml \
  --solver-config configs/solvers/gurobi-default.yaml \
  --formulation full-linearization
```

The project requires Python 3.14 or newer and a usable Gurobi license. The
sample uses small dimensions so it can also run with Gurobi's restricted
license. Its generated timing and communication profiles are synthetic and
must not be treated as calibrated hardware measurements.

## Configuration files

An experiment uses three inputs. Paths below are relative to the configuration
file that contains them, except the command-line paths, which are relative to
the current working directory.

### General experiment

`configs/experiments/synthetic-study.yaml` sets the experiment name, number of
distinct instances, seed sequence, experiment-kind file, and output directory.

```yaml
name: synthetic-llama-study
experiment_kind: ../experiment-kinds/synthetic-llama.yaml
instance_count: 3
seed_policy:
  start: 41000
  step: 1
output_directory: ../../experiments
```

Instance `i` (starting at 1) uses seed `start + (i - 1) * step`. Increase
`instance_count` to add cases. Re-running the same setup regenerates the same
seeded cases; completed identical solves are skipped. Seeds are recorded with
instances and are passed to the generator.

### Experiment kind

The experiment-kind YAML defines instance setup, not how it is solved. It
contains:

- `memory_profile`: initially `llama`, using the LLaMA-style equations in the
  paper. This setting belongs to the experiment kind; it is not a command-line
  option. Other profiles are not implemented yet.
- `workload`: candidate stage and layer counts, batch size, allowed
  microbatch tiers, sequence/model dimensions, parameter counts, and the
  iteration deadline. Every tier must divide the batch size.
- `infrastructure`: data-center names, GPU types, per-center GPU counts,
  per-GPU memory and power, candidate TP degrees, and GPUs per TP group.
- Synthetic timing ranges for each GPU type and direction, TP speedup factors,
  optimizer-update duration ranges, and same-center/cross-center communication
  delay ranges.

See [`configs/experiment-kinds/synthetic-llama.yaml`](../configs/experiment-kinds/synthetic-llama.yaml)
for the complete first example. Every time range is `[minimum, maximum]` in
seconds. For each profile, the generator samples an intercept and per-sample
layer/boundary costs. It multiplies per-sample costs by the selected
microbatch size and divides by the configured TP speedup. It samples one
coefficient for each layer, direction, GPU configuration, and tier. Optimizer
duration ranges are scaled by the same TP speedup. Communication delays are
sampled for each ordered pair of center/GPU types. The seed makes all these
draws reproducible.

The generator is a deliberately synthetic input source. Its ranges and simple
scaling rules are assumptions for exercising the model and experiment flow;
replace them with measured profiles before drawing performance conclusions.

### Solver and formulation

The solver YAML selects GurobiPy/Gurobi and passes its native parameter names
under `parameters`. For example:

```yaml
name: gurobi-default
backend: gurobi
parameters:
  OutputFlag: 1
  TimeLimit: 120
  MIPGap: 0.01
```

The run command selects the formulation separately. Only `full-linearization`
is currently supported. The runner manages Gurobi's `LogFile` parameter so
each run's log is written to its own output directory; do not set `LogFile` in
the solver YAML.

## Rerun and duplicate behavior

The same generated instance can be solved with different settings:

```sh
uv run llm-joint-placement-and-energy-optimization rerun \
  --instance-dir experiments/synthetic-llama-study/kinds/<kind-id>/instances/<instance-id> \
  --solver-config configs/solvers/gurobi-default.yaml \
  --formulation full-linearization
```

The rerun reads the saved instance and its configuration snapshots. It does
not regenerate or replace the instance. A different solver configuration or
formulation gets a different solve ID. If the same instance, experiment-kind
settings, formulation, solver settings, and source code have a completed run,
the runner skips it. Failed attempts can be retried; infeasible and time-limit
terminations are recorded as completed solver attempts and are skipped on an
identical rerun.

To import and solve one canonical `instance.json` file under an experiment
setup, use `run-instance`:

```sh
uv run llm-joint-placement-and-energy-optimization run-instance \
  --experiment configs/experiments/synthetic-study.yaml \
  --instance-file /path/to/instance.json \
  --solver-config configs/solvers/gurobi-default.yaml \
  --formulation full-linearization
```

The saved instance's generation parameters must match the selected
experiment-kind YAML. The command copies the instance into the experiment
record tree, verifies its data hash on later use, and solves it without calling
the generator.

An instance directory contains a descriptor with its generation index, seed,
generator version, generation parameters, and a hash of the instance data. The
instance ID combines the index and seed, for example
`instance-0007-seed-41006`. Regenerate using the saved seed and parameters with
the same generator version, then compare the data hash to verify the result.

## Saved results

```text
experiments/<experiment-name>/
  kinds/<kind-id>/
    instances/<instance-id>/
      descriptor.json
      instance.json
      solves/<solve-id>/
        runs/<run-id>/
          configs/        resolved input snapshots and run options
          run.json        status, IDs, solver, and source-code fingerprint
          result.json     solver status and solution when available
          summary.md      short human-readable result
          solver.log      Gurobi log
```

Solutions record the selected layer-to-stage assignment, endpoint and TP
choices, microbatch tier, memory use, iteration time, and energy breakdown.
Memory inputs and saved solution memory use are in bytes; the MILP rescales
memory values internally to improve numerical conditioning.
Infeasible, failed, and time-limited attempts retain their status and available
solver details. Each run is immutable; its configuration snapshots make later
edits to YAML files harmless to earlier records.

## Instance data and memory loader

`src/llm_joint_placement_and_energy_optimization/generator.py` is the current
seeded synthetic generator. Its input interface is the experiment-kind YAML;
replace or extend this generator when a validated data-generation method is
available.

`memory_source.py` defines a stub for future Colab-derived memory data. It does
not read, execute, or modify the linked notebook. The initial model computes
memory using the paper's LLaMA profile.
