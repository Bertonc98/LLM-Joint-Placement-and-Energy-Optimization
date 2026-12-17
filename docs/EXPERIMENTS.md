# Running and customizing experiments

## Execution workflow

```mermaid
flowchart TD
    A[CLI entry point: __init__.main] --> B[cli.main parses run options]
    B --> C[runner.run_experiment]
    C --> D[Load experiment and solver YAML]
    D --> E[generator.generate_instance using kind YAML and next seed]
    E --> F[instances.Instance validates and stores model inputs]
    F --> G[milp.build_model with selected formulation]
    G --> H[Gurobi optimize]
    H --> I[Save instance, config snapshots, log, result, summary]
```

The regular `run` command follows this path. `rerun` starts at a saved instance
instead of generating one; both paths use the same model builder and solver.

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

Field-by-field references: [general experiment](EXPERIMENT_CONFIG.md),
[experiment kind](EXPERIMENT_KIND_CONFIG.md), and
[solver](SOLVER_CONFIG.md).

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

`instance_count` is the number of new instances generated per invocation. The
first invocation uses `start`, then increases by `step`; later invocations
continue from the largest seed already saved for that experiment kind. Thus,
running the same setup again appends instances instead of colliding with old
ones. To solve an existing instance again with the same seed, use `rerun`;
when its identical solve is already complete, the command skips it and reports
the existing run. Seeds are recorded with instances and passed to the generator.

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
- A `profile_source` choice: `ranges` requires the synthetic timing,
  optimizer-update, and communication ranges; `matrices` uses CSV or JSON
  matrix references instead, so those ranges are unnecessary. The instance
  generator parses the selected source into the common instance
  representation. Matrix axes and file-reference syntax remain to be defined
  before implementing the CSV/JSON reader.
- Named data centers and named GPU types within each center. These names
  identify infrastructure entries and associate profile data with them.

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

The `rerun` command targets one existing instance and keeps its seed/data. If
the same solver, formulation, and code already completed for it, the run is
skipped and the existing run ID is shown. To generate fresh instances instead,
invoke `run`; it uses the next seeds automatically.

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

## How saved IDs are formed

IDs are scoped by their parent folder, so a `run_id` is unique within one
solve's `runs/` directory, while the full path identifies it unambiguously.

| ID | Identifies | How it is derived |
|---|---|---|
| `kind_id` | One experiment-kind setup and generator version. | Slug of the YAML `name`, followed by the first 10 hexadecimal characters of SHA-256 over the normalized kind YAML plus generator version. Changing a kind field or generator version creates a different kind directory. |
| `instance_id` | One generated instance. | `instance-<generation-index>-seed-<seed>`, with a zero-padded index. The index increases within the kind, and the seed identifies the generator input. Imported instances use a filename-based slug, seed, and data-hash prefix. |
| `solve_id` | One solver/formulation settings combination for an instance. | Slug of the formulation plus the first 10 hexadecimal characters of SHA-256 over the solver backend and parameter mapping. The same solve ID can contain multiple run records if code or instance fingerprint changes. |
| `run_id` | One actual solver attempt. | UTC start timestamp (`YYYYMMDDTHHMMSSZ`) plus 8 random hexadecimal characters. It is not a sequence number. |
| `run_fingerprint` | Duplicate-detection key. | SHA-256 over instance ID and data hash, kind ID, formulation, solver settings, and source-code fingerprint. A matching completed run is skipped. |

The saved `run.json` also records solver and Python versions, parameters,
status, timestamps, and (for reruns) `parent_run_id`, which points to the run
from which the saved instance was selected. Hash suffix lengths are compact
directory labels; the full configuration snapshots and hashes in the JSON
records are the audit trail.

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
