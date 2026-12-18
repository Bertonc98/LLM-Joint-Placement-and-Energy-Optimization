# General experiment configuration

This file controls a batch of generated instances. Example:
[`synthetic-study.yaml`](../configs/experiments/synthetic-study.yaml).

| Field | Meaning |
|---|---|
| `name` | Human-readable experiment name; used to group its saved runs. |
| `experiment_kind` | Path to the experiment-kind YAML, relative to this file. |
| `instance_count` | Number of new instances to generate each time `run` is invoked. |
| `seed_policy.start` | Seed for the first generated instance in a new experiment folder. |
| `seed_policy.step` | Amount added to get the next seed. Later invocations continue after the largest saved seed. |
| `output_directory` | Root directory for saved instances, logs, and results; relative to this file. Defaults to `../../experiments`. |

The first invocation uses `start`, then adds `step` per instance. Each later
invocation generates `instance_count` more instances using seeds after the
largest saved seed, so running the same batch configuration appends new cases.
To solve an existing instance again, use the explicit `rerun` command; an
identical completed solve is skipped and reported as such.
