# Solver configuration

Solver settings are independent of experiment-kind and instance-generation
settings. Example:
[`gurobi-default.yaml`](../configs/solvers/gurobi-default.yaml).

| Field | Meaning |
|---|---|
| `name` | Label recorded with each run. |
| `backend` | Solver backend; currently must be `gurobi`. |
| `parameters` | Mapping of native Gurobi parameter names to scalar values. |

For example, `TimeLimit` is measured in seconds and `MIPGap` is a relative
optimality gap. Consult Gurobi's parameter reference for other supported
parameters. The runner owns `LogFile` so each run gets a separate log; do not
set it in this file. The formulation is selected separately on the command
line (currently `full-linearization`).
