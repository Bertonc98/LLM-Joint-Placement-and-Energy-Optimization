"""Gurobi implementation of the paper's full linearized MILP."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any

import gurobipy as gp  # type: ignore[reportMissingImports]
from gurobipy import GRB  # type: ignore[reportMissingImports]

from .instances import Instance
from .memory import block_activation_per_gpu, block_state_per_gpu, memory_upper_bound

_MEMORY_SCALE_BYTES = 1_000_000_000.0


@dataclass(slots=True)
class BuiltModel:
    model: gp.Model
    instance: Instance
    variables: dict[str, Any]
    memory_bound: float


def gurobi_version() -> str:
    """Return the active Gurobi version string for run metadata."""
    return ".".join(str(part) for part in gp.gurobi.version())


def build_model(
    instance: Instance, formulation: str = "full-linearization"
) -> BuiltModel:
    """Build the complete MILP from a validated fixed instance."""
    if formulation != "full-linearization":
        raise ValueError(f"Unsupported formulation: {formulation!r}.")
    instance.validate()
    model = gp.Model("joint_placement_energy")
    model.Params.OutputFlag = 0

    stages = range(instance.stage_count)
    layers = range(instance.layer_count)
    tiers = instance.microbatch_tiers
    configs = instance.configurations
    max_time = instance.max_iteration_time_s
    memory_bound = memory_upper_bound(instance)
    memory_relaxation = (
        max(
            0.0,
            max(
                memory_bound - instance.memory_per_gpu[(d, g)]
                for d, g in product(instance.data_centers, instance.gpu_types)
            ),
        )
        / _MEMORY_SCALE_BYTES
    )

    y = model.addVars(
        instance.layer_count, instance.stage_count, vtype=GRB.BINARY, name="y"
    )
    x_keys = [(s, *c) for s in stages for c in configs]
    x = model.addVars(x_keys, vtype=GRB.BINARY, name="x")
    active = model.addVars(stages, vtype=GRB.BINARY, name="a")
    z = model.addVars(tiers, vtype=GRB.BINARY, name="z")

    u_keys = [(s, *c, k) for s in stages for c in configs for k in tiers]
    u = model.addVars(u_keys, vtype=GRB.BINARY, name="u")
    w_keys = [
        (j, s, *c, k) for j in layers for s in stages for c in configs for k in tiers
    ]
    w = model.addVars(w_keys, vtype=GRB.BINARY, name="w")
    xi_keys = [(s, *c) for s in stages for c in configs]
    xi = model.addVars(xi_keys, vtype=GRB.BINARY, name="xi")

    pair_keys = [
        (s, *c, *next_c)
        for s in range(instance.stage_count - 1)
        for c in configs
        for next_c in configs
    ]
    pair = model.addVars(pair_keys, vtype=GRB.BINARY, name="p")

    c_keys = [
        (direction, s, *c, k)
        for direction in ("forward", "backward")
        for s in stages
        for c in configs
        for k in tiers
    ]
    selected_time = model.addVars(c_keys, lb=0.0, ub=max_time, name="C")
    stage_time = {
        direction: model.addVars(stages, lb=0.0, ub=max_time, name=f"tau_{direction}")
        for direction in ("forward", "backward")
    }
    delta_forward = model.addVars(stages, lb=0.0, name="delta_forward")
    delta_backward = model.addVars(stages, lb=0.0, name="delta_backward")
    service = model.addVars(stages, lb=0.0, ub=max_time, name="service")
    theta = model.addVar(lb=0.0, ub=max_time, name="theta")
    tier_theta = model.addVars(tiers, lb=0.0, ub=max_time, name="tier_theta")
    stage_update = model.addVars(stages, lb=0.0, ub=max_time, name="stage_update")
    max_update = model.addVar(lb=0.0, ub=max_time, name="max_update")
    iteration_time = model.addVar(lb=0.0, ub=max_time, name="iteration_time")

    suffix_count: dict[tuple[int, int], gp.Var] = {}
    retained: dict[tuple[int, int], gp.Var] = {}
    threshold: dict[tuple[int, int, int], gp.Var] = {}
    for s in stages:
        suffix_bound = instance.stage_count - s
        for k in tiers:
            bound = min(k, suffix_bound)
            retained[(s, k)] = model.addVar(
                lb=0, ub=bound, vtype=GRB.INTEGER, name=f"q_{s}_{k}"
            )
            suffix_count[(s, k)] = model.addVar(
                lb=0, ub=suffix_bound, vtype=GRB.INTEGER, name=f"A_{s}_{k}"
            )
            for m_value in range(1, bound + 1):
                threshold[(s, k, m_value)] = model.addVar(
                    vtype=GRB.BINARY, name=f"h_{s}_{k}_{m_value}"
                )

    lambda_keys = [
        (j, s, *c, k) for j in layers for s in stages for c in configs for k in tiers
    ]
    retained_layer = model.addVars(lambda_keys, lb=0.0, name="lambda")
    stage_memory = model.addVars(
        stages, lb=0.0, ub=memory_bound / _MEMORY_SCALE_BYTES, name="stage_memory"
    )

    busy_keys = [(s, *c, k) for s in stages for c in configs for k in tiers]
    busy_contribution = model.addVars(busy_keys, lb=0.0, ub=max_time, name="busy_part")
    stage_busy = model.addVars(stages, lb=0.0, ub=max_time, name="stage_busy")
    stage_wait = model.addVars(stages, lb=0.0, ub=max_time, name="stage_wait")
    omega = model.addVars(xi_keys, lb=0.0, ub=max_time, name="omega")

    def _add_placement_constraints() -> None:
        for j in layers:
            model.addConstr(
                gp.quicksum(y[j, s] for s in stages) == 1, name=f"assign_layer_{j}"
            )
        for j in range(instance.layer_count - 1):
            model.addConstr(
                gp.quicksum(s * y[j, s] for s in stages)
                <= gp.quicksum(s * y[j + 1, s] for s in stages),
                name=f"layer_order_{j}",
            )
        for s in stages:
            layer_count = gp.quicksum(y[j, s] for j in layers)
            model.addConstr(active[s] <= layer_count, name=f"active_lower_{s}")
            model.addConstr(
                layer_count <= instance.layer_count * active[s], name=f"active_upper_{s}"
            )
            model.addConstr(
                gp.quicksum(x[(s, *c)] for c in configs) == 1, name=f"stage_endpoint_{s}"
            )
        model.addConstr(gp.quicksum(z[k] for k in tiers) == 1, name="one_microbatch_tier")

        for center, gpu_type in product(instance.data_centers, instance.gpu_types):
            model.addConstr(
                gp.quicksum(
                    instance.gpus_per_tp[t] * xi[(s, center, gpu_type, t)]
                    for s in stages
                    for t in instance.tp_degrees
                )
                <= instance.available_gpus[(center, gpu_type)],
                name=f"gpu_capacity_{_safe_name(center)}_{_safe_name(gpu_type)}",
            )


    def _add_configuration_constraints() -> None:
        for s in stages:
            for c in configs:
                for k in tiers:
                    u_key = (s, *c, k)
                    x_var = x[(s, *c)]
                    model.addConstr(
                        u[u_key] <= active[s], name=f"u_active_{s}_{_config_id(c)}_{k}"
                    )
                    model.addConstr(
                        u[u_key] <= x_var, name=f"u_endpoint_{s}_{_config_id(c)}_{k}"
                    )
                    model.addConstr(
                        u[u_key] <= z[k], name=f"u_tier_{s}_{_config_id(c)}_{k}"
                    )
                    model.addConstr(
                        u[u_key] >= active[s] + x_var + z[k] - 2,
                        name=f"u_lower_{s}_{_config_id(c)}_{k}",
                    )
                    for j in layers:
                        w_key = (j, s, *c, k)
                        y_var = y[j, s]
                        model.addConstr(
                            w[w_key] <= y_var, name=f"w_layer_{j}_{s}_{_config_id(c)}_{k}"
                        )
                        model.addConstr(
                            w[w_key] <= x_var,
                            name=f"w_endpoint_{j}_{s}_{_config_id(c)}_{k}",
                        )
                        model.addConstr(
                            w[w_key] <= z[k], name=f"w_tier_{j}_{s}_{_config_id(c)}_{k}"
                        )
                        model.addConstr(
                            w[w_key] >= y_var + x_var + z[k] - 2,
                            name=f"w_lower_{j}_{s}_{_config_id(c)}_{k}",
                        )
                model.addConstr(
                    xi[(s, *c)] == gp.quicksum(u[(s, *c, k)] for k in tiers),
                    name=f"active_config_{s}_{_config_id(c)}",
                )


    def _add_transition_constraints() -> None:
        for s in range(instance.stage_count - 1):
            for c in configs:
                for next_c in configs:
                    p_key = (s, *c, *next_c)
                    left = x[(s, *c)]
                    right = x[(s + 1, *next_c)]
                    model.addConstr(
                        pair[p_key] <= left, name=f"p_left_{_config_id((s, *c, *next_c))}"
                    )
                    model.addConstr(
                        pair[p_key] <= right, name=f"p_right_{_config_id((s, *c, *next_c))}"
                    )
                    model.addConstr(
                        pair[p_key] >= left + right - 1,
                        name=f"p_lower_{_config_id((s, *c, *next_c))}",
                    )
            forward_terms = []
            backward_terms = []
            for c in configs:
                d, g, _ = c
                for next_c in configs:
                    e, f, _ = next_c
                    p_var = pair[(s, *c, *next_c)]
                    forward_terms.append(
                        instance.communication_delays[(d, e, g, f)] * p_var
                    )
                    backward_terms.append(
                        instance.communication_delays[(e, d, f, g)] * p_var
                    )
            model.addConstr(
                delta_forward[s] == gp.quicksum(forward_terms), name=f"forward_delay_{s}"
            )
            model.addConstr(
                delta_backward[s] == gp.quicksum(backward_terms), name=f"backward_delay_{s}"
            )
        model.addConstr(
            delta_forward[instance.stage_count - 1] == 0, name="forward_delay_after_last"
        )
        model.addConstr(
            delta_backward[instance.stage_count - 1] == 0, name="backward_delay_after_last"
        )


    def _add_timing_constraints() -> None:
        for direction in ("forward", "backward"):
            for s in stages:
                terms = []
                for c in configs:
                    for k in tiers:
                        profile = instance.timing_profiles[(*c, k, direction)]
                        terms.append(
                            profile.intercept_s * u[(s, *c, k)]
                            + gp.quicksum(
                                profile.per_layer_s[j] * w[(j, s, *c, k)] for j in layers
                            )
                            + profile.input_boundary_s * w[(0, s, *c, k)]
                            + profile.output_boundary_s
                            * w[(instance.layer_count - 1, s, *c, k)]
                        )
                        model.addConstr(
                            selected_time[(direction, s, *c, k)] == terms[-1],
                            name=f"selected_time_{direction}_{s}_{_config_id(c)}_{k}",
                        )
                model.addConstr(
                    stage_time[direction][s]
                    == gp.quicksum(
                        selected_time[(direction, s, *c, k)] for c in configs for k in tiers
                    ),
                    name=f"stage_time_{direction}_{s}",
                )


    def _add_iteration_constraints() -> None:
        for s in stages:
            service_terms = (
                stage_time["forward"][s]
                + stage_time["backward"][s]
                + delta_forward[s]
                + delta_backward[s]
            )
            if s > 0:
                service_terms += delta_forward[s - 1] + delta_backward[s - 1]
            model.addConstr(service[s] == service_terms, name=f"stage_service_{s}")
            model.addConstr(theta >= service[s], name=f"bottleneck_{s}")

        for k in tiers:
            model.addConstr(tier_theta[k] <= max_time * z[k], name=f"tier_theta_upper_{k}")
            model.addConstr(tier_theta[k] <= theta, name=f"tier_theta_le_theta_{k}")
            model.addConstr(
                tier_theta[k] >= theta - max_time * (1 - z[k]),
                name=f"tier_theta_lower_{k}",
            )

        for s in stages:
            update_terms = [
                instance.optimizer_update_s[c] * u[(s, *c, k)]
                for c in configs
                for k in tiers
            ]
            model.addConstr(
                stage_update[s] == gp.quicksum(update_terms), name=f"stage_update_{s}"
            )
            model.addConstr(max_update >= stage_update[s], name=f"max_update_{s}")

        model.addConstr(
            iteration_time
            == gp.quicksum(
                stage_time["forward"][s] + stage_time["backward"][s] for s in stages
            )
            + gp.quicksum(
                delta_forward[s] + delta_backward[s]
                for s in range(instance.stage_count - 1)
            )
            + gp.quicksum((k - 1) * tier_theta[k] for k in tiers)
            + max_update,
            name="iteration_time_definition",
        )


    def _add_retained_layer_constraints() -> None:
        for s in stages:
            suffix = gp.quicksum(active[r] for r in range(s, instance.stage_count))
            for k in tiers:
                retained_bound = min(k, instance.stage_count - s)
                model.addConstr(
                    suffix_count[(s, k)] == suffix, name=f"suffix_count_{s}_{k}"
                )
                for m_value in range(1, retained_bound + 1):
                    h = threshold[(s, k, m_value)]
                    model.addConstr(
                        suffix_count[(s, k)] >= m_value * h,
                        name=f"threshold_lower_{s}_{k}_{m_value}",
                    )
                    model.addConstr(
                        suffix_count[(s, k)]
                        <= m_value - 1 + (instance.stage_count - s - m_value + 1) * h,
                        name=f"threshold_upper_{s}_{k}_{m_value}",
                    )
                model.addConstr(
                    retained[(s, k)]
                    == gp.quicksum(
                        threshold[(s, k, m_value)]
                        for m_value in range(1, retained_bound + 1)
                    ),
                    name=f"retained_count_{s}_{k}",
                )
                for j in layers:
                    for c in configs:
                        lam = retained_layer[(j, s, *c, k)]
                        w_var = w[(j, s, *c, k)]
                        q_var = retained[(s, k)]
                        model.addConstr(
                            lam <= retained_bound * w_var,
                            name=f"lambda_upper_w_{j}_{s}_{_config_id(c)}_{k}",
                        )
                        model.addConstr(
                            lam <= q_var,
                            name=f"lambda_upper_q_{j}_{s}_{_config_id(c)}_{k}",
                        )
                        model.addConstr(
                            lam >= q_var - retained_bound * (1 - w_var),
                            name=f"lambda_lower_{j}_{s}_{_config_id(c)}_{k}",
                        )


    def _add_memory_constraints() -> None:
        memory_expression: dict[int, gp.LinExpr] = {}
        for s in stages:
            pieces = []
            for c in configs:
                _, _, tp_degree = c
                for k in tiers:
                    b_micro = instance.batch_size / k
                    w_sum = gp.quicksum(w[(j, s, *c, k)] for j in layers)
                    lambda_sum = gp.quicksum(retained_layer[(j, s, *c, k)] for j in layers)
                    boundary = (
                        18
                        * instance.model_dimension
                        * instance.vocabulary_size
                        / tp_degree
                        * (w[(0, s, *c, k)] + 2 * w[(instance.layer_count - 1, s, *c, k)])
                        + 9
                        * b_micro
                        * instance.sequence_length
                        * retained_layer[(0, s, *c, k)]
                        + b_micro
                        * instance.sequence_length
                        * (
                            (
                                4 * instance.model_dimension
                                + 6 * instance.vocabulary_size
                                + 4
                            )
                            / tp_degree
                            + 9
                        )
                        * retained_layer[(instance.layer_count - 1, s, *c, k)]
                    ) / _MEMORY_SCALE_BYTES
                    pieces.append(
                        block_state_per_gpu(instance, tp_degree)
                        / _MEMORY_SCALE_BYTES
                        * w_sum
                        + block_activation_per_gpu(instance, b_micro, tp_degree)
                        / _MEMORY_SCALE_BYTES
                        * lambda_sum
                        + boundary
                    )
            memory_expression[s] = gp.quicksum(pieces)
            model.addConstr(
                stage_memory[s] == memory_expression[s], name=f"memory_definition_{s}"
            )
            for d in instance.data_centers:
                for g in instance.gpu_types:
                    placed = gp.quicksum(x[(s, d, g, t)] for t in instance.tp_degrees)
                    model.addConstr(
                        stage_memory[s]
                        <= instance.memory_per_gpu[(d, g)] / _MEMORY_SCALE_BYTES
                        + memory_relaxation * (1 - placed),
                        name=f"memory_capacity_{s}_{_safe_name(d)}_{_safe_name(g)}",
                    )


    def _add_energy_constraints() -> None:
        for s in stages:
            busy_terms = []
            for c in configs:
                for k in tiers:
                    computation = (
                        selected_time[("forward", s, *c, k)]
                        + selected_time[("backward", s, *c, k)]
                    )
                    model.addConstr(
                        busy_contribution[(s, *c, k)]
                        == k * computation + instance.optimizer_update_s[c] * u[(s, *c, k)],
                        name=f"busy_definition_{s}_{_config_id(c)}_{k}",
                    )
                    busy_terms.append(busy_contribution[(s, *c, k)])
            model.addConstr(
                stage_busy[s] == gp.quicksum(busy_terms), name=f"stage_busy_definition_{s}"
            )
            model.addConstr(
                stage_wait[s] == iteration_time - stage_busy[s],
                name=f"stage_wait_definition_{s}",
            )
            for c in configs:
                xi_var = xi[(s, *c)]
                model.addConstr(
                    omega[(s, *c)] <= max_time * xi_var,
                    name=f"omega_upper_xi_{s}_{_config_id(c)}",
                )
                model.addConstr(
                    omega[(s, *c)] <= iteration_time,
                    name=f"omega_upper_time_{s}_{_config_id(c)}",
                )
                model.addConstr(
                    omega[(s, *c)] >= iteration_time - max_time * (1 - xi_var),
                    name=f"omega_lower_{s}_{_config_id(c)}",
                )
                model.addConstr(
                    omega[(s, *c)]
                    >= gp.quicksum(busy_contribution[(s, *c, k)] for k in tiers),
                    name=f"wait_nonnegative_{s}_{_config_id(c)}",
                )

        model.addConstr(iteration_time <= max_time, name="iteration_deadline")

    _add_placement_constraints()
    _add_configuration_constraints()
    _add_transition_constraints()
    _add_timing_constraints()
    _add_iteration_constraints()
    _add_retained_layer_constraints()
    _add_memory_constraints()
    _add_energy_constraints()
    energy_terms = []
    for s in stages:
        for c in configs:
            total_busy = gp.quicksum(busy_contribution[(s, *c, k)] for k in tiers)
            tp_degree = c[2]
            energy_terms.append(
                instance.gpus_per_tp[tp_degree] * instance.busy_power_w[c] * total_busy
                + instance.gpus_per_tp[tp_degree]
                * instance.wait_power_w[c]
                * (omega[(s, *c)] - total_busy)
            )
    model.ModelSense = GRB.MINIMIZE
    model.setObjectiveN(
        gp.quicksum(energy_terms),
        index=0,
        priority=2,
        abstol=0.0,
        reltol=0.0,
        name="iteration_energy",
    )
    model.setObjectiveN(
        iteration_time,
        index=1,
        priority=1,
        abstol=0.0,
        reltol=0.0,
        name="iteration_time_tiebreak",
    )

    return BuiltModel(
        model=model,
        instance=instance,
        variables={
            "y": y,
            "x": x,
            "active": active,
            "z": z,
            "xi": xi,
            "stage_time": stage_time,
            "delta_forward": delta_forward,
            "delta_backward": delta_backward,
            "service": service,
            "theta": theta,
            "stage_update": stage_update,
            "max_update": max_update,
            "iteration_time": iteration_time,
            "stage_memory": stage_memory,
            "stage_busy": stage_busy,
            "stage_wait": stage_wait,
            "busy_contribution": busy_contribution,
            "retained": retained,
            "selected_time": selected_time,
        },
        memory_bound=memory_bound,
    )


def extract_solution(built: BuiltModel) -> dict[str, object] | None:
    """Convert a feasible incumbent to a JSON-ready result payload."""
    model = built.model
    if model.SolCount == 0:
        return None
    model.Params.ObjNumber = 0
    instance = built.instance
    variables = built.variables
    y = variables["y"]
    x = variables["x"]
    active = variables["active"]
    z = variables["z"]
    stage_time = variables["stage_time"]
    delta_forward = variables["delta_forward"]
    delta_backward = variables["delta_backward"]
    service = variables["service"]
    stage_update = variables["stage_update"]
    iteration_time = variables["iteration_time"]
    stage_memory = variables["stage_memory"]
    stage_busy = variables["stage_busy"]
    stage_wait = variables["stage_wait"]
    chosen_tier = next(k for k in instance.microbatch_tiers if z[k].X > 0.5)
    stage_results: list[dict[str, object]] = []
    energy_by_stage = []
    for s in range(instance.stage_count):
        c = next(c for c in instance.configurations if x[(s, *c)].X > 0.5)
        d, g, t = c
        stage_energy = (
            instance.gpus_per_tp[t]
            * (
                instance.busy_power_w[c] * stage_busy[s].X
                + instance.wait_power_w[c] * stage_wait[s].X
            )
            if active[s].X > 0.5
            else 0.0
        )
        energy_by_stage.append(stage_energy)
        stage_results.append(
            {
                "stage": s + 1,
                "active": active[s].X > 0.5,
                "layers": [
                    j + 1 for j in range(instance.layer_count) if y[j, s].X > 0.5
                ],
                "endpoint": {"data_center": d, "gpu_type": g, "tp_degree": t},
                "memory_per_gpu_bytes": stage_memory[s].X * _MEMORY_SCALE_BYTES,
                "forward_time_s": stage_time["forward"][s].X,
                "backward_time_s": stage_time["backward"][s].X,
                "service_time_s": service[s].X,
                "optimizer_update_s": stage_update[s].X,
                "busy_time_s": stage_busy[s].X,
                "waiting_time_s": stage_wait[s].X,
                "energy_j": stage_energy,
            }
        )
    return {
        "objective_energy_j": model.ObjNVal,
        "best_bound_j": None,
        "mip_gap": None,
        "iteration_time_s": iteration_time.X,
        "selected_microbatch_count": chosen_tier,
        "forward_communication_s": [
            delta_forward[s].X for s in range(instance.stage_count - 1)
        ],
        "backward_communication_s": [
            delta_backward[s].X for s in range(instance.stage_count - 1)
        ],
        "stages": stage_results,
        "energy_by_stage_j": energy_by_stage,
    }


def _safe_name(value: str) -> str:
    return "".join(char if char.isalnum() else "_" for char in value)


def _config_id(config: tuple[object, ...]) -> str:
    return "_".join(_safe_name(str(value)) for value in config)
