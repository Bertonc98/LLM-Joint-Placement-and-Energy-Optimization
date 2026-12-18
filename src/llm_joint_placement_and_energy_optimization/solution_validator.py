"""Independent checks and placement visualization for saved MILP solutions."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from math import isclose
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt  # type: ignore[reportMissingImports]
from matplotlib.patches import FancyBboxPatch  # type: ignore[reportMissingImports]

from .instances import Configuration, Instance
from .memory import block_activation_per_gpu, block_state_per_gpu, memory_upper_bound

logger = logging.getLogger(__name__)
_MEMORY_SCALE_BYTES = 1_000_000_000.0


@dataclass(frozen=True, slots=True)
class ConstraintCheck:
    name: str
    passed: bool
    residual: float


class SolutionValidator:
    """Recompute the MILP constraints from a saved instance and solution.

    ``result`` may be the solution object returned by ``extract_solution`` or
    the complete ``result.json`` payload written by the experiment runner.
    """

    def __init__(
        self,
        instance: Instance | str | Path,
        result: dict[str, Any] | str | Path,
        tolerance: float = 1e-6,
    ) -> None:
        self.instance = _load_instance(instance)
        self.solution = _load_solution(result)
        if tolerance <= 0:
            raise ValueError("tolerance must be positive.")
        self.tolerance = tolerance
        self.checks: list[ConstraintCheck] = []

    @property
    def is_valid(self) -> bool:
        return bool(self.checks) and all(check.passed for check in self.checks)

    def validate(self) -> bool:
        """Check every reported constraint and log each result."""
        self.checks.clear()
        instance = self.instance
        solution = self.solution
        stages = solution["stages"]
        memory_bound = memory_upper_bound(instance)
        if len(stages) != instance.stage_count:
            raise ValueError("Solution stage count does not match the instance.")
        self._check(
            "one_microbatch_tier",
            solution["selected_microbatch_count"] in instance.microbatch_tiers,
        )
        tier = solution["selected_microbatch_count"]
        if tier not in instance.microbatch_tiers:
            logger.info("Validation summary: 0/%s constraints passed", len(self.checks))
            return False

        layer_stages: list[int] = []
        active = []
        endpoints: list[Configuration] = []
        for stage_index, stage in enumerate(stages):
            stage_number = stage_index + 1
            expected_active = bool(stage["layers"])
            self._check(
                f"active_stage_{stage_number}", bool(stage["active"]) == expected_active
            )
            layer_count = len(stage["layers"])
            self._check(
                f"active_lower_{stage_number}", not expected_active or layer_count >= 1
            )
            self._check(
                f"active_upper_{stage_number}",
                expected_active or layer_count == 0,
            )
            active.append(expected_active)
            layers = stage["layers"]
            self._check(
                f"layers_unique_stage_{stage_number}", len(layers) == len(set(layers))
            )
            self._check(
                f"layers_in_range_stage_{stage_number}",
                all(
                    isinstance(layer, int) and 1 <= layer <= instance.layer_count
                    for layer in layers
                ),
            )
            layer_stages.extend(layers)
            endpoint_data = stage["endpoint"]
            config = (
                endpoint_data["data_center"],
                endpoint_data["gpu_type"],
                endpoint_data["tp_degree"],
            )
            self._check(
                f"stage_endpoint_{stage_number}", config in instance.configurations
            )
            if config not in instance.configurations:
                raise ValueError(
                    f"Stage {stage_number} endpoint is not in the instance."
                )
            endpoints.append(config)

        for layer in range(1, instance.layer_count + 1):
            count = layer_stages.count(layer)
            self._check(f"assign_layer_{layer}", count == 1, residual=abs(count - 1))
        ordered = [
            next(i for i, stage in enumerate(stages) if layer in stage["layers"])
            for layer in range(1, instance.layer_count + 1)
            if layer in layer_stages
        ]
        for layer_index, (left, right) in enumerate(
            zip(ordered, ordered[1:], strict=False), 1
        ):
            self._check(
                f"layer_order_{layer_index}",
                left <= right,
                residual=max(0, left - right),
            )

        for center in instance.data_centers:
            for gpu_type in instance.gpu_types:
                used = sum(
                    instance.gpus_per_tp[config[2]]
                    for is_active, config in zip(active, endpoints, strict=True)
                    if is_active and config[:2] == (center, gpu_type)
                )
                capacity = instance.available_gpus[(center, gpu_type)]
                self._le(f"gpu_capacity_{center}_{gpu_type}", used, capacity)

        for s, (is_active, config) in enumerate(zip(active, endpoints, strict=True)):
            for candidate_center in instance.data_centers:
                for candidate_gpu in instance.gpu_types:
                    placed = int(
                        is_active and config[:2] == (candidate_center, candidate_gpu)
                    )
                    relaxation = max(
                        0.0,
                        memory_bound
                        - instance.memory_per_gpu[(candidate_center, candidate_gpu)],
                    )
                    self._le(
                        f"memory_capacity_{s + 1}_{candidate_center}_{candidate_gpu}",
                        self._stage_memory(s, tier, stages, endpoints),
                        instance.memory_per_gpu[(candidate_center, candidate_gpu)]
                        + relaxation * (1 - placed),
                    )

        for s in range(instance.stage_count):
            suffix_count = sum(active[s:])
            for candidate_tier in instance.microbatch_tiers:
                retained = min(candidate_tier, suffix_count)
                for threshold in range(
                    1, min(candidate_tier, instance.stage_count - s) + 1
                ):
                    threshold_value = int(suffix_count >= threshold)
                    self._check(
                        f"threshold_lower_{s + 1}_{candidate_tier}_{threshold}",
                        suffix_count >= threshold * threshold_value,
                    )
                    self._check(
                        f"threshold_upper_{s + 1}_{candidate_tier}_{threshold}",
                        suffix_count
                        <= threshold
                        - 1
                        + (instance.stage_count - s - threshold + 1) * threshold_value,
                    )
                self._eq(
                    f"retained_count_{s + 1}_{candidate_tier}",
                    retained,
                    min(candidate_tier, suffix_count),
                )
                for layer in range(1, instance.layer_count + 1):
                    for candidate in instance.configurations:
                        lambda_value = (
                            retained
                            if layer in stages[s]["layers"]
                            and endpoints[s] == candidate
                            and tier == candidate_tier
                            else 0
                        )
                        lambda_bound = min(candidate_tier, instance.stage_count - s)
                        w_value = int(lambda_value > 0)
                        name_suffix = (
                            f"{layer}_{s + 1}_{_config_id(candidate)}_{candidate_tier}"
                        )
                        self._le(
                            f"lambda_upper_w_{name_suffix}",
                            lambda_value,
                            lambda_bound * w_value,
                        )
                        self._le(
                            f"lambda_upper_q_{name_suffix}",
                            lambda_value,
                            retained,
                        )
                        self._ge(
                            f"lambda_lower_{name_suffix}",
                            lambda_value,
                            retained - lambda_bound * (1 - w_value),
                        )

        active_tier = tier
        for s, (is_active, config) in enumerate(zip(active, endpoints, strict=True)):
            for candidate in instance.configurations:
                selected_config = is_active and config == candidate
                tier_linked_u = sum(
                    int(selected_config and candidate_tier == tier)
                    for candidate_tier in instance.microbatch_tiers
                )
                self._check(
                    f"active_config_{s + 1}_{_config_id(candidate)}",
                    int(selected_config) == tier_linked_u,
                )
                for candidate_tier in instance.microbatch_tiers:
                    u_value = selected_config and candidate_tier == active_tier
                    for label, valid in (
                        ("u_active", not u_value or is_active),
                        ("u_endpoint", not u_value or config == candidate),
                        ("u_tier", not u_value or candidate_tier == tier),
                        (
                            "u_lower",
                            u_value
                            == (
                                is_active
                                and config == candidate
                                and candidate_tier == tier
                            ),
                        ),
                    ):
                        self._check(
                            f"{label}_{s + 1}_{_config_id(candidate)}_{candidate_tier}",
                            valid,
                        )
                    for layer in range(1, instance.layer_count + 1):
                        w_value = u_value and layer in stages[s]["layers"]
                        for label, valid in (
                            ("w_layer", not w_value or layer in stages[s]["layers"]),
                            ("w_endpoint", not w_value or config == candidate),
                            ("w_tier", not w_value or candidate_tier == tier),
                            (
                                "w_lower",
                                w_value
                                == (
                                    layer in stages[s]["layers"]
                                    and config == candidate
                                    and candidate_tier == tier
                                ),
                            ),
                        ):
                            self._check(
                                f"{label}_{layer}_{s + 1}_{_config_id(candidate)}_"
                                f"{candidate_tier}",
                                valid,
                            )

        forward = solution["forward_communication_s"]
        backward = solution["backward_communication_s"]
        self._check(
            "forward_communication_count", len(forward) == instance.stage_count - 1
        )
        self._check(
            "backward_communication_count", len(backward) == instance.stage_count - 1
        )
        if (
            len(forward) != instance.stage_count - 1
            or len(backward) != instance.stage_count - 1
        ):
            logger.info(
                "Validation summary: %s/%s constraints passed",
                sum(check.passed for check in self.checks),
                len(self.checks),
            )
            return False
        delays_forward: list[float] = []
        delays_backward: list[float] = []
        for s in range(instance.stage_count - 1):
            d, g, _ = endpoints[s]
            e, f, _ = endpoints[s + 1]
            forward_delay = instance.communication_delays[(d, e, g, f)]
            backward_delay = instance.communication_delays[(e, d, f, g)]
            delays_forward.append(forward_delay)
            delays_backward.append(backward_delay)
            for left_candidate in instance.configurations:
                for right_candidate in instance.configurations:
                    selected_pair = (
                        endpoints[s] == left_candidate
                        and endpoints[s + 1] == right_candidate
                    )
                    for label, valid in (
                        ("p_left", not selected_pair or endpoints[s] == left_candidate),
                        (
                            "p_right",
                            not selected_pair or endpoints[s + 1] == right_candidate,
                        ),
                        (
                            "p_lower",
                            selected_pair
                            == (
                                endpoints[s] == left_candidate
                                and endpoints[s + 1] == right_candidate
                            ),
                        ),
                    ):
                        self._check(
                            f"{label}_{s + 1}_"
                            f"{_config_id((*left_candidate, *right_candidate))}",
                            valid,
                        )
            self._eq(f"forward_delay_{s + 1}", forward[s], forward_delay)
            self._eq(f"backward_delay_{s + 1}", backward[s], backward_delay)

        stage_forward: list[float] = []
        stage_backward: list[float] = []
        stage_updates: list[float] = []
        computed_energy: list[float] = []
        for s, (stage, config) in enumerate(zip(stages, endpoints, strict=True)):
            layers = stage["layers"]
            _, _, tp = config
            times: dict[str, float] = {}
            for direction in ("forward", "backward"):
                stage_time = 0.0
                for candidate in instance.configurations:
                    for candidate_tier in instance.microbatch_tiers:
                        profile = instance.timing_profiles[
                            (*candidate, candidate_tier, direction)
                        ]
                        selected = (
                            active[s] and config == candidate and tier == candidate_tier
                        )
                        expected_time = profile.intercept_s if selected else 0.0
                        if selected:
                            expected_time += sum(
                                profile.per_layer_s[j - 1] for j in layers
                            )
                            if 1 in layers:
                                expected_time += profile.input_boundary_s
                            if instance.layer_count in layers:
                                expected_time += profile.output_boundary_s
                        if candidate == config and candidate_tier == tier:
                            stage_time += expected_time
                times[direction] = stage_time
                self._eq(
                    f"stage_time_{direction}_{s + 1}",
                    stage[f"{direction}_time_s"],
                    stage_time,
                )
            stage_forward.append(times["forward"])
            stage_backward.append(times["backward"])

            service = times["forward"] + times["backward"]
            if s < len(delays_forward):
                service += delays_forward[s] + delays_backward[s]
            if s > 0:
                service += delays_forward[s - 1] + delays_backward[s - 1]
            self._eq(f"stage_service_{s + 1}", stage["service_time_s"], service)
            self._le(
                f"stage_service_bound_{s + 1}", service, instance.max_iteration_time_s
            )

            update = instance.optimizer_update_s[config] if active[s] else 0.0
            stage_updates.append(update)
            self._eq(f"stage_update_{s + 1}", stage["optimizer_update_s"], update)
            self._le(
                f"stage_update_bound_{s + 1}", update, instance.max_iteration_time_s
            )

            memory = self._stage_memory(s, tier, stages, endpoints)
            self._eq(
                f"memory_definition_{s + 1}", stage["memory_per_gpu_bytes"], memory
            )
            self._le(f"stage_memory_bound_{s + 1}", memory, memory_bound)

            busy = (
                sum(tier * times[direction] for direction in ("forward", "backward"))
                + update
            )
            self._eq(f"stage_busy_definition_{s + 1}", stage["busy_time_s"], busy)
            self._le(f"stage_busy_bound_{s + 1}", busy, instance.max_iteration_time_s)
            total_time = solution["iteration_time_s"]
            waiting = total_time - busy
            self._ge(f"stage_wait_nonnegative_{s + 1}", waiting, 0.0)
            self._eq(f"stage_wait_definition_{s + 1}", stage["waiting_time_s"], waiting)
            self._le(
                f"stage_wait_bound_{s + 1}", waiting, instance.max_iteration_time_s
            )
            energy = (
                instance.gpus_per_tp[tp]
                * (
                    instance.busy_power_w[config] * busy
                    + instance.wait_power_w[config] * waiting
                )
                if active[s]
                else 0.0
            )
            computed_energy.append(energy)
            self._eq(f"stage_energy_{s + 1}", stage["energy_j"], energy)

        service_lower_bound = max(
            (stage["service_time_s"] for stage in stages), default=0.0
        )
        update_lower_bound = max(stage_updates, default=0.0)
        base_iteration_time = (
            sum(stage_forward)
            + sum(stage_backward)
            + sum(delays_forward)
            + sum(delays_backward)
        )
        if tier == 1:
            theta = service_lower_bound
            inferred_max_update = solution["iteration_time_s"] - base_iteration_time
        else:
            theta_lower = max(
                service_lower_bound,
                (
                    solution["iteration_time_s"]
                    - base_iteration_time
                    - instance.max_iteration_time_s
                )
                / (tier - 1),
            )
            theta_upper = min(
                instance.max_iteration_time_s,
                (
                    solution["iteration_time_s"]
                    - base_iteration_time
                    - update_lower_bound
                )
                / (tier - 1),
            )
            self._le("bottleneck_interval", theta_lower, theta_upper)
            theta = theta_lower
            inferred_max_update = (
                solution["iteration_time_s"] - base_iteration_time - (tier - 1) * theta
            )
        self._ge("bottleneck_lower_bound", theta, service_lower_bound)
        self._le("bottleneck_bound", theta, instance.max_iteration_time_s)
        self._ge("maximum_update_lower_bound", inferred_max_update, update_lower_bound)
        self._le(
            "maximum_update_bound", inferred_max_update, instance.max_iteration_time_s
        )
        expected_iteration_time = (
            base_iteration_time + (tier - 1) * theta + inferred_max_update
        )
        self._eq(
            "iteration_time_definition",
            solution["iteration_time_s"],
            expected_iteration_time,
        )
        self._le(
            "iteration_deadline",
            solution["iteration_time_s"],
            instance.max_iteration_time_s,
        )
        self._ge("iteration_time_nonnegative", solution["iteration_time_s"], 0.0)

        expected_energy = sum(computed_energy)
        self._eq("iteration_energy", solution["objective_energy_j"], expected_energy)
        self._eq("energy_by_stage", sum(solution["energy_by_stage_j"]), expected_energy)
        self._check(
            "energy_by_stage_values",
            len(solution["energy_by_stage_j"]) == len(computed_energy)
            and all(
                self._close(a, b)
                for a, b in zip(
                    solution["energy_by_stage_j"], computed_energy, strict=True
                )
            ),
        )
        logger.info(
            "Validation summary: %s/%s constraints passed",
            sum(check.passed for check in self.checks),
            len(self.checks),
        )
        return self.is_valid

    def visualize_placement(self, output_path: str | Path) -> Path:
        """Save a logical network view with forward and backward stage paths."""
        solution = self.solution
        stages = solution["stages"]
        centers = self.instance.data_centers
        gpu_types = self.instance.gpu_types
        positions = {
            (center, gpu): (float(i), float(len(gpu_types) - j - 1))
            for i, center in enumerate(centers)
            for j, gpu in enumerate(gpu_types)
        }
        fig, ax = plt.subplots(
            figsize=(max(8, len(centers) * 2.2), max(4, len(gpu_types) * 1.5))
        )
        ax.set_title(
            "Layer placement and microbatch path "
            f"(k={solution['selected_microbatch_count']})"
        )
        for (center, gpu), (x, y) in positions.items():
            node = FancyBboxPatch(
                (x - 0.42, y - 0.25),
                0.84,
                0.5,
                boxstyle="round,pad=0.04",
                facecolor="#eaf0f6",
                edgecolor="#52677d",
                zorder=2,
            )
            ax.add_patch(node)
            ax.text(
                x, y, f"{center}\n{gpu}", ha="center", va="center", fontsize=9, zorder=3
            )

        endpoint_positions = [
            positions[stage["endpoint"]["data_center"], stage["endpoint"]["gpu_type"]]
            for stage in stages
        ]
        for s, (start, end) in enumerate(
            zip(endpoint_positions, endpoint_positions[1:], strict=False)
        ):
            forward_delay = self.instance.communication_delays[
                (
                    stages[s]["endpoint"]["data_center"],
                    stages[s + 1]["endpoint"]["data_center"],
                    stages[s]["endpoint"]["gpu_type"],
                    stages[s + 1]["endpoint"]["gpu_type"],
                )
            ]
            backward_delay = self.instance.communication_delays[
                (
                    stages[s + 1]["endpoint"]["data_center"],
                    stages[s]["endpoint"]["data_center"],
                    stages[s + 1]["endpoint"]["gpu_type"],
                    stages[s]["endpoint"]["gpu_type"],
                )
            ]
            self._draw_arrow(
                ax, start, end, "#1976d2", "-", 0.16, f"F {forward_delay:.3g}s"
            )
            self._draw_arrow(
                ax, end, start, "#d97706", "--", -0.16, f"B {backward_delay:.3g}s"
            )

        badges: dict[tuple[str, str], int] = {}
        for stage in stages:
            endpoint = stage["endpoint"]
            key = endpoint["data_center"], endpoint["gpu_type"]
            badges[key] = badges.get(key, 0) + 1
            x, y = positions[key]
            layer_label = ",".join(map(str, stage["layers"])) or "∅"
            stage_label = f"S{stage['stage']} L{layer_label} TP{endpoint['tp_degree']}"
            ax.text(
                x,
                y - 0.42 - (badges[key] - 1) * 0.18,
                stage_label,
                ha="center",
                va="top",
                fontsize=8,
                color="#263238",
            )

        ax.set_xticks(range(len(centers)), centers)
        ax.set_yticks(range(len(gpu_types)), list(reversed(gpu_types)))
        ax.set_xlabel("Data center")
        ax.set_ylabel("GPU type")
        ax.set_xlim(-0.75, max(len(centers) - 0.25, 0.75))
        ax.set_ylim(
            -0.9 - max(badges.values(), default=1) * 0.18,
            max(len(gpu_types) - 0.25, 0.75),
        )
        ax.grid(axis="both", alpha=0.2)
        ax.set_aspect("auto")
        fig.tight_layout()
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        return path

    def _stage_memory(
        self,
        stage_index: int,
        tier: int,
        stages: list[dict[str, Any]],
        endpoints: list[Configuration],
    ) -> float:
        instance = self.instance
        retained = min(
            tier, sum(bool(stage["active"]) for stage in stages[stage_index:])
        )
        memory = 0.0
        for layer in stages[stage_index]["layers"]:
            _, _, tp = endpoints[stage_index]
            microbatch = instance.batch_size / tier
            memory += block_state_per_gpu(instance, tp)
            memory += retained * block_activation_per_gpu(instance, microbatch, tp)
            if layer == 1:
                memory += 18 * instance.model_dimension * instance.vocabulary_size / tp
                memory += 9 * microbatch * instance.sequence_length * retained
            if layer == instance.layer_count:
                memory += 36 * instance.model_dimension * instance.vocabulary_size / tp
                memory += (
                    microbatch
                    * instance.sequence_length
                    * retained
                    * (
                        (
                            4 * instance.model_dimension
                            + 6 * instance.vocabulary_size
                            + 4
                        )
                        / tp
                        + 9
                    )
                )
        return memory

    def _check(self, name: str, passed: bool, residual: float = 0.0) -> None:
        check = ConstraintCheck(name, passed, residual)
        self.checks.append(check)
        logger.info(
            "%s %s (residual %.6g)", "PASS" if passed else "FAIL", name, residual
        )

    def _eq(self, name: str, actual: float, expected: float) -> None:
        residual = actual - expected
        self._check(name, self._close(actual, expected), residual)

    def _le(self, name: str, actual: float, bound: float) -> None:
        self._check(
            name,
            actual <= bound or self._close(actual, bound),
            actual - bound,
        )

    def _ge(self, name: str, actual: float, bound: float) -> None:
        self._check(
            name,
            actual >= bound or self._close(actual, bound),
            actual - bound,
        )

    def _close(self, actual: float, expected: float) -> bool:
        return isclose(actual, expected, rel_tol=self.tolerance, abs_tol=self.tolerance)

    @staticmethod
    def _draw_arrow(
        ax: Any,
        start: tuple[float, float],
        end: tuple[float, float],
        color: str,
        linestyle: str,
        offset: float,
        label: str,
    ) -> None:
        x1, y1 = start
        x2, y2 = end
        if start == end:
            ax.annotate(
                "",
                (x1 + 0.24, y1 + offset),
                (x1 - 0.24, y1 + offset),
                arrowprops={
                    "arrowstyle": "->",
                    "color": color,
                    "linestyle": linestyle,
                    "connectionstyle": "arc3,rad=0.7",
                },
            )
            ax.text(x1, y1 + offset * 1.5, label, ha="center", fontsize=8, color=color)
            return
        ax.annotate(
            "",
            (x2, y2 + offset),
            (x1, y1 + offset),
            arrowprops={
                "arrowstyle": "->",
                "color": color,
                "linestyle": linestyle,
                "connectionstyle": "arc3,rad=0.12",
            },
        )
        ax.text(
            (x1 + x2) / 2,
            (y1 + y2) / 2 + offset,
            label,
            ha="center",
            fontsize=8,
            color=color,
            bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none", "pad": 1},
        )


def _load_instance(value: Instance | str | Path) -> Instance:
    if isinstance(value, Instance):
        value.validate()
        return value
    path = Path(value)
    if path.is_dir():
        path /= "instance.json"
    with path.open(encoding="utf-8") as file:
        payload = json.load(file)
    if "instance" in payload:
        payload = payload["instance"]
    return Instance.from_dict(payload)


def _load_solution(value: dict[str, Any] | str | Path) -> dict[str, Any]:
    if isinstance(value, dict):
        payload = value
    else:
        path = Path(value)
        if path.is_dir():
            path /= "result.json"
        with path.open(encoding="utf-8") as file:
            payload = json.load(file)
    solution = payload.get("solution", payload)
    if not isinstance(solution, dict) or not isinstance(solution.get("stages"), list):
        raise ValueError("Result does not contain a saved solution with stages.")
    return solution


def _config_id(config: tuple[object, ...]) -> str:
    return "_".join(str(value).replace(" ", "_") for value in config)
