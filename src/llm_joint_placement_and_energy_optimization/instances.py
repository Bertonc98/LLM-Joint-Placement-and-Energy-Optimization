"""Instance data shared by the synthetic generator and the MILP builder."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import isfinite
from typing import Any, cast

type Configuration = tuple[str, str, int]
type TimingKey = tuple[str, str, int, int, str]
type LinkKey = tuple[str, str, str, str]


@dataclass(frozen=True, slots=True)
class AffineTimeProfile:
    """Directional stage time: intercept + layer terms + endpoint terms."""

    intercept_s: float
    per_layer_s: tuple[float, ...]
    input_boundary_s: float
    output_boundary_s: float


@dataclass(frozen=True, slots=True)
class Instance:
    """All fixed inputs needed by the linearized placement MILP."""

    name: str
    seed: int
    memory_profile: str
    data_centers: tuple[str, ...]
    gpu_types: tuple[str, ...]
    tp_degrees: tuple[int, ...]
    stage_count: int
    layer_count: int
    batch_size: int
    microbatch_tiers: tuple[int, ...]
    sequence_length: int
    model_dimension: int
    attention_heads: int
    key_value_heads: int
    feed_forward_dimension: int
    vocabulary_size: int
    sharded_parameters_per_block: int
    replicated_parameters_per_block: int
    available_gpus: dict[tuple[str, str], int]
    memory_per_gpu: dict[tuple[str, str], float]
    gpus_per_tp: dict[int, int]
    timing_profiles: dict[TimingKey, AffineTimeProfile]
    communication_delays: dict[LinkKey, float]
    optimizer_update_s: dict[Configuration, float]
    busy_power_w: dict[Configuration, float]
    wait_power_w: dict[Configuration, float]
    max_iteration_time_s: float
    generation_parameters: dict[str, object]
    generator_version: str

    @property
    def configurations(self) -> tuple[Configuration, ...]:
        return tuple(product(self.data_centers, self.gpu_types, self.tp_degrees))

    def validate(self) -> None:
        """Reject incomplete or inconsistent inputs before creating a MILP."""
        if self.memory_profile != "llama":
            raise ValueError(
                f"Unsupported memory profile {self.memory_profile!r}; "
                "the initial implementation supports 'llama'."
            )
        for label, values in (
            ("data_centers", self.data_centers),
            ("gpu_types", self.gpu_types),
            ("tp_degrees", self.tp_degrees),
            ("microbatch_tiers", self.microbatch_tiers),
        ):
            if not values or len(set(values)) != len(values):
                raise ValueError(f"{label} must be nonempty and contain no duplicates.")
        for label, value in (
            ("stage_count", self.stage_count),
            ("layer_count", self.layer_count),
            ("batch_size", self.batch_size),
            ("sequence_length", self.sequence_length),
            ("model_dimension", self.model_dimension),
            ("attention_heads", self.attention_heads),
            ("key_value_heads", self.key_value_heads),
            ("feed_forward_dimension", self.feed_forward_dimension),
            ("vocabulary_size", self.vocabulary_size),
        ):
            if value <= 0:
                raise ValueError(f"{label} must be positive.")
        if (
            self.sharded_parameters_per_block < 0
            or self.replicated_parameters_per_block < 0
        ):
            raise ValueError("Parameter counts cannot be negative.")
        if self.max_iteration_time_s <= 0 or not isfinite(self.max_iteration_time_s):
            raise ValueError("max_iteration_time_s must be finite and positive.")
        if any(k <= 0 or self.batch_size % k for k in self.microbatch_tiers):
            raise ValueError(
                "Each microbatch tier must be a positive divisor of batch_size."
            )
        if any(t <= 0 for t in self.tp_degrees):
            raise ValueError("TP degrees must be positive.")

        for center, gpu_type in product(self.data_centers, self.gpu_types):
            key = (center, gpu_type)
            if self.available_gpus.get(key, -1) < 0:
                raise ValueError(f"Missing or negative GPU count for {key}.")
            capacity = self.memory_per_gpu.get(key)
            _check_nonnegative(capacity, f"memory_per_gpu[{key}]")
            if capacity == 0:
                raise ValueError(f"memory_per_gpu[{key}] must be positive.")
        for degree in self.tp_degrees:
            if self.gpus_per_tp.get(degree, 0) <= 0:
                raise ValueError(
                    f"Missing positive GPU group size for TP degree {degree}."
                )

        for config in self.configurations:
            _check_nonnegative(
                self.optimizer_update_s.get(config), f"optimizer_update_s[{config}]"
            )
            _check_nonnegative(self.busy_power_w.get(config), f"busy_power_w[{config}]")
            _check_nonnegative(self.wait_power_w.get(config), f"wait_power_w[{config}]")
            for tier in self.microbatch_tiers:
                for direction in ("forward", "backward"):
                    key = (*config, tier, direction)
                    profile = self.timing_profiles.get(key)
                    if profile is None:
                        raise ValueError(f"Missing timing profile for {key}.")
                    _check_nonnegative(profile.intercept_s, f"{key}.intercept_s")
                    _check_nonnegative(
                        profile.input_boundary_s, f"{key}.input_boundary_s"
                    )
                    _check_nonnegative(
                        profile.output_boundary_s, f"{key}.output_boundary_s"
                    )
                    if len(profile.per_layer_s) != self.layer_count:
                        raise ValueError(
                            f"{key} must have one timing coefficient per layer."
                        )
                    for coefficient in profile.per_layer_s:
                        _check_nonnegative(coefficient, f"{key}.per_layer_s")

        for d, e, g, f in product(
            self.data_centers, self.data_centers, self.gpu_types, self.gpu_types
        ):
            _check_nonnegative(
                self.communication_delays.get((d, e, g, f)),
                f"communication_delays[{(d, e, g, f)}]",
            )

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready, deterministic representation."""
        return {
            "name": self.name,
            "seed": self.seed,
            "memory_profile": self.memory_profile,
            "sets": {
                "data_centers": list(self.data_centers),
                "gpu_types": list(self.gpu_types),
                "tp_degrees": list(self.tp_degrees),
            },
            "workload": {
                "stage_count": self.stage_count,
                "layer_count": self.layer_count,
                "batch_size": self.batch_size,
                "microbatch_tiers": list(self.microbatch_tiers),
                "sequence_length": self.sequence_length,
                "model_dimension": self.model_dimension,
                "attention_heads": self.attention_heads,
                "key_value_heads": self.key_value_heads,
                "feed_forward_dimension": self.feed_forward_dimension,
                "vocabulary_size": self.vocabulary_size,
                "sharded_parameters_per_block": self.sharded_parameters_per_block,
                "replicated_parameters_per_block": self.replicated_parameters_per_block,
                "max_iteration_time_s": self.max_iteration_time_s,
            },
            "infrastructure": {
                "available_gpus": [
                    {"data_center": d, "gpu_type": g, "count": n}
                    for (d, g), n in sorted(self.available_gpus.items())
                ],
                "memory_per_gpu": [
                    {"data_center": d, "gpu_type": g, "capacity": cap}
                    for (d, g), cap in sorted(self.memory_per_gpu.items())
                ],
                "gpus_per_tp": {str(t): n for t, n in sorted(self.gpus_per_tp.items())},
                "optimizer_update_s": _config_records(self.optimizer_update_s, "value"),
                "busy_power_w": _config_records(self.busy_power_w, "value"),
                "wait_power_w": _config_records(self.wait_power_w, "value"),
            },
            "timing_profiles": [
                {
                    "data_center": d,
                    "gpu_type": g,
                    "tp_degree": t,
                    "microbatch_count": k,
                    "direction": direction,
                    "intercept_s": p.intercept_s,
                    "per_layer_s": list(p.per_layer_s),
                    "input_boundary_s": p.input_boundary_s,
                    "output_boundary_s": p.output_boundary_s,
                }
                for (d, g, t, k, direction), p in sorted(self.timing_profiles.items())
            ],
            "communication_delays": [
                {
                    "from_data_center": d,
                    "to_data_center": e,
                    "from_gpu_type": g,
                    "to_gpu_type": f,
                    "delay_s": delay,
                }
                for (d, e, g, f), delay in sorted(self.communication_delays.items())
            ],
            "generation": {
                "parameters": self.generation_parameters,
                "generator_version": self.generator_version,
            },
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> Instance:
        """Restore an instance saved by :meth:`to_dict`."""
        sets = _mapping(value, "sets")
        workload = _mapping(value, "workload")
        infrastructure = _mapping(value, "infrastructure")
        generation = _mapping(value, "generation")
        profiles: dict[TimingKey, AffineTimeProfile] = {}
        for item in cast(list[dict[str, Any]], value["timing_profiles"]):
            key = (
                item["data_center"],
                item["gpu_type"],
                item["tp_degree"],
                item["microbatch_count"],
                item["direction"],
            )
            profiles[key] = AffineTimeProfile(
                intercept_s=item["intercept_s"],
                per_layer_s=tuple(item["per_layer_s"]),
                input_boundary_s=item["input_boundary_s"],
                output_boundary_s=item["output_boundary_s"],
            )
        links: dict[LinkKey, float] = {
            (
                item["from_data_center"],
                item["to_data_center"],
                item["from_gpu_type"],
                item["to_gpu_type"],
            ): item["delay_s"]
            for item in cast(list[dict[str, Any]], value["communication_delays"])
        }
        available = {
            (item["data_center"], item["gpu_type"]): item["count"]
            for item in cast(list[dict[str, Any]], infrastructure["available_gpus"])
        }
        memory = {
            (item["data_center"], item["gpu_type"]): item["capacity"]
            for item in cast(list[dict[str, Any]], infrastructure["memory_per_gpu"])
        }
        updates = _load_config_values(infrastructure, "optimizer_update_s")
        busy = _load_config_values(infrastructure, "busy_power_w")
        wait = _load_config_values(infrastructure, "wait_power_w")
        instance = cls(
            name=value["name"],
            seed=value["seed"],
            memory_profile=value["memory_profile"],
            data_centers=tuple(sets["data_centers"]),
            gpu_types=tuple(sets["gpu_types"]),
            tp_degrees=tuple(sets["tp_degrees"]),
            stage_count=workload["stage_count"],
            layer_count=workload["layer_count"],
            batch_size=workload["batch_size"],
            microbatch_tiers=tuple(workload["microbatch_tiers"]),
            sequence_length=workload["sequence_length"],
            model_dimension=workload["model_dimension"],
            attention_heads=workload["attention_heads"],
            key_value_heads=workload["key_value_heads"],
            feed_forward_dimension=workload["feed_forward_dimension"],
            vocabulary_size=workload["vocabulary_size"],
            sharded_parameters_per_block=workload["sharded_parameters_per_block"],
            replicated_parameters_per_block=workload["replicated_parameters_per_block"],
            available_gpus=available,
            memory_per_gpu=memory,
            gpus_per_tp={int(t): n for t, n in infrastructure["gpus_per_tp"].items()},
            timing_profiles=profiles,
            communication_delays=links,
            optimizer_update_s=updates,
            busy_power_w=busy,
            wait_power_w=wait,
            max_iteration_time_s=workload["max_iteration_time_s"],
            generation_parameters=generation["parameters"],
            generator_version=generation["generator_version"],
        )
        instance.validate()
        return instance


def _check_nonnegative(value: float | int | None, label: str) -> None:
    if (
        value is None
        or isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{label} must be finite and nonnegative.")


def _config_records(
    values: dict[Configuration, float], value_name: str
) -> list[dict[str, object]]:
    return [
        {
            "data_center": d,
            "gpu_type": g,
            "tp_degree": t,
            value_name: value,
        }
        for (d, g, t), value in sorted(values.items())
    ]


def _mapping(value: dict[str, Any], key: str) -> dict[str, Any]:
    result = value.get(key)
    if not isinstance(result, dict):
        raise ValueError(f"Saved instance is missing the {key!r} mapping.")
    return result


def _load_config_values(
    infrastructure: dict[str, Any], key: str
) -> dict[Configuration, float]:
    return {
        (item["data_center"], item["gpu_type"], item["tp_degree"]): item["value"]
        for item in cast(list[dict[str, Any]], infrastructure[key])
    }
