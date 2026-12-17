"""Seeded synthetic instance generator used for initial experiments."""

from __future__ import annotations

import random
from collections.abc import Mapping
from math import isfinite
from typing import Any

from .instances import AffineTimeProfile, Configuration, Instance, LinkKey, TimingKey

GENERATOR_VERSION = "synthetic-v1"


def generate_instance(kind: Mapping[str, Any], seed: int) -> Instance:
    """Generate synthetic affine profiles from explicit parameter ranges.

    The timing and communication values are illustrative synthetic inputs, not
    calibrated performance estimates. All randomness is controlled by ``seed``.
    """
    rng = random.Random(seed)
    workload = _mapping(kind, "workload")
    infrastructure = _mapping(kind, "infrastructure")
    centers = tuple(_strings(infrastructure.get("data_centers"), "data_centers"))
    gpu_specs = _mapping(infrastructure, "gpu_types")
    gpu_types = tuple(gpu_specs)
    tp_degrees = tuple(_integers(infrastructure.get("tp_degrees"), "tp_degrees"))
    tp_group_sizes = _int_keyed_int_mapping(
        infrastructure.get("gpus_per_tp"), "gpus_per_tp"
    )

    stage_count = _positive_int(workload, "stage_count")
    layer_count = _positive_int(workload, "layer_count")
    batch_size = _positive_int(workload, "batch_size")
    tiers = tuple(_integers(workload.get("microbatch_tiers"), "microbatch_tiers"))
    if not tiers or any(k <= 0 or batch_size % k for k in tiers):
        raise ValueError(
            "microbatch_tiers must be nonempty positive divisors of batch_size."
        )
    if len(set(tiers)) != len(tiers):
        raise ValueError("microbatch_tiers must not contain duplicates.")

    available_gpus: dict[tuple[str, str], int] = {}
    memory_per_gpu: dict[tuple[str, str], float] = {}
    optimizer_update_s: dict[Configuration, float] = {}
    busy_power_w: dict[Configuration, float] = {}
    wait_power_w: dict[Configuration, float] = {}
    timing_profiles: dict[TimingKey, AffineTimeProfile] = {}

    for gpu_type, raw_spec in gpu_specs.items():
        spec = _require_mapping(raw_spec, f"gpu_types.{gpu_type}")
        counts = _int_mapping(spec.get("available_gpus"), f"{gpu_type}.available_gpus")
        timing = _mapping(spec, "timing")
        tp_speedup = _numeric_mapping(spec.get("tp_speedup"), f"{gpu_type}.tp_speedup")
        for degree in tp_degrees:
            if tp_speedup.get(degree, 0) <= 0:
                raise ValueError(
                    f"{gpu_type}.tp_speedup must define positive TP degree {degree}."
                )
        for center in centers:
            available_gpus[(center, gpu_type)] = counts.get(center, 0)
            memory_per_gpu[(center, gpu_type)] = _positive_number(
                spec, "memory_per_gpu"
            )
            for degree in tp_degrees:
                config = (center, gpu_type, degree)
                optimizer_update_s[config] = _sample_scaled_range(
                    rng,
                    spec.get("optimizer_update_s_range"),
                    f"{gpu_type}.optimizer_update_s_range",
                    1 / tp_speedup[degree],
                )
                busy_power_w[config] = _nonnegative_number(spec, "busy_power_w")
                wait_power_w[config] = _nonnegative_number(spec, "wait_power_w")
                for tier in tiers:
                    samples = batch_size / tier
                    for direction in ("forward", "backward"):
                        direction_spec = _require_mapping(
                            timing.get(direction), f"{gpu_type}.timing.{direction}"
                        )
                        intercept = _sample_range(
                            rng,
                            direction_spec.get("intercept_s_range"),
                            f"{gpu_type}.timing.{direction}.intercept_s_range",
                        )
                        speedup = tp_speedup[degree]
                        per_layer = tuple(
                            _sample_scaled_range(
                                rng,
                                direction_spec.get("per_sample_layer_s_range"),
                                f"{gpu_type}.timing.{direction}.per_sample_layer_s_range",
                                samples / speedup,
                            )
                            for _ in range(layer_count)
                        )
                        input_boundary = _sample_scaled_range(
                            rng,
                            direction_spec.get("per_sample_input_boundary_s_range"),
                            f"{gpu_type}.timing.{direction}.per_sample_input_boundary_s_range",
                            samples / speedup,
                        )
                        output_boundary = _sample_scaled_range(
                            rng,
                            direction_spec.get("per_sample_output_boundary_s_range"),
                            f"{gpu_type}.timing.{direction}.per_sample_output_boundary_s_range",
                            samples / speedup,
                        )
                        timing_profiles[(*config, tier, direction)] = AffineTimeProfile(
                            intercept_s=intercept,
                            per_layer_s=per_layer,
                            input_boundary_s=input_boundary,
                            output_boundary_s=output_boundary,
                        )

    communication = _mapping(kind, "communication")
    communication_delays: dict[LinkKey, float] = {}
    for d in centers:
        for e in centers:
            range_key = (
                "same_center_delay_s_range" if d == e else "cross_center_delay_s_range"
            )
            delay_range = communication.get(range_key)
            for g in gpu_types:
                for f in gpu_types:
                    communication_delays[(d, e, g, f)] = _sample_range(
                        rng, delay_range, f"communication.{range_key}"
                    )

    instance = Instance(
        name=str(kind.get("name", "synthetic")),
        seed=seed,
        memory_profile=str(kind.get("memory_profile", "")),
        data_centers=centers,
        gpu_types=gpu_types,
        tp_degrees=tp_degrees,
        stage_count=stage_count,
        layer_count=layer_count,
        batch_size=batch_size,
        microbatch_tiers=tiers,
        sequence_length=_positive_int(workload, "sequence_length"),
        model_dimension=_positive_int(workload, "model_dimension"),
        attention_heads=_positive_int(workload, "attention_heads"),
        key_value_heads=_positive_int(workload, "key_value_heads"),
        feed_forward_dimension=_positive_int(workload, "feed_forward_dimension"),
        vocabulary_size=_positive_int(workload, "vocabulary_size"),
        sharded_parameters_per_block=_nonnegative_int(
            workload, "sharded_parameters_per_block"
        ),
        replicated_parameters_per_block=_nonnegative_int(
            workload, "replicated_parameters_per_block"
        ),
        available_gpus=available_gpus,
        memory_per_gpu=memory_per_gpu,
        gpus_per_tp=tp_group_sizes,
        timing_profiles=timing_profiles,
        communication_delays=communication_delays,
        optimizer_update_s=optimizer_update_s,
        busy_power_w=busy_power_w,
        wait_power_w=wait_power_w,
        max_iteration_time_s=_positive_number(workload, "max_iteration_time_s"),
        generation_parameters=dict(kind),
        generator_version=GENERATOR_VERSION,
    )
    instance.validate()
    return instance


def _mapping(parent: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    return _require_mapping(parent.get(key), key)


def _require_mapping(value: object, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping.")
    return value


def _strings(value: object, label: str) -> list[str]:
    if (
        not isinstance(value, list)
        or not value
        or any(not isinstance(x, str) or not x for x in value)
    ):
        raise ValueError(f"{label} must be a nonempty list of strings.")
    return value


def _integers(value: object, label: str) -> list[int]:
    if not isinstance(value, list) or any(type(x) is not int for x in value):
        raise ValueError(f"{label} must be a list of integers.")
    return value


def _int_mapping(value: object, label: str) -> dict[str | int, int]:
    mapping = _require_mapping(value, label)
    result: dict[str | int, int] = {}
    for key, raw in mapping.items():
        if type(raw) is not int or raw < 0:
            raise ValueError(f"{label}[{key!r}] must be a nonnegative integer.")
        result[key] = raw
    return result


def _numeric_mapping(value: object, label: str) -> dict[int, float]:
    mapping = _require_mapping(value, label)
    result: dict[int, float] = {}
    for key, raw in mapping.items():
        try:
            int_key = int(key)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ValueError
            number = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label} must map integer degrees to numbers.") from exc
        if isinstance(raw, bool) or not isfinite(number) or number <= 0:
            raise ValueError(f"{label}[{key!r}] must be positive.")
        result[int_key] = number
    return result


def _int_keyed_int_mapping(value: object, label: str) -> dict[int, int]:
    mapping = _require_mapping(value, label)
    result: dict[int, int] = {}
    for key, raw in mapping.items():
        try:
            int_key = int(key)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label} keys must be integers.") from exc
        if type(raw) is not int or raw <= 0:
            raise ValueError(f"{label}[{key!r}] must be a positive integer.")
        result[int_key] = raw
    return result


def _positive_int(parent: Mapping[str, Any], key: str) -> int:
    value = parent.get(key)
    if type(value) is not int or value <= 0:
        raise ValueError(f"{key} must be a positive integer.")
    return value


def _nonnegative_int(parent: Mapping[str, Any], key: str) -> int:
    value = parent.get(key)
    if type(value) is not int or value < 0:
        raise ValueError(f"{key} must be a nonnegative integer.")
    return value


def _positive_number(parent: Mapping[str, Any], key: str) -> float:
    value = _nonnegative_number(parent, key)
    if value <= 0:
        raise ValueError(f"{key} must be positive.")
    return value


def _nonnegative_number(parent: Mapping[str, Any], key: str) -> float:
    value = parent.get(key)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{key} must be a nonnegative number.")
    return float(value)


def _sample_range(rng: random.Random, value: object, label: str) -> float:
    if (
        not isinstance(value, list)
        or len(value) != 2
        or any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in value)
        or not all(isfinite(x) for x in value)
        or value[0] < 0
        or value[1] < value[0]
    ):
        raise ValueError(
            f"{label} must be [minimum, maximum] with 0 <= minimum <= maximum."
        )
    return rng.uniform(float(value[0]), float(value[1]))


def _sample_scaled_range(
    rng: random.Random, value: object, label: str, scale: float
) -> float:
    return _sample_range(rng, value, label) * scale
