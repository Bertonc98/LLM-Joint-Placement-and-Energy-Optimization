"""YAML loading and validation for experiment and solver settings."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any

import yaml  # type: ignore[reportMissingModuleSource]


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    name: str
    instance_count: int
    seed_start: int
    seed_step: int
    experiment_kind_path: Path
    output_directory: Path
    source_path: Path


@dataclass(frozen=True, slots=True)
class SolverConfig:
    name: str
    backend: str
    parameters: dict[str, int | float | str | bool]
    source_path: Path


def load_yaml_mapping(path: Path) -> dict[str, Any]:
    """Load a YAML mapping and reject empty, non-mapping, or unsafe input."""
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"Cannot read configuration {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Configuration {path} must contain a YAML mapping.")
    return value


def load_experiment_config(path: Path) -> ExperimentConfig:
    values = load_yaml_mapping(path)
    name = _required_string(values, "name")
    count = _required_int(values, "instance_count", minimum=1)
    seed_policy = values.get("seed_policy")
    if not isinstance(seed_policy, dict):
        raise ValueError("seed_policy must be a mapping with start and step integers.")
    seed_start = _required_int(seed_policy, "start", minimum=0)
    seed_step = _required_int(seed_policy, "step", minimum=1)
    kind_value = _required_string(values, "experiment_kind")
    kind_path = (path.parent / kind_value).resolve()
    output_value = values.get("output_directory", "../../experiments")
    if not isinstance(output_value, str) or not output_value:
        raise ValueError("output_directory must be a nonempty path string.")
    output_path = (path.parent / output_value).resolve()
    return ExperimentConfig(
        name=name,
        instance_count=count,
        seed_start=seed_start,
        seed_step=seed_step,
        experiment_kind_path=kind_path,
        output_directory=output_path,
        source_path=path.resolve(),
    )


def load_solver_config(path: Path) -> SolverConfig:
    values = load_yaml_mapping(path)
    name = _required_string(values, "name")
    backend = str(values.get("backend", "gurobi")).lower()
    if backend != "gurobi":
        raise ValueError("The initial solver backend must be 'gurobi'.")
    parameters = values.get("parameters", {})
    if not isinstance(parameters, dict):
        raise ValueError("solver parameters must be a mapping.")
    for key, value in parameters.items():
        if not isinstance(key, str) or isinstance(value, (dict, list)):
            raise ValueError("Gurobi parameters must map names to scalar values.")
        if not isinstance(value, (int, float, str, bool)):
            raise ValueError(f"Unsupported value for Gurobi parameter {key!r}.")
        if isinstance(value, float) and not isfinite(value):
            raise ValueError(f"Gurobi parameter {key!r} must be finite.")
    return SolverConfig(
        name=name,
        backend=backend,
        parameters=parameters,
        source_path=path.resolve(),
    )


def _required_string(values: dict[str, Any], key: str) -> str:
    value = values.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a nonempty string.")
    return value


def _required_int(values: dict[str, Any], key: str, minimum: int) -> int:
    value = values.get(key)
    if type(value) is not int or value < minimum:
        raise ValueError(f"{key} must be an integer >= {minimum}.")
    return value
