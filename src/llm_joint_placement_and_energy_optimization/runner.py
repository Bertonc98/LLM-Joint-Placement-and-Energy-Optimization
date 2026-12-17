"""Run seeded instance batches and save reproducible Gurobi records."""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .config import (
    ExperimentConfig,
    SolverConfig,
    load_experiment_config,
    load_solver_config,
    load_yaml_mapping,
)
from .generator import GENERATOR_VERSION, generate_instance
from .instances import Instance
from .milp import build_model, extract_solution, gurobi_version


def run_experiment(
    experiment_path: Path,
    solver_config_path: Path,
    formulation: str,
) -> list[dict[str, object]]:
    """Generate missing cases, skip exact completed duplicates, and solve."""
    experiment = load_experiment_config(experiment_path)
    solver = load_solver_config(solver_config_path)
    _validate_formulation(formulation)
    kind_values = load_yaml_mapping(experiment.experiment_kind_path)
    kind_id = _kind_id(kind_values)
    experiment_root = experiment.output_directory / _slug(experiment.name)
    kind_root = experiment_root / "kinds" / kind_id
    code_revision = _code_revision()
    records: list[dict[str, object]] = []

    existing = _existing_generated_instances(kind_root)
    start_index = max((index for index, _ in existing), default=0) + 1
    next_seed = max(
        (seed for _, seed in existing),
        default=experiment.seed_start - experiment.seed_step,
    ) + experiment.seed_step

    for offset in range(experiment.instance_count):
        index = start_index + offset
        seed = next_seed + offset * experiment.seed_step
        instance = generate_instance(kind_values, seed)
        payload = instance.to_dict()
        instance_hash = _hash(payload)
        instance_id = f"instance-{index:04d}-seed-{seed}"
        instance_root = kind_root / "instances" / instance_id
        _save_instance(instance_root, payload, instance, index, kind_id, instance_hash)
        records.append(
            _solve_instance(
                instance=instance,
                instance_id=instance_id,
                instance_hash=instance_hash,
                instance_root=instance_root,
                generation_index=index,
                kind_id=kind_id,
                experiment=experiment,
                kind_path=experiment.experiment_kind_path,
                solver=solver,
                formulation=formulation,
                code_revision=code_revision,
                parent_run_id=None,
            )
        )
    return records


def _existing_generated_instances(kind_root: Path) -> list[tuple[int, int]]:
    instances_root = kind_root / "instances"
    found: list[tuple[int, int]] = []
    if not instances_root.exists():
        return found
    for descriptor_path in instances_root.glob("instance-*/descriptor.json"):
        try:
            descriptor = json.loads(descriptor_path.read_text(encoding="utf-8"))
            index = descriptor.get("generation_index")
            seed = descriptor.get("seed")
            if type(index) is int and index > 0 and type(seed) is int:
                found.append((index, seed))
        except (OSError, json.JSONDecodeError):
            continue
    return found


def run_instance_file(
    experiment_path: Path,
    instance_file: Path,
    solver_config_path: Path,
    formulation: str,
) -> dict[str, object]:
    """Import and solve one canonical JSON instance with an experiment setup."""
    experiment = load_experiment_config(experiment_path)
    solver = load_solver_config(solver_config_path)
    _validate_formulation(formulation)
    kind_values = load_yaml_mapping(experiment.experiment_kind_path)
    kind_id = _kind_id(kind_values)
    payload = json.loads(instance_file.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("An instance JSON file must contain an object.")
    instance = Instance.from_dict(payload)
    if _hash(instance.generation_parameters) != _hash(kind_values):
        raise ValueError(
            "Instance generation parameters do not match the selected experiment kind."
        )
    instance_hash = _hash(payload)
    instance_id = (
        f"instance-import-{_slug(instance_file.stem)}-seed-{instance.seed}-"
        f"{instance_hash[:8]}"
    )
    instance_root = (
        experiment.output_directory
        / _slug(experiment.name)
        / "kinds"
        / kind_id
        / "instances"
        / instance_id
    )
    _save_instance(
        instance_root,
        payload,
        instance,
        index=0,
        kind_id=kind_id,
        instance_hash=instance_hash,
    )
    return _solve_instance(
        instance=instance,
        instance_id=instance_id,
        instance_hash=instance_hash,
        instance_root=instance_root,
        generation_index=0,
        kind_id=kind_id,
        experiment=experiment,
        kind_path=experiment.experiment_kind_path,
        solver=solver,
        formulation=formulation,
        code_revision=_code_revision(),
        parent_run_id=None,
        instance_source=f"file:{instance_file.resolve()}",
    )


def rerun_instance(
    instance_directory: Path,
    solver_config_path: Path,
    formulation: str,
) -> dict[str, object]:
    """Solve a saved instance again with the selected formulation and solver."""
    _validate_formulation(formulation)
    instance_directory = instance_directory.resolve()
    descriptor_path = instance_directory / "descriptor.json"
    data_path = instance_directory / "instance.json"
    if not descriptor_path.is_file() or not data_path.is_file():
        raise ValueError(f"{instance_directory} is not a saved instance directory.")
    descriptor = json.loads(descriptor_path.read_text(encoding="utf-8"))
    payload = json.loads(data_path.read_text(encoding="utf-8"))
    instance = Instance.from_dict(payload)
    instance_hash = _hash(payload)
    if descriptor.get("instance_data_hash") != instance_hash:
        raise ValueError("Saved instance data does not match its descriptor hash.")

    source_configs = _latest_config_snapshot(instance_directory)
    resolved = json.loads(
        (source_configs / "resolved-config.json").read_text(encoding="utf-8")
    )
    experiment_values = load_yaml_mapping(source_configs / "experiment.yaml")
    experiment = ExperimentConfig(
        name=resolved["experiment_name"],
        instance_count=experiment_values["instance_count"],
        seed_start=experiment_values["seed_policy"]["start"],
        seed_step=experiment_values["seed_policy"]["step"],
        experiment_kind_path=source_configs / "experiment-kind.yaml",
        output_directory=Path(resolved["output_directory"]),
        source_path=source_configs / "experiment.yaml",
    )
    solver = load_solver_config(solver_config_path)
    kind_values = load_yaml_mapping(experiment.experiment_kind_path)
    kind_id = str(descriptor["kind_id"])
    saved_kind_hash = descriptor.get(
        "kind_config_hash", _hash(descriptor.get("generator_parameters"))
    )
    if _hash(kind_values) != saved_kind_hash:
        raise ValueError(
            "Saved experiment-kind configuration does not match this instance."
        )
    source_run_id = source_configs.parent.name
    return _solve_instance(
        instance=instance,
        instance_id=str(descriptor["instance_id"]),
        instance_hash=instance_hash,
        instance_root=instance_directory,
        generation_index=int(descriptor["generation_index"]),
        kind_id=kind_id,
        experiment=experiment,
        kind_path=experiment.experiment_kind_path,
        solver=solver,
        formulation=formulation,
        code_revision=_code_revision(),
        parent_run_id=source_run_id,
        instance_source="saved_instance",
    )


def _solve_instance(
    *,
    instance: Instance,
    instance_id: str,
    instance_hash: str,
    instance_root: Path,
    generation_index: int,
    kind_id: str,
    experiment: ExperimentConfig,
    kind_path: Path,
    solver: SolverConfig,
    formulation: str,
    code_revision: str,
    parent_run_id: str | None,
    instance_source: str = "synthetic_generator",
) -> dict[str, object]:
    settings = {"backend": solver.backend, "parameters": solver.parameters}
    solve_id = f"{_slug(formulation)}-{_hash(settings)[:10]}"
    fingerprint = _hash(
        {
            "instance_id": instance_id,
            "instance_hash": instance_hash,
            "kind_id": kind_id,
            "formulation": formulation,
            "solver_settings": settings,
            "code_revision": code_revision,
        }
    )
    solve_root = instance_root / "solves" / solve_id
    duplicate = _find_completed_run(solve_root, fingerprint)
    if duplicate is not None:
        return {
            "status": "skipped_duplicate",
            "instance_id": instance_id,
            "run_id": duplicate,
        }

    run_id = f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}"
    run_root = solve_root / "runs" / run_id
    run_root.mkdir(parents=True, exist_ok=False)
    _snapshot_configs(
        experiment,
        kind_path,
        solver,
        run_root,
        formulation,
        instance.seed,
        generation_index,
        instance_source,
    )
    created = datetime.now(UTC)
    record: dict[str, object] = {
        "run_id": run_id,
        "status": "running",
        "created_at_utc": created.isoformat(),
        "experiment_name": experiment.name,
        "kind_id": kind_id,
        "instance_id": instance_id,
        "instance_seed": instance.seed,
        "instance_source": instance_source,
        "instance_hash": instance_hash,
        "formulation": formulation,
        "solver": solver.name,
        "solver_backend": solver.backend,
        "solver_version": gurobi_version(),
        "solver_parameters": solver.parameters,
        "python_version": platform.python_version(),
        "code_revision": code_revision,
        "run_fingerprint": fingerprint,
        "parent_run_id": parent_run_id,
    }
    _write_json(run_root / "run.json", record)

    model = None
    try:
        built = build_model(instance, formulation)
        model = built.model
        parameters = dict(solver.parameters)
        if "LogFile" in parameters:
            raise ValueError(
                "Gurobi LogFile is managed by the runner and must not be set in YAML."
            )
        for name, value in parameters.items():
            model.setParam(name, value)
        model.Params.LogFile = str(run_root / "solver.log")
        model.optimize()
        solution = extract_solution(built)
        result = {
            "solver_status": _status_name(model.Status),
            "solver_status_code": model.Status,
            "runtime_s": model.Runtime,
            "solution_count": model.SolCount,
            "solution": solution,
        }
        _write_json(run_root / "result.json", result)
        record.update(
            {
                "status": "completed",
                "finished_at_utc": datetime.now(UTC).isoformat(),
                "solver_status": result["solver_status"],
                "runtime_s": result["runtime_s"],
                "objective_energy_j": (
                    solution.get("objective_energy_j") if solution is not None else None
                ),
            }
        )
        _write_summary(run_root / "summary.md", record, result)
    except Exception as exc:
        record.update(
            {
                "status": "failed",
                "finished_at_utc": datetime.now(UTC).isoformat(),
                "error": f"{type(exc).__name__}: {exc}",
            }
        )
        _write_json(run_root / "result.json", {"error": record["error"]})
        _write_summary(run_root / "summary.md", record, {})
    finally:
        if model is not None:
            model.dispose()
    _write_json(run_root / "run.json", record)
    return record


def _save_instance(
    root: Path,
    payload: dict[str, object],
    instance: Instance,
    index: int,
    kind_id: str,
    instance_hash: str,
) -> None:
    data_path = root / "instance.json"
    descriptor_path = root / "descriptor.json"
    if data_path.exists() or descriptor_path.exists():
        if not data_path.exists() or not descriptor_path.exists():
            raise ValueError(f"Incomplete saved instance at {root}.")
        existing = json.loads(data_path.read_text(encoding="utf-8"))
        existing_descriptor = json.loads(descriptor_path.read_text(encoding="utf-8"))
        if (
            _hash(existing) != instance_hash
            or existing_descriptor.get("instance_data_hash") != instance_hash
            or existing_descriptor.get("kind_id") != kind_id
        ):
            raise ValueError(f"Instance ID collision at {root}; saved data differs.")
        return
    root.mkdir(parents=True, exist_ok=True)
    descriptor = {
        "instance_id": root.name,
        "generation_index": index,
        "seed": instance.seed,
        "kind_id": kind_id,
        "kind_config_hash": _hash(instance.generation_parameters),
        "generator_version": instance.generator_version,
        "generator_parameters": instance.generation_parameters,
        "instance_data_hash": instance_hash,
    }
    _write_json(data_path, payload)
    _write_json(descriptor_path, descriptor)


def _find_completed_run(solve_root: Path, fingerprint: str) -> str | None:
    runs = solve_root / "runs"
    if not runs.exists():
        return None
    for run_file in sorted(runs.glob("*/run.json")):
        try:
            record = json.loads(run_file.read_text(encoding="utf-8"))
        except OSError, json.JSONDecodeError:
            continue
        if (
            record.get("run_fingerprint") == fingerprint
            and record.get("status") == "completed"
        ):
            return str(record.get("run_id", run_file.parent.name))
    return None


def _latest_config_snapshot(instance_root: Path) -> Path:
    run_records = []
    for run_file in (instance_root / "solves").glob("*/runs/*/run.json"):
        try:
            record = json.loads(run_file.read_text(encoding="utf-8"))
        except OSError, json.JSONDecodeError:
            continue
        if (run_file.parent / "configs" / "resolved-config.json").is_file():
            run_records.append((str(record.get("created_at_utc", "")), run_file.parent))
    if not run_records:
        raise ValueError(
            "The saved instance has no prior run configuration to use for rerun."
        )
    _, latest_run = max(run_records, key=lambda item: item[0])
    return latest_run / "configs"


def _snapshot_configs(
    experiment: ExperimentConfig,
    kind_path: Path,
    solver: SolverConfig,
    run_root: Path,
    formulation: str,
    seed: int,
    generation_index: int,
    instance_source: str,
) -> None:
    config_dir = run_root / "configs"
    config_dir.mkdir()
    shutil.copyfile(experiment.source_path, config_dir / "experiment.yaml")
    shutil.copyfile(kind_path, config_dir / "experiment-kind.yaml")
    shutil.copyfile(solver.source_path, config_dir / "solver.yaml")
    _write_json(
        config_dir / "run-options.json",
        {
            "formulation": formulation,
            "instance_seed": seed,
            "generation_index": generation_index,
            "instance_source": instance_source,
        },
    )
    _write_json(
        config_dir / "resolved-config.json",
        {
            "experiment_name": experiment.name,
            "output_directory": str(experiment.output_directory),
            "experiment_kind_source": str(experiment.experiment_kind_path),
        },
    )


def _write_json(path: Path, data: object) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temp.replace(path)


def _write_summary(
    path: Path, record: dict[str, object], result: dict[str, object]
) -> None:
    solution = result.get("solution")
    energy = solution.get("objective_energy_j") if isinstance(solution, dict) else None
    time_s = solution.get("iteration_time_s") if isinstance(solution, dict) else None
    lines = [
        f"# Run {record.get('run_id', 'unknown')}",
        "",
        f"- Status: `{record.get('status')}`",
        f"- Instance: `{record.get('instance_id')}` "
        f"(seed `{record.get('instance_seed')}`)",
        f"- Formulation: `{record.get('formulation')}`",
        f"- Solver: `{record.get('solver')}`",
    ]
    if energy is not None:
        lines.extend([f"- Energy: {energy:.6g} J", f"- Iteration time: {time_s:.6g} s"])
    if record.get("error"):
        lines.extend(["", f"Error: {record['error']}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _kind_id(kind: dict[str, Any]) -> str:
    name = str(kind.get("name", "kind"))
    return f"{_slug(name)}-{_hash({'kind': kind, 'generator': GENERATOR_VERSION})[:10]}"


def _validate_formulation(formulation: str) -> None:
    if formulation != "full-linearization":
        raise ValueError(f"Unsupported formulation: {formulation!r}.")


def _hash(value: object) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _slug(value: str) -> str:
    slug = "".join(char.lower() if char.isalnum() else "-" for char in value).strip("-")
    while "--" in slug:
        slug = slug.replace("--", "-")
    return slug or "experiment"


def _code_revision() -> str:
    package_dir = Path(__file__).parent
    digest = hashlib.sha256()
    for source in sorted(package_dir.glob("*.py")):
        digest.update(source.name.encode())
        digest.update(source.read_bytes())
    return f"source-sha256:{digest.hexdigest()}"


def _status_name(status: int) -> str:
    status_names = {
        2: "OPTIMAL",
        3: "INFEASIBLE",
        4: "INF_OR_UNBD",
        5: "UNBOUNDED",
        9: "TIME_LIMIT",
        10: "SOLUTION_LIMIT",
        11: "INTERRUPTED",
        12: "NUMERIC",
        13: "SUBOPTIMAL",
    }
    return status_names.get(status, f"GUROBI_STATUS_{status}")
