from __future__ import annotations

from copy import deepcopy
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory

import gurobipy as gp
import yaml

from llm_joint_placement_and_energy_optimization.generator import generate_instance
from llm_joint_placement_and_energy_optimization.instances import Instance
from llm_joint_placement_and_energy_optimization.milp import (
    build_model,
    extract_solution,
)
from llm_joint_placement_and_energy_optimization.runner import (
    rerun_instance,
    run_experiment,
    run_instance_file,
)


def small_kind() -> dict[str, object]:
    return {
        "name": "tiny",
        "memory_profile": "llama",
        "workload": {
            "stage_count": 2,
            "layer_count": 2,
            "batch_size": 4,
            "microbatch_tiers": [1, 2, 4],
            "sequence_length": 8,
            "model_dimension": 16,
            "attention_heads": 4,
            "key_value_heads": 2,
            "feed_forward_dimension": 32,
            "vocabulary_size": 20,
            "sharded_parameters_per_block": 100,
            "replicated_parameters_per_block": 10,
            "max_iteration_time_s": 10.0,
        },
        "infrastructure": {
            "data_centers": ["dc"],
            "tp_degrees": [1],
            "gpus_per_tp": {1: 1},
            "gpu_types": {
                "gpu": {
                    "available_gpus": {"dc": 2},
                    "memory_per_gpu": 1_000_000.0,
                    "busy_power_w": 20.0,
                    "wait_power_w": 5.0,
                    "optimizer_update_s_range": [0.1, 0.2],
                    "tp_speedup": {1: 1.0},
                    "timing": {
                        direction: {
                            "intercept_s_range": [0.001, 0.002],
                            "per_sample_layer_s_range": [0.01, 0.02],
                            "per_sample_input_boundary_s_range": [0.002, 0.004],
                            "per_sample_output_boundary_s_range": [0.003, 0.005],
                        }
                        for direction in ("forward", "backward")
                    },
                }
            },
        },
        "communication": {
            "same_center_delay_s_range": [0.01, 0.01],
            "cross_center_delay_s_range": [0.1, 0.1],
        },
    }


def test_synthetic_instance_is_reproducible_by_seed() -> None:
    kind = small_kind()
    first = generate_instance(kind, seed=123)
    repeated = generate_instance(kind, seed=123)
    different = generate_instance(kind, seed=124)

    assert first.to_dict() == repeated.to_dict()
    assert first.to_dict() != different.to_dict()
    assert Instance.from_dict(first.to_dict()).to_dict() == first.to_dict()


def test_full_linearization_solves_and_respects_invariants() -> None:
    instance = generate_instance(small_kind(), seed=10)
    built = build_model(instance)
    built.model.Params.OutputFlag = 0
    built.model.optimize()

    try:
        assert built.model.Status == gp.GRB.OPTIMAL
        result = extract_solution(built)
        assert result is not None
        assert result["iteration_time_s"] <= instance.max_iteration_time_s
        assert result["objective_energy_j"] >= 0
        stages = result["stages"]
        assert isinstance(stages, list)
        assigned_layers = [layer for stage in stages for layer in stage["layers"]]
        assert sorted(assigned_layers) == [1, 2]
        assert isclose(
            sum(stage["energy_j"] for stage in stages), result["objective_energy_j"]
        )
        assert all(
            stage["memory_per_gpu_bytes"] <= instance.memory_per_gpu[("dc", "gpu")]
            for stage in stages
        )
    finally:
        built.model.dispose()


def test_microbatch_tiers_must_divide_batch_size() -> None:
    kind = deepcopy(small_kind())
    kind["workload"]["microbatch_tiers"] = [3]  # type: ignore[index]

    try:
        generate_instance(kind, seed=1)
    except ValueError as exc:
        assert "divisors" in str(exc)
    else:
        raise AssertionError("a non-divisor microbatch tier should be rejected")


def test_runner_skips_duplicates_and_reruns_saved_instance() -> None:
    with TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        config_dir = root / "configs"
        config_dir.mkdir()
        kind_path = config_dir / "kind.yaml"
        kind_path.write_text(yaml.safe_dump(small_kind()), encoding="utf-8")
        experiment_path = config_dir / "experiment.yaml"
        experiment_path.write_text(
            "name: test-runner\n"
            "experiment_kind: kind.yaml\n"
            "instance_count: 1\n"
            "seed_policy:\n  start: 17\n  step: 1\n"
            "output_directory: ../results\n",
            encoding="utf-8",
        )
        solver_path = config_dir / "solver.yaml"
        solver_path.write_text(
            "name: test-solver\nbackend: gurobi\nparameters:\n"
            "  OutputFlag: 0\n  TimeLimit: 10\n",
            encoding="utf-8",
        )

        first = run_experiment(experiment_path, solver_path, "full-linearization")[0]
        duplicate = run_experiment(experiment_path, solver_path, "full-linearization")[
            0
        ]
        assert first["status"] == "completed"
        assert duplicate["status"] == "skipped_duplicate"

        saved_instance = (
            root
            / "results"
            / "test-runner"
            / "kinds"
            / str(first["kind_id"])
            / "instances"
            / str(first["instance_id"])
        )
        changed_solver_path = config_dir / "solver-changed.yaml"
        changed_solver_path.write_text(
            "name: test-solver-tight-gap\nbackend: gurobi\nparameters:\n"
            "  OutputFlag: 0\n  TimeLimit: 10\n  MIPGap: 0.02\n",
            encoding="utf-8",
        )
        rerun = rerun_instance(
            saved_instance, changed_solver_path, "full-linearization"
        )
        assert rerun["status"] == "completed"
        assert rerun["parent_run_id"] == first["run_id"]

        imported_experiment_path = config_dir / "imported-experiment.yaml"
        imported_experiment_path.write_text(
            "name: test-import\n"
            "experiment_kind: kind.yaml\n"
            "instance_count: 1\n"
            "seed_policy:\n  start: 17\n  step: 1\n"
            "output_directory: ../results\n",
            encoding="utf-8",
        )
        imported = run_instance_file(
            imported_experiment_path,
            saved_instance / "instance.json",
            solver_path,
            "full-linearization",
        )
        assert imported["status"] == "completed"
        assert str(imported["instance_id"]).startswith("instance-import-")
