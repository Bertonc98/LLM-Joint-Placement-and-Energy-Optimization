"""Command-line entry point."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from .runner import rerun_instance, run_experiment, run_instance_file


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="llm-joint-placement-and-energy-optimization",
        description="Run reproducible joint-placement energy experiments.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run", help="generate instances and solve them")
    run_parser.add_argument("--experiment", type=Path, required=True)
    run_parser.add_argument("--solver-config", type=Path, required=True)
    run_parser.add_argument(
        "--formulation", choices=("full-linearization",), default="full-linearization"
    )
    import_parser = commands.add_parser(
        "run-instance", help="import and solve one saved canonical instance"
    )
    import_parser.add_argument("--experiment", type=Path, required=True)
    import_parser.add_argument("--instance-file", type=Path, required=True)
    import_parser.add_argument("--solver-config", type=Path, required=True)
    import_parser.add_argument(
        "--formulation", choices=("full-linearization",), default="full-linearization"
    )
    rerun_parser = commands.add_parser("rerun", help="solve a saved instance again")
    rerun_parser.add_argument("--instance-dir", type=Path, required=True)
    rerun_parser.add_argument("--solver-config", type=Path, required=True)
    rerun_parser.add_argument(
        "--formulation", choices=("full-linearization",), default="full-linearization"
    )
    args = parser.parse_args(argv)

    if args.command == "run":
        try:
            records = run_experiment(
                args.experiment, args.solver_config, args.formulation
            )
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        failures = 0
        for record in records:
            status = record.get("status")
            run_id = record.get("run_id", "already completed")
            print(f"{record.get('instance_id')}: {status} ({run_id})")
            if status == "failed":
                failures += 1
        return int(failures > 0)
    if args.command == "run-instance":
        try:
            record = run_instance_file(
                args.experiment,
                args.instance_file,
                args.solver_config,
                args.formulation,
            )
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        run_id = record.get("run_id", "already completed")
        print(f"{record.get('instance_id')}: {record.get('status')} ({run_id})")
        return int(record.get("status") == "failed")
    if args.command == "rerun":
        try:
            record = rerun_instance(
                args.instance_dir, args.solver_config, args.formulation
            )
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        run_id = record.get("run_id", "already completed")
        print(f"{record.get('instance_id')}: {record.get('status')} ({run_id})")
        return int(record.get("status") == "failed")
    return 2
