#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect Ultralytics benchmark results into one CSV/JSON file.")
    parser.add_argument(
        "--project",
        default="runs/same_level",
        help="Ultralytics project directory containing one subdirectory per run.",
    )
    parser.add_argument(
        "--output",
        default="runs/same_level/summary.json",
        help="Path to the aggregated output file. Suffix must be .json or .csv.",
    )
    return parser.parse_args()


def to_float(row: dict, key: str) -> float | None:
    value = row.get(key)
    if value in (None, ""):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def normalize_row(row: dict) -> dict:
    return {key.strip(): value.strip() if isinstance(value, str) else value for key, value in row.items()}


def best_row(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("results.csv is empty")
    if "fitness" in rows[0]:
        return max(rows, key=lambda row: to_float(row, "fitness") if to_float(row, "fitness") is not None else float("-inf"))
    return rows[-1]


def collect_run(run_dir: Path) -> dict | None:
    results_file = run_dir / "results.csv"
    if not results_file.exists():
        return None

    with results_file.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = [normalize_row(row) for row in reader]

    best = best_row(rows)
    return {
        "run_dir": str(run_dir),
        "run_name": run_dir.name,
        "epoch": to_float(best, "epoch"),
        "fitness": to_float(best, "fitness"),
        "precision": to_float(best, "metrics/precision(B)"),
        "recall": to_float(best, "metrics/recall(B)"),
        "map50": to_float(best, "metrics/mAP50(B)"),
        "map50_95": to_float(best, "metrics/mAP50-95(B)"),
    }


def write_json(output: Path, rows: list[dict]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rows, indent=2), encoding="utf-8")


def write_csv(output: Path, rows: list[dict]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["run_name", "epoch", "fitness", "precision", "recall", "map50", "map50_95", "run_dir"]
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    project_dir = Path(args.project).expanduser()
    rows = []
    for run_dir in sorted(project_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        result = collect_run(run_dir)
        if result is not None:
            rows.append(result)

    output = Path(args.output).expanduser()
    if output.suffix == ".json":
        write_json(output, rows)
    elif output.suffix == ".csv":
        write_csv(output, rows)
    else:
        raise ValueError("output suffix must be .json or .csv")

    print(f"Collected {len(rows)} runs into {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
