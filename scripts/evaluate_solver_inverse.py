"""Evaluate the solver-based inverse on demo scenarios and record a report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from app.inverse.classification import classify_faults
from app.inverse.data import get_inputs
from app.inverse.evaluation import load_truth, multiplier_metrics
from app.inverse.solver_inverse import fit_scenario


def evaluate_scenario(spacing_mm: float = 0.5) -> list[dict]:
    truth = load_truth()
    records = get_inputs()
    report: list[dict] = []

    for record in records:
        scenario_id = record["scenario_id"]
        if scenario_id not in truth:
            raise ValueError(
                f"Scenario {scenario_id!r} is missing from demo_truth.csv"
            )

        out = fit_scenario(record=record, spacing_mm=spacing_mm)
        truth_record = truth[scenario_id]
        metrics = multiplier_metrics(
            out["m"],
            out["c"],
            truth_record["true_m"],
            truth_record["true_c"],
        )
        report.append(
            {
                "scenario_id": scenario_id,
                "true_m": truth_record["true_m"].tolist(),
                "predicted_m": [float(value) for value in out["m"]],
                "true_c": truth_record["true_c"].tolist(),
                "predicted_c": [float(value) for value in out["c"]],
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
                "max_abs": metrics["max_abs"],
                "sensor_rmse_C": float(out["sensor_rmse_C"]),
                "fault category": classify_faults(out["m"], out["c"]),
            }
        )

    return report


def summarize_report(report: list[dict]) -> dict:
    if not report:
        return {
            "mae": 0.0,
            "rmse": 0.0,
            "max_abs": 0.0,
            "mean_sensor_rmse_C": None,
            "n_scenarios": 0,
        }

    overall = multiplier_metrics(
        [item["predicted_m"] for item in report],
        [item["predicted_c"] for item in report],
        [item["true_m"] for item in report],
        [item["true_c"] for item in report],
    )
    sensor_rmses = [
        item["sensor_rmse_C"]
        for item in report
        if item.get("sensor_rmse_C") is not None
    ]
    return {
        "mae": overall["mae"],
        "rmse": overall["rmse"],
        "max_abs": overall["max_abs"],
        "mean_sensor_rmse_C": (
            float(np.mean(sensor_rmses)) if sensor_rmses else None
        ),
        "n_scenarios": len(report),
    }


def write_report(path: str | Path, report: list[dict]) -> dict:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    summary = summarize_report(report)
    with output.open("w") as stream:
        json.dump({"scenarios": report, "overall": summary}, stream, indent=2)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--spacing-mm",
        type=float,
        default=0.5,
        help="Solver grid spacing in millimetres",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/solver_inverse_eval.json"),
        help="Output JSON report path",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = evaluate_scenario(spacing_mm=args.spacing_mm)

    header = (
        f"{'scenario_id':28s} {'sensor_RMSE':>11s} {'MAE':>6s} {'RMSE':>6s} "
        f"{'max':>6s}  {'category':20s}"
    )
    print(header)
    print("-" * len(header))
    for item in report:
        category = item["fault category"]["category"]
        print(
            f"{item['scenario_id']:28s} "
            f"{item['sensor_rmse_C']:11.4f} "
            f"{item['mae']:6.3f} {item['rmse']:6.3f} {item['max_abs']:6.3f}  "
            f"{category:20s}"
        )

    summary = write_report(args.out, report)
    sensor_text = (
        "n/a"
        if summary["mean_sensor_rmse_C"] is None
        else f"{summary['mean_sensor_rmse_C']:.4f}"
    )
    print(
        f"\nOverall: MAE={summary['mae']:.4f} RMSE={summary['rmse']:.4f} "
        f"max_abs={summary['max_abs']:.4f} "
        f"mean_sensor_RMSE={sensor_text} C "
        f"n_scenarios={summary['n_scenarios']}"
    )
    print(f"Saved report to {args.out}")


if __name__ == "__main__":
    main()
