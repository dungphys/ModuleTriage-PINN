"""Validate the trained PINN surrogate against held-out dense solver fields."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.inverse.surrogate import load_surrogate_checkpoint
from app.inverse.surrogate_validation import validate_surrogate_fields


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("data/pinn_surrogate.pt"),
        help="Trained SurrogatePINN checkpoint",
    )
    parser.add_argument(
        "--n-scenarios",
        type=int,
        default=16,
        help="Number of independently sampled held-out parameter sets",
    )
    parser.add_argument(
        "--spacing-mm",
        type=float,
        default=0.5,
        help="Solver grid spacing for held-out reference fields",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2027,
        help="Seed for held-out scenario sampling (independent of training)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16384,
        help="Points per surrogate forward batch",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/surrogate_field_validation.json"),
        help="Output JSON report path",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model, metadata = load_surrogate_checkpoint(args.checkpoint)
    report = validate_surrogate_fields(
        model=model,
        n_scenarios=args.n_scenarios,
        spacing_mm=args.spacing_mm,
        seed=args.seed,
        batch_size=args.batch_size,
    )

    print(
        f"Checkpoint: {args.checkpoint} "
        f"(training val_rmse_C={metadata.get('val_rmse_C')})"
    )
    print(
        f"{'scenario_id':14s} {'RMSE_C':>9s} {'MAE_C':>9s} "
        f"{'max_abs_C':>10s} {'points':>8s}"
    )
    print("-" * 56)
    for item in report["per_scenario"]:
        print(
            f"{item['scenario_id']:14s} "
            f"{item['field_rmse_C']:9.4f} "
            f"{item['field_mae_C']:9.4f} "
            f"{item['field_max_abs_C']:10.4f} "
            f"{item['n_points']:8d}"
        )
    print(
        f"\nHeld-out dense field RMSE={report['field_rmse_C']:.4f} C "
        f"MAE={report['field_mae_C']:.4f} C "
        f"max_abs={report['field_max_abs_C']:.4f} C "
        f"over {report['n_scenarios']} scenarios "
        f"({report['n_points']} grid points, spacing={report['spacing_mm']} mm)"
    )
    print(
        f"Per-scenario RMSE mean={report['scenario_rmse_mean_C']:.4f} C "
        f"median={report['scenario_rmse_median_C']:.4f} C "
        f"worst={report['worst_scenario_rmse_C']:.4f} C "
        f"({report['worst_scenario_id']})"
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_metadata": metadata,
        **report,
    }
    with args.out.open("w") as stream:
        json.dump(payload, stream, indent=2)
    print(f"Saved report to {args.out}")


if __name__ == "__main__":
    main()
