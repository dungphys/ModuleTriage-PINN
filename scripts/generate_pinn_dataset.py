"""Generate a solver-supervised dataset for training the PINN surrogate."""

from __future__ import annotations

import argparse
from pathlib import Path

from app.inverse.surrogate_data import generate_surrogate_data, save_surrogate_data


def generate(
    out_path: str | Path,
    n_scenarios: int = 1024,
    points_per_field: int = 1024,
    spacing_mm: float = 0.5,
    seed: int = 42,
    healthy_fraction: float = 0.1,
    include_sensor_points: bool = True,
    boundary_points_per_field: int = 128,
) -> None:
    """Generate a surrogate dataset and save it as a compressed .npz file."""
    data = generate_surrogate_data(
        n_scenarios=n_scenarios,
        points_per_field=points_per_field,
        spacing_mm=spacing_mm,
        seed=seed,
        healthy_fraction=healthy_fraction,
        include_sensor_points=include_sensor_points,
        boundary_points_per_field=boundary_points_per_field,
    )
    save_surrogate_data(out_path, data)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/pinn_dataset.npz"),
        help="Output .npz path for the generated dataset",
    )
    parser.add_argument(
        "--n-scenarios",
        type=int,
        default=1024,
        help="Number of parameter sets (m, c, current) to solve",
    )
    parser.add_argument(
        "--points-per-field",
        type=int,
        default=1024,
        help="Number of spatial points sampled from each solver field",
    )
    parser.add_argument(
        "--spacing-mm",
        type=float,
        default=0.5,
        help="Solver grid spacing in millimetres (use 1.0 for quick development)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for parameter and point sampling",
    )
    parser.add_argument(
        "--healthy-fraction",
        type=float,
        default=0.1,
        help="Fraction of scenarios anchored at healthy m = c = 1",
    )
    parser.add_argument(
        "--boundary-points",
        type=int,
        default=128,
        help="Number of boundary points sampled per field",
    )
    parser.add_argument(
        "--no-sensor-points",
        action="store_false",
        dest="include_sensor_points",
        help="Do not reserve the eight sensor coordinates in each field",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate(
        out_path=args.out,
        n_scenarios=args.n_scenarios,
        points_per_field=args.points_per_field,
        spacing_mm=args.spacing_mm,
        seed=args.seed,
        healthy_fraction=args.healthy_fraction,
        include_sensor_points=args.include_sensor_points,
        boundary_points_per_field=args.boundary_points,
    )
