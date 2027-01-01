import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from app.physics.baseline import DEFAULT_BASELINE
from app.physics.geometry import DEFAULT_GEOMETRY
from app.physics.solver import Solver

SCENARIOS = (
    {
        "scenario_id": "healthy",
        "description": "All cells and cooling zones at baseline",
        "heat_gen_mult": (1.0, 1.0, 1.0, 1.0),
        "cooling_mult": (1.0, 1.0, 1.0, 1.0),
        "current_A": 27.0,
        "coolant_C": 25.0,
    },
    {
        "scenario_id": "cell2_hot",
        "description": "Cell 2 generates extra heat",
        "heat_gen_mult": (1.0, 2.0, 1.0, 1.0),
        "cooling_mult": (1.0, 1.0, 1.0, 1.0),
        "current_A": 27.0,
        "coolant_C": 25.0,
    },
    {
        "scenario_id": "cell24_hot",
        "description": "Cells 2 and 4 generates extra heat",
        "heat_gen_mult": (1.0, 2.0, 1.0, 1.8),
        "cooling_mult": (1.0, 1.0, 1.0, 1.0),
        "current_A": 27.0,
        "coolant_C": 25.0,
    },
    {
        "scenario_id": "cool1_blocked",
        "description": "Cooling zone 1 (bottom) degraded",
        "heat_gen_mult": (1.0, 1.0, 1.0, 1.0),
        "cooling_mult": (0.5, 1.0, 1.0, 1.0),
        "current_A": 27.0,
        "coolant_C": 25.0,
    },
    {
        "scenario_id": "cool23_blocked",
        "description": "Cooling zones 2 and 3 degraded",
        "heat_gen_mult": (1.0, 1.0, 1.0, 1.0),
        "cooling_mult": (1.0, 0.5, 0.65, 1.0),
        "current_A": 27.0,
        "coolant_C": 25.0,
    },
    {
        "scenario_id": "cell2_hot_cool3_blocked",
        "description": "Combined cell 2 overheating and top cooling degradation",
        "heat_gen_mult": (1.0, 2.0, 1.0, 1.0),
        "cooling_mult": (1.0, 1.0, 0.6, 1.0),
        "current_A": 27.0,
        "coolant_C": 25.0,
    },
    {
        "scenario_id": "cell3_low_heat",
        "description": "Benign low heat generation in cell 3",
        "heat_gen_mult": (1.0, 1.0, 0.7, 1.0),
        "cooling_mult": (1.0, 1.0, 1.0, 1.0),
        "current_A": 27.0,
        "coolant_C": 25.0,
    },
    {
        "scenario_id": "improved_cooling",
        "description": "Benign stronger cooling on zone 2",
        "heat_gen_mult": (1.0, 1.0, 1.0, 1.0),
        "cooling_mult": (1.0, 1.3, 1.0, 1.0),
        "current_A": 27.0,
        "coolant_C": 25.0,
    },
)

def sample_sensor_temperatures(solver: Solver, T: np.ndarray) -> dict[str, float]:
    """Bilinearly sample the solved temperature field at sensor positions."""
    xs = np.asarray(solver.lattice_x, dtype=float)
    ys = np.asarray(solver.lattice_y, dtype=float)

    values: dict[str, float] = {}
    for sensor in solver.geometry.sensors:
        x, y = sensor.position

        ix = int(np.searchsorted(xs, x) - 1)
        iy = int(np.searchsorted(ys, y) - 1)
        ix = min(max(ix, 0), xs.size - 2)
        iy = min(max(iy, 0), ys.size - 2)

        tx = (x - xs[ix]) / (xs[ix + 1] - xs[ix])
        ty = (y - ys[iy]) / (ys[iy + 1] - ys[iy])

        value = (
            (1.0 - tx) * (1.0 - ty) * T[iy, ix]
            + tx * (1.0 - ty) * T[iy, ix + 1]
            + (1.0 - tx) * ty * T[iy + 1, ix]
            + tx * ty * T[iy + 1, ix + 1]
        )
        values[sensor.label] = float(value)

    return values


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

def generate(
    out_dir: Path,
    spacing_mm: float,
    noise_sigma: float,
    seed: int,
) -> None:
    sensors = DEFAULT_GEOMETRY.sensors
    sensor_labels = [sensor.label for sensor in sensors]

    input_rows: list[dict[str, object]] = []
    truth_rows: list[dict[str, object]] = []

    for index, scenario in enumerate(SCENARIOS):
        scenario_seed = seed
        baseline = replace(
            DEFAULT_BASELINE,
            coolant_temperature=float(scenario["coolant_C"]),
        )
        solver = Solver(
            geometry=DEFAULT_GEOMETRY,
            baseline=baseline,
            spacing_mm=spacing_mm,
            heat_gen_mult=tuple(scenario["heat_gen_mult"]),
            cooling_mult=tuple(scenario["cooling_mult"]),
            current_I=float(scenario["current_A"]),
        )
        T = solver.pde_solver()
        true_readings = sample_sensor_temperatures(solver, T)

        rng = np.random.default_rng(scenario_seed)
        noisy_readings = {
            label: float(true_readings[label] + rng.normal(0.0, noise_sigma))
            for label in sensor_labels
        }

        input_row: dict[str, object] = {
            "scenario_id": scenario["scenario_id"],
            "module_id": "default",
            "current_A": scenario["current_A"],
            "coolant_C": scenario["coolant_C"],
        }
        input_row.update(
            {label: round(noisy_readings[label], 6) for label in sensor_labels}
        )
        input_rows.append(input_row)

        truth_row: dict[str, object] = {
            "scenario_id": scenario["scenario_id"],
            "description": scenario["description"],
            "m1": scenario["heat_gen_mult"][0],
            "m2": scenario["heat_gen_mult"][1],
            "m3": scenario["heat_gen_mult"][2],
            "m4": scenario["heat_gen_mult"][3],
            "c1": scenario["cooling_mult"][0],
            "c2": scenario["cooling_mult"][1],
            "c3": scenario["cooling_mult"][2],
            "c4": scenario["cooling_mult"][3],
            "noise_sigma_C": noise_sigma,
            "seed": scenario_seed,
            "spacing_mm": spacing_mm,
        }
        truth_row.update(
            {
                f"true_{label}": round(true_readings[label], 6)
                for label in sensor_labels
            }
        )
        truth_rows.append(truth_row)

        print(
            f"{scenario['scenario_id']}: "
            f"Tmax={T.max():.3f} C, "
            f"Tmin={T.min():.3f} C"
        )

    input_fields = ["scenario_id", "module_id", "current_A", "coolant_C", *sensor_labels]
    truth_fields = [
        "scenario_id",
        "description",
        "m1",
        "m2",
        "m3",
        "m4",
        "c1",
        "c2",
        "c3",
        "c4",
        "noise_sigma_C",
        "seed",
        "spacing_mm",
        *[f"true_{label}" for label in sensor_labels],
    ]

    inputs_path = out_dir / "demo_inputs.csv"
    truth_path = out_dir / "demo_truth.csv"
    write_csv(inputs_path, input_fields, input_rows)
    write_csv(truth_path, truth_fields, truth_rows)

    print(f"Wrote {inputs_path}")
    print(f"Wrote {truth_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data"),
        help="Directory for demo_inputs.csv and demo_truth.csv",
    )
    parser.add_argument(
        "--spacing-mm",
        type=float,
        default=0.5,
        help="Solver grid spacing in millimetres",
    )
    parser.add_argument(
        "--noise-sigma",
        type=float,
        default=0.2,
        help="Sensor measurement noise standard deviation in degrees C",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed; each scenario uses seed + scenario index",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate(
        out_dir=args.out_dir,
        spacing_mm=args.spacing_mm,
        noise_sigma=args.noise_sigma,
        seed=args.seed,
    )

            
        
