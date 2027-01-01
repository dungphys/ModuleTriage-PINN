"""Generate and load solver-supervised training data for the PINN surrogate."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from app.inverse.solver_inverse import sample_temp_field_at_points
from app.inverse.surrogate import T_SCALE
from app.physics.baseline import BaselineParameters, DEFAULT_BASELINE
from app.physics.geometry import DEFAULT_GEOMETRY, ModuleGeometry
from app.physics.solver import Solver


def generate_surrogate_data(
    n_scenarios: int = 256,
    spacing_mm: float = 0.5,
    m_range: tuple[float, float] = (0.6, 3.0),
    c_range: tuple[float, float] = (0.3, 2.0),
    current_range_A: tuple[float, float] = (15.0, 35.0),
    baseline: BaselineParameters = DEFAULT_BASELINE,
    geometry: ModuleGeometry = DEFAULT_GEOMETRY,
    points_per_field: int = 1024,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Solve sampled scenarios and return arrays suitable for PINN training.

    Multipliers are sampled log-uniformly so that small and large factors are
    represented evenly. Each field is sampled at random continuous points with
    bilinear interpolation. The stored target is the dimensionless rise
    ``z = (T - coolant_C) / T_SCALE`` so it is independent of the coolant
    offset.
    """
    if n_scenarios < 1:
        raise ValueError("n_scenarios must be positive")
    if points_per_field < 1:
        raise ValueError("points_per_field must be positive")
    if spacing_mm <= 0:
        raise ValueError("spacing_mm must be positive")

    for name, bounds in (
        ("m_range", m_range),
        ("c_range", c_range),
        ("current_range_A", current_range_A),
    ):
        lo, hi = bounds
        if lo <= 0 or hi <= lo:
            raise ValueError(f"{name} must satisfy 0 < lo < hi")

    rng = np.random.default_rng(seed)

    n_cells = len(geometry.cells)
    n_zones = len(geometry.cooling_zones)

    log_m_arr = np.empty((n_scenarios, n_cells), dtype=np.float32)
    log_c_arr = np.empty((n_scenarios, n_zones), dtype=np.float32)
    current_arr = np.empty(n_scenarios, dtype=np.float32)
    x_arr = np.empty((n_scenarios, points_per_field), dtype=np.float32)
    y_arr = np.empty((n_scenarios, points_per_field), dtype=np.float32)
    z_arr = np.empty((n_scenarios, points_per_field), dtype=np.float32)

    for k in range(n_scenarios):
        log_m = rng.uniform(
            np.log(m_range[0]), np.log(m_range[1]), size=n_cells
        )
        log_c = rng.uniform(
            np.log(c_range[0]), np.log(c_range[1]), size=n_zones
        )
        current_A = float(rng.uniform(*current_range_A))

        m = np.exp(log_m)
        c = np.exp(log_c)

        solver = Solver(
            baseline=baseline,
            geometry=geometry,
            heat_gen_mult=tuple(float(v) for v in m),
            cooling_mult=tuple(float(v) for v in c),
            current_I=current_A,
            spacing_mm=spacing_mm,
        )

        temperature = solver.pde_solver()

        x_sample = rng.uniform(0.0, geometry.length_x, size=points_per_field)
        y_sample = rng.uniform(0.0, geometry.length_y, size=points_per_field)
        points = np.stack([x_sample, y_sample], axis=1)

        T_sample = sample_temp_field_at_points(
            temp_field=temperature,
            lattice_x=solver.lattice_x,
            lattice_y=solver.lattice_y,
            points_mm=points,
        )
        z_sample = (T_sample - float(baseline.coolant_temperature)) / T_SCALE

        log_m_arr[k] = log_m
        log_c_arr[k] = log_c
        current_arr[k] = current_A
        x_arr[k] = x_sample
        y_arr[k] = y_sample
        z_arr[k] = z_sample

    return {
        "log_m": log_m_arr,
        "log_c": log_c_arr,
        "current_A": current_arr,
        "x_mm": x_arr,
        "y_mm": y_arr,
        "z": z_arr,
        "spacing_mm": np.asarray(spacing_mm, dtype=np.float32),
        "t_scale": np.asarray(T_SCALE, dtype=np.float32),
        "coolant_C": np.asarray(baseline.coolant_temperature, dtype=np.float32),
    }


def save_surrogate_data(path: str | Path, data: dict[str, np.ndarray]) -> None:
    """Save generated arrays in compressed NumPy format."""
    output = Path(path)
    if not output.suffix:
        output = output.with_suffix(".npz")
    if output.suffix != ".npz":
        raise ValueError("Surrogate data path must end with .npz")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **data)


def load_surrogate_data(path: str | Path) -> dict[str, np.ndarray]:
    """Load a dataset previously written by save_surrogate_data."""
    input_path = Path(path)
    if not input_path.exists():
        raise FileNotFoundError(f"Surrogate dataset not found: {input_path}")
    with np.load(input_path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}
