"""Generate and load solver-supervised training data for the PINN surrogate."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from app.inverse.solver_inverse import sample_temp_field_at_points
from app.inverse.surrogate import T_SCALE
from app.physics.baseline import BaselineParameters, DEFAULT_BASELINE
from app.physics.geometry import DEFAULT_GEOMETRY, ModuleGeometry
from app.physics.solver import Solver


def _sample_boundary_points(
    count: int,
    length_x: float,
    length_y: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample points uniformly by arc length on the module boundary."""
    if count < 0:
        raise ValueError("boundary point count must be non-negative")
    if count == 0:
        return np.empty((0, 2), dtype=float)

    perimeter = 2.0 * (length_x + length_y)
    arc = rng.uniform(0.0, perimeter, size=count)
    x = np.empty(count, dtype=float)
    y = np.empty(count, dtype=float)

    bottom = arc < length_x
    right = (arc >= length_x) & (arc < length_x + length_y)
    top = (arc >= length_x + length_y) & (arc < 2.0 * length_x + length_y)
    left = arc >= 2.0 * length_x + length_y

    x[bottom] = arc[bottom]
    y[bottom] = 0.0
    x[right] = length_x
    y[right] = arc[right] - length_x
    x[top] = 2.0 * length_x + length_y - arc[top]
    y[top] = length_y
    x[left] = 0.0
    y[left] = perimeter - arc[left]

    return np.stack([x, y], axis=1)


def generate_surrogate_data(
    n_scenarios: int = 1024,
    spacing_mm: float = 0.5,
    m_range: tuple[float, float] = (0.6, 3.0),
    c_range: tuple[float, float] = (0.3, 2.0),
    current_range_A: tuple[float, float] = (15.0, 35.0),
    baseline: BaselineParameters = DEFAULT_BASELINE,
    geometry: ModuleGeometry = DEFAULT_GEOMETRY,
    points_per_field: int = 1024,
    seed: int = 42,
    healthy_fraction: float = 0.1,
    include_sensor_points: bool = True,
    boundary_points_per_field: int | None = None,
) -> dict[str, np.ndarray]:
    """Solve sampled scenarios and return arrays suitable for PINN training.

    Multipliers are sampled log-uniformly so that small and large factors are
    represented evenly. A fraction of scenarios is anchored at the healthy
    point ``m = c = 1``. Each field includes the eight sensor positions, random
    boundary points, and random interior points; the remaining coordinates are
    sampled continuously across the domain. The stored target is the
    dimensionless rise ``z = (T - coolant_C) / T_SCALE`` so it is independent
    of the coolant offset.
    """
    if n_scenarios < 1:
        raise ValueError("n_scenarios must be positive")
    if points_per_field < 1:
        raise ValueError("points_per_field must be positive")
    if spacing_mm <= 0:
        raise ValueError("spacing_mm must be positive")
    if not (0.0 <= healthy_fraction <= 1.0):
        raise ValueError("healthy_fraction must be between 0 and 1")
    if boundary_points_per_field is not None and boundary_points_per_field < 0:
        raise ValueError("boundary_points_per_field must be non-negative")

    for name, bounds in (
        ("m_range", m_range),
        ("c_range", c_range),
        ("current_range_A", current_range_A),
    ):
        lo, hi = bounds
        if lo <= 0 or hi <= lo:
            raise ValueError(f"{name} must satisfy 0 < lo < hi")

    n_cells = len(geometry.cells)
    n_zones = len(geometry.cooling_zones)
    sensor_points = (
        np.asarray([sensor.position for sensor in geometry.sensors], dtype=float)
        if include_sensor_points
        else np.empty((0, 2), dtype=float)
    )
    n_sensor_points = sensor_points.shape[0]
    available_after_sensors = points_per_field - n_sensor_points
    if available_after_sensors < 0:
        raise ValueError(
            "points_per_field must be at least the number of sensor points "
            "when include_sensor_points is enabled"
        )
    if boundary_points_per_field is None:
        boundary_points_per_field = min(
            128,
            max(0, points_per_field // 8),
            available_after_sensors,
        )
    if boundary_points_per_field > available_after_sensors:
        raise ValueError(
            "points_per_field must be at least the number of sensor points "
            "(when included) plus boundary_points_per_field"
        )
    reserved_points = n_sensor_points + boundary_points_per_field

    n_healthy_anchors = 0
    if healthy_fraction > 0.0:
        n_healthy_anchors = max(1, int(round(n_scenarios * healthy_fraction)))
        n_healthy_anchors = min(n_healthy_anchors, n_scenarios)

    rng = np.random.default_rng(seed)

    log_m_arr = np.empty((n_scenarios, n_cells), dtype=np.float32)
    log_c_arr = np.empty((n_scenarios, n_zones), dtype=np.float32)
    current_arr = np.empty(n_scenarios, dtype=np.float32)
    x_arr = np.empty((n_scenarios, points_per_field), dtype=np.float32)
    y_arr = np.empty((n_scenarios, points_per_field), dtype=np.float32)
    z_arr = np.empty((n_scenarios, points_per_field), dtype=np.float32)

    for k in range(n_scenarios):
        if k < n_healthy_anchors:
            log_m = np.zeros(n_cells, dtype=float)
            log_c = np.zeros(n_zones, dtype=float)
        else:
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

        boundary_points = _sample_boundary_points(
            boundary_points_per_field,
            geometry.length_x,
            geometry.length_y,
            rng,
        )
        n_interior = points_per_field - reserved_points
        interior_points = np.stack(
            [
                rng.uniform(0.0, geometry.length_x, size=n_interior),
                rng.uniform(0.0, geometry.length_y, size=n_interior),
            ],
            axis=1,
        )
        points = np.concatenate(
            [sensor_points, boundary_points, interior_points], axis=0
        )
        x_sample = points[:, 0].astype(np.float32)
        y_sample = points[:, 1].astype(np.float32)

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
        z_arr[k] = z_sample.astype(np.float32)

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
        "healthy_fraction": np.asarray(healthy_fraction, dtype=np.float32),
        "n_healthy_anchors": np.asarray(n_healthy_anchors, dtype=np.int32),
        "sensor_points_per_field": np.asarray(
            n_sensor_points, dtype=np.int32
        ),
        "boundary_points_per_field": np.asarray(
            boundary_points_per_field, dtype=np.int32
        ),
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
