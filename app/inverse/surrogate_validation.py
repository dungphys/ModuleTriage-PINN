"""Validate a trained surrogate against held-out solver fields."""

from __future__ import annotations

import numpy as np
import torch

from app.inverse.surrogate import T_SCALE, SurrogatePINN
from app.physics.baseline import BaselineParameters, DEFAULT_BASELINE
from app.physics.geometry import DEFAULT_GEOMETRY, ModuleGeometry
from app.physics.solver import Solver


def build_heldout_scenarios(
    n_scenarios: int = 16,
    m_range: tuple[float, float] = (0.6, 3.0),
    c_range: tuple[float, float] = (0.3, 2.0),
    current_range_A: tuple[float, float] = (15.0, 35.0),
    geometry: ModuleGeometry = DEFAULT_GEOMETRY,
    seed: int = 2027,
    include_healthy_anchor: bool = True,
) -> list[dict]:
    """Sample parameter sets independently of the training dataset seed.

    The first scenario is optionally an anchored healthy operating point at
    ``m = c = 1`` and nominal current 27 A when that current is in range.
    """
    if n_scenarios < 1:
        raise ValueError("n_scenarios must be positive")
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
    scenarios: list[dict] = []

    for index in range(n_scenarios):
        if include_healthy_anchor and index == 0:
            m = np.ones(n_cells, dtype=float)
            c = np.ones(n_zones, dtype=float)
            lo, hi = current_range_A
            current_A = 27.0 if lo <= 27.0 <= hi else 0.5 * (lo + hi)
        else:
            m = np.exp(
                rng.uniform(np.log(m_range[0]), np.log(m_range[1]), size=n_cells)
            )
            c = np.exp(
                rng.uniform(np.log(c_range[0]), np.log(c_range[1]), size=n_zones)
            )
            current_A = float(rng.uniform(*current_range_A))

        scenarios.append(
            {
                "scenario_id": f"heldout_{index + 1:03d}",
                "m": m.tolist(),
                "c": c.tolist(),
                "current_A": float(current_A),
            }
        )
    return scenarios


def _model_device(model: torch.nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


@torch.inference_mode()
def evaluate_surrogate_field(
    model: SurrogatePINN,
    scenario: dict,
    spacing_mm: float = 0.5,
    baseline: BaselineParameters = DEFAULT_BASELINE,
    geometry: ModuleGeometry = DEFAULT_GEOMETRY,
    batch_size: int = 16384,
) -> dict:
    """Compare the surrogate to a dense solver field for one parameter set."""
    if spacing_mm <= 0:
        raise ValueError("spacing_mm must be positive")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    m = np.asarray(scenario["m"], dtype=float)
    c = np.asarray(scenario["c"], dtype=float)
    current_A = float(scenario["current_A"])

    solver = Solver(
        geometry=geometry,
        baseline=baseline,
        spacing_mm=spacing_mm,
        heat_gen_mult=tuple(float(value) for value in m),
        cooling_mult=tuple(float(value) for value in c),
        current_I=current_A,
    )
    temperature_true = solver.pde_solver()
    x_grid, y_grid = np.meshgrid(solver.lattice_x, solver.lattice_y)
    n_points = temperature_true.size

    device = _model_device(model)
    x_tensor = torch.as_tensor(
        x_grid.reshape(-1, 1), dtype=torch.float32, device=device
    )
    y_tensor = torch.as_tensor(
        y_grid.reshape(-1, 1), dtype=torch.float32, device=device
    )
    log_m_tensor = torch.as_tensor(
        np.log(m), dtype=torch.float32, device=device
    ).reshape(1, -1).repeat(n_points, 1)
    log_c_tensor = torch.as_tensor(
        np.log(c), dtype=torch.float32, device=device
    ).reshape(1, -1).repeat(n_points, 1)
    current_tensor = torch.full(
        (n_points, 1), current_A, dtype=torch.float32, device=device
    )

    predictions = []
    for start in range(0, n_points, batch_size):
        stop = min(start + batch_size, n_points)
        z_pred = model(
            x_tensor[start:stop],
            y_tensor[start:stop],
            log_m_tensor[start:stop],
            log_c_tensor[start:stop],
            current_tensor[start:stop],
        )
        predictions.append(z_pred.reshape(-1).cpu().numpy())

    z_pred_all = np.concatenate(predictions)
    temperature_pred = (
        float(baseline.coolant_temperature) + T_SCALE * z_pred_all
    ).reshape(temperature_true.shape)
    error = temperature_pred - temperature_true

    return {
        "scenario_id": scenario.get("scenario_id", ""),
        "m": m.tolist(),
        "c": c.tolist(),
        "current_A": current_A,
        "n_points": int(n_points),
        "field_rmse_C": float(np.sqrt(np.mean(error**2))),
        "field_mae_C": float(np.mean(np.abs(error))),
        "field_max_abs_C": float(np.max(np.abs(error))),
    }


def validate_surrogate_fields(
    model: SurrogatePINN,
    n_scenarios: int = 16,
    spacing_mm: float = 0.5,
    seed: int = 2027,
    batch_size: int = 16384,
    include_healthy_anchor: bool = True,
    m_range: tuple[float, float] = (0.6, 3.0),
    c_range: tuple[float, float] = (0.3, 2.0),
    current_range_A: tuple[float, float] = (15.0, 35.0),
    baseline: BaselineParameters = DEFAULT_BASELINE,
    geometry: ModuleGeometry = DEFAULT_GEOMETRY,
) -> dict:
    """Evaluate a surrogate on dense held-out solver fields."""
    model.eval()
    scenarios = build_heldout_scenarios(
        n_scenarios=n_scenarios,
        m_range=m_range,
        c_range=c_range,
        current_range_A=current_range_A,
        geometry=geometry,
        seed=seed,
        include_healthy_anchor=include_healthy_anchor,
    )

    per_scenario = [
        evaluate_surrogate_field(
            model=model,
            scenario=scenario,
            spacing_mm=spacing_mm,
            baseline=baseline,
            geometry=geometry,
            batch_size=batch_size,
        )
        for scenario in scenarios
    ]

    total_points = sum(item["n_points"] for item in per_scenario)
    squared_error_sum = sum(
        item["field_rmse_C"] ** 2 * item["n_points"] for item in per_scenario
    )
    abs_error_sum = sum(
        item["field_mae_C"] * item["n_points"] for item in per_scenario
    )
    scenario_rmses = np.array(
        [item["field_rmse_C"] for item in per_scenario], dtype=float
    )
    worst_index = int(np.argmax(scenario_rmses))

    return {
        "n_scenarios": len(per_scenario),
        "spacing_mm": float(spacing_mm),
        "seed": int(seed),
        "include_healthy_anchor": bool(include_healthy_anchor),
        "n_points": int(total_points),
        "field_rmse_C": float(np.sqrt(squared_error_sum / total_points)),
        "field_mae_C": float(abs_error_sum / total_points),
        "field_max_abs_C": float(
            max(item["field_max_abs_C"] for item in per_scenario)
        ),
        "scenario_rmse_mean_C": float(np.mean(scenario_rmses)),
        "scenario_rmse_median_C": float(np.median(scenario_rmses)),
        "worst_scenario_id": per_scenario[worst_index]["scenario_id"],
        "worst_scenario_rmse_C": float(scenario_rmses[worst_index]),
        "per_scenario": per_scenario,
    }
