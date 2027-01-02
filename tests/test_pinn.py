import numpy as np
import pytest
import torch

from app.inverse.data import get_inputs
from app.inverse.pinn import InversePINN, training_loop
from app.physics.baseline import BaselineParameters
from app.physics.geometry import DEFAULT_GEOMETRY


def _healthy_record() -> dict:
    return next(r for r in get_inputs() if r["scenario_id"] == "healthy")


def _tiny_fit(seed: int) -> dict:
    record = _healthy_record()
    torch.manual_seed(seed)
    baseline = BaselineParameters(coolant_temperature=record["coolant_C"])
    model = InversePINN(
        layers=[2, 16, 8, 1],
        init_m=[1.0, 1.0, 1.0, 1.0],
        init_c=[1.0, 1.0, 1.0, 1.0],
        t_cool=record["coolant_C"],
        t_scale=10.0,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    return training_loop(
        model,
        optimizer,
        sensor_points_mm=record["sensor_points_mm"],
        sensor_readings=record["sensor_readings_C"],
        current_I=record["current_A"],
        baseline=baseline,
        epochs=2,
        n_cell_points=4,
        n_background_points=8,
        n_zone_points=4,
        n_insulated_points=4,
        seed=seed,
        log_every=1,
        verbose=False,
    )


def test_loader_returns_scenario_dicts_in_canonical_sensor_order():
    records = get_inputs()
    assert isinstance(records, list)
    assert len(records) >= 1

    healthy = _healthy_record()
    assert healthy["scenario_id"] == "healthy"
    assert healthy["coolant_C"] == 25.0
    assert healthy["current_A"] == 27.0
    assert healthy["sensor_points_mm"] == [
        sensor.position for sensor in DEFAULT_GEOMETRY.sensors
    ]
    assert len(healthy["sensor_readings_C"]) == len(DEFAULT_GEOMETRY.sensors)


def test_inverse_pinn_forward_and_initial_multipliers():
    torch.manual_seed(0)
    model = InversePINN(
        layers=[2, 8, 1],
        init_m=[1.0, 1.5, 1.0, 1.0],
        init_c=[1.0, 1.0, 0.5, 1.0],
        t_cool=25.0,
        t_scale=10.0,
    )
    x = torch.linspace(0.0, DEFAULT_GEOMETRY.length_x, 5).reshape(-1, 1)
    y = torch.linspace(0.0, DEFAULT_GEOMETRY.length_y, 5).reshape(-1, 1)

    temperature = model(x, y)
    assert temperature.shape == (5, 1)
    assert torch.allclose(
        model.get_heat_gen_multiplier(),
        torch.tensor([1.0, 1.5, 1.0, 1.0]),
    )
    assert torch.allclose(
        model.get_cooling_multiplier(),
        torch.tensor([1.0, 1.0, 0.5, 1.0]),
    )


def test_training_loop_is_reproducible_and_returns_finite_metrics():
    first = _tiny_fit(seed=7)
    second = _tiny_fit(seed=7)

    assert np.allclose(first["multipliers"]["cell"], second["multipliers"]["cell"])
    assert np.allclose(
        first["multipliers"]["cooling"], second["multipliers"]["cooling"]
    )
    assert len(first["multipliers"]["cell"]) == 4
    assert len(first["multipliers"]["cooling"]) == 4
    assert np.isfinite(first["sensor_rmse_C"])
    for key in ("total_loss", "data_loss", "pde_loss", "bc_loss", "reg_loss"):
        assert np.isfinite(first["losses"][key])
    assert len(first["history"]) == 2


def test_training_loop_rejects_coolant_mismatch():
    record = _healthy_record()
    baseline = BaselineParameters(coolant_temperature=record["coolant_C"] + 1.0)
    model = InversePINN(
        layers=[2, 4, 1],
        init_m=[1.0, 1.0, 1.0, 1.0],
        init_c=[1.0, 1.0, 1.0, 1.0],
        t_cool=record["coolant_C"],
        t_scale=10.0,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    with pytest.raises(ValueError, match="t_cool"):
        training_loop(
            model,
            optimizer,
            sensor_points_mm=record["sensor_points_mm"],
            sensor_readings=record["sensor_readings_C"],
            current_I=record["current_A"],
            baseline=baseline,
            epochs=1,
            n_cell_points=1,
            n_background_points=1,
            n_zone_points=1,
            n_insulated_points=0,
            verbose=False,
        )
