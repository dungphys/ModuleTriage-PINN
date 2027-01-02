import numpy as np
import pytest
import torch
from torch import nn

from app.inverse.surrogate import (
    ACTIVATIONS,
    SurrogatePINN,
    T_SCALE,
    load_surrogate_checkpoint,
    temperature_from_z,
)
from app.inverse.surrogate_data import (
    generate_surrogate_data,
    load_surrogate_data,
    save_surrogate_data,
)
from app.inverse.surrogate_validation import (
    build_heldout_scenarios,
    evaluate_surrogate_field,
    validate_surrogate_fields,
)
from app.physics.baseline import DEFAULT_BASELINE
from app.physics.geometry import DEFAULT_GEOMETRY
from app.physics.solver import Solver


def _tiny_model(seed: int = 0) -> SurrogatePINN:
    torch.manual_seed(seed)
    return SurrogatePINN(layers=[11, 8, 1], ref_current=20.0, activation=nn.Tanh)


def _checkpoint(model: SurrogatePINN, **metadata_overrides) -> dict:
    metadata = {
        "model": "SurrogatePINN",
        "layers": [11, 8, 1],
        "activation": "tanh",
        "ref_current": 20.0,
        "t_scale": T_SCALE,
    }
    metadata.update(metadata_overrides)
    return {"model_state_dict": model.state_dict(), "metadata": metadata}


def test_surrogate_forward_temperature_mapping_and_activation_validation():
    torch.manual_seed(0)
    model = SurrogatePINN(layers=[11, 8, 1], ref_current=20.0, activation=nn.SiLU)
    n = 5
    x = torch.linspace(0.0, DEFAULT_GEOMETRY.length_x, n).reshape(-1, 1)
    y = torch.linspace(0.0, DEFAULT_GEOMETRY.length_y, n).reshape(-1, 1)
    log_m = torch.zeros((n, 4))
    log_c = torch.zeros((n, 4))
    current = torch.full((n, 1), 27.0)

    z = model(x, y, log_m, log_c, current)
    assert z.shape == (n, 1)
    assert torch.allclose(
        temperature_from_z(z, 25.0),
        25.0 + T_SCALE * z,
    )

    with pytest.raises(ValueError, match="Reference current"):
        SurrogatePINN(layers=[11, 8, 1], ref_current=0.0)
    with pytest.raises(ValueError, match="hidden layer"):
        SurrogatePINN(layers=[11, 1])
    with pytest.raises(ValueError, match="11 inputs"):
        SurrogatePINN(layers=[2, 8, 1])
    with pytest.raises(ValueError, match="one output"):
        SurrogatePINN(layers=[11, 8, 2])


def test_load_surrogate_checkpoint_roundtrip_and_validation(tmp_path):
    model = _tiny_model(seed=3)
    model.eval()
    checkpoint_path = tmp_path / "surrogate.pt"
    torch.save(_checkpoint(model), checkpoint_path)

    loaded, metadata = load_surrogate_checkpoint(checkpoint_path)
    assert isinstance(loaded, SurrogatePINN)
    assert metadata["activation"] == "tanh"
    assert not loaded.training

    x = torch.tensor([[10.0], [60.0]])
    y = torch.tensor([[20.0], [40.0]])
    log_m = torch.zeros((2, 4))
    log_c = torch.zeros((2, 4))
    current = torch.full((2, 1), 27.0)
    with torch.no_grad():
        assert torch.allclose(loaded(x, y, log_m, log_c, current), model(x, y, log_m, log_c, current))

    with pytest.raises(FileNotFoundError):
        load_surrogate_checkpoint(tmp_path / "missing.pt")

    wrong_scale_path = tmp_path / "wrong_scale.pt"
    torch.save(_checkpoint(model, t_scale=20.0), wrong_scale_path)
    with pytest.raises(ValueError, match="t_scale"):
        load_surrogate_checkpoint(wrong_scale_path)

    wrong_activation_path = tmp_path / "wrong_activation.pt"
    torch.save(_checkpoint(model, activation="relu"), wrong_activation_path)
    with pytest.raises(ValueError, match="Unsupported activation"):
        load_surrogate_checkpoint(wrong_activation_path)

    missing_metadata_path = tmp_path / "missing_metadata.pt"
    torch.save({"model_state_dict": model.state_dict()}, missing_metadata_path)
    with pytest.raises(ValueError, match="missing"):
        load_surrogate_checkpoint(missing_metadata_path)

    assert set(ACTIVATIONS) == {"tanh", "silu", "gelu"}


def test_generate_surrogate_data_includes_anchors_sensors_and_boundary(tmp_path):
    n_scenarios = 4
    points_per_field = 24
    n_boundary = 6
    data = generate_surrogate_data(
        n_scenarios=n_scenarios,
        spacing_mm=4.0,
        points_per_field=points_per_field,
        seed=5,
        healthy_fraction=0.25,
        include_sensor_points=True,
        boundary_points_per_field=n_boundary,
    )

    assert data["log_m"].shape == (n_scenarios, 4)
    assert data["log_c"].shape == (n_scenarios, 4)
    assert data["current_A"].shape == (n_scenarios,)
    assert data["x_mm"].shape == (n_scenarios, points_per_field)
    assert data["y_mm"].shape == (n_scenarios, points_per_field)
    assert data["z"].shape == (n_scenarios, points_per_field)
    assert int(data["n_healthy_anchors"]) == 1
    assert int(data["sensor_points_per_field"]) == len(DEFAULT_GEOMETRY.sensors)
    assert int(data["boundary_points_per_field"]) == n_boundary
    assert np.allclose(data["log_m"][0], 0.0)
    assert np.allclose(data["log_c"][0], 0.0)
    assert np.all(np.isfinite(data["z"]))

    sensor_positions = np.array(
        [sensor.position for sensor in DEFAULT_GEOMETRY.sensors], dtype=float
    )
    assert np.allclose(data["x_mm"][:, :8], sensor_positions[None, :, 0])
    assert np.allclose(data["y_mm"][:, :8], sensor_positions[None, :, 1])

    boundary_start = 8
    boundary_end = boundary_start + n_boundary
    bx = data["x_mm"][:, boundary_start:boundary_end]
    by = data["y_mm"][:, boundary_start:boundary_end]
    on_boundary = (
        np.isclose(bx, 0.0)
        | np.isclose(bx, DEFAULT_GEOMETRY.length_x)
        | np.isclose(by, 0.0)
        | np.isclose(by, DEFAULT_GEOMETRY.length_y)
    )
    assert np.all(on_boundary)
    assert np.all((bx >= 0.0) & (bx <= DEFAULT_GEOMETRY.length_x))
    assert np.all((by >= 0.0) & (by <= DEFAULT_GEOMETRY.length_y))

    saved_path = tmp_path / "data.npz"
    save_surrogate_data(saved_path, data)
    loaded = load_surrogate_data(saved_path)
    assert set(loaded) == set(data)
    assert np.allclose(loaded["z"], data["z"])

    with pytest.raises(ValueError, match="points_per_field"):
        generate_surrogate_data(
            n_scenarios=1,
            spacing_mm=4.0,
            points_per_field=8,
            include_sensor_points=True,
            boundary_points_per_field=1,
        )
    with pytest.raises(ValueError, match="healthy_fraction"):
        generate_surrogate_data(
            n_scenarios=1, spacing_mm=4.0, points_per_field=24, healthy_fraction=1.5
        )


def test_heldout_scenarios_are_seeded_and_independent_of_training_points():
    first = build_heldout_scenarios(n_scenarios=3, seed=123)
    second = build_heldout_scenarios(n_scenarios=3, seed=123)
    other = build_heldout_scenarios(n_scenarios=3, seed=124)

    assert first == second
    assert first[1:] != other[1:]
    assert first[0]["m"] == [1.0] * 4
    assert first[0]["c"] == [1.0] * 4
    assert first[0]["current_A"] == 27.0


class _ConstantZ(nn.Module):
    def forward(self, x_mm, y_mm, log_m, log_c, current_A):
        return torch.full_like(x_mm, 0.5)


def test_field_validation_uses_dense_heldout_solver_grid():
    spacing_mm = 4.0
    scenario = {
        "scenario_id": "heldout_test",
        "m": [1.0, 1.5, 1.0, 1.0],
        "c": [1.0, 1.0, 0.8, 1.0],
        "current_A": 27.0,
    }
    result = evaluate_surrogate_field(
        model=_ConstantZ(),
        scenario=scenario,
        spacing_mm=spacing_mm,
        batch_size=100,
    )

    solver = Solver(
        heat_gen_mult=tuple(scenario["m"]),
        cooling_mult=tuple(scenario["c"]),
        current_I=scenario["current_A"],
        spacing_mm=spacing_mm,
    )
    true_field = solver.pde_solver()
    predicted = float(DEFAULT_BASELINE.coolant_temperature) + T_SCALE * 0.5
    error = predicted - true_field

    assert result["n_points"] == solver.nx * solver.ny
    assert result["field_rmse_C"] == pytest.approx(float(np.sqrt(np.mean(error**2))))
    assert result["field_mae_C"] == pytest.approx(float(np.mean(np.abs(error))))

    report = validate_surrogate_fields(
        model=_tiny_model(seed=7),
        n_scenarios=2,
        spacing_mm=spacing_mm,
        seed=99,
        batch_size=128,
    )
    assert report["n_scenarios"] == 2
    assert report["n_points"] == 2 * 31 * 21
    assert len(report["per_scenario"]) == 2
    assert all(item["n_points"] == 31 * 21 for item in report["per_scenario"])
    assert np.isfinite(report["field_rmse_C"])
    assert np.isfinite(report["scenario_rmse_mean_C"])
    assert report["worst_scenario_id"] in {
        item["scenario_id"] for item in report["per_scenario"]
    }
    assert report["worst_scenario_rmse_C"] >= report["scenario_rmse_median_C"]

    with pytest.raises(ValueError, match="n_scenarios"):
        validate_surrogate_fields(model=_tiny_model(), n_scenarios=0, spacing_mm=4.0)
    with pytest.raises(ValueError, match="spacing_mm"):
        evaluate_surrogate_field(
            model=_ConstantZ(), scenario=scenario, spacing_mm=0.0
        )


def test_training_supports_warm_start_and_records_coverage_metadata(tmp_path):
    from types import SimpleNamespace

    from scripts.train_pinn_surrogate import train

    dataset = generate_surrogate_data(
        n_scenarios=4,
        spacing_mm=4.0,
        points_per_field=24,
        seed=3,
        healthy_fraction=0.25,
        boundary_points_per_field=6,
    )
    dataset_path = tmp_path / "dataset.npz"
    save_surrogate_data(dataset_path, dataset)

    torch.manual_seed(1)
    initial_model = SurrogatePINN(layers=[11, 64, 64, 64, 1])
    initial_path = tmp_path / "initial.pt"
    torch.save(
        {
            "model_state_dict": initial_model.state_dict(),
            "metadata": {
                "model": "SurrogatePINN",
                "layers": [11, 64, 64, 64, 1],
                "activation": "tanh",
                "ref_current": 20.0,
                "t_scale": T_SCALE,
            },
        },
        initial_path,
    )

    output_path = tmp_path / "trained.pt"
    args = SimpleNamespace(
        dataset=dataset_path,
        out=output_path,
        init_checkpoint=initial_path,
        epochs=1,
        batch_size=8,
        lr=1e-3,
        val_fraction=0.5,
        ref_current=20.0,
        activation="tanh",
        patience=0,
        log_interval=1,
        seed=42,
    )
    result = train(args)

    assert np.isfinite(result["best_val_rmse_C"])
    loaded, metadata = load_surrogate_checkpoint(output_path)
    assert metadata["n_healthy_anchors"] == 1
    assert metadata["sensor_points_per_field"] == len(DEFAULT_GEOMETRY.sensors)
    assert metadata["boundary_points_per_field"] == 6
    assert metadata["init_checkpoint"] == str(initial_path)
    assert metadata["dataset"] == str(dataset_path)
