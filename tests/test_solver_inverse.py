from dataclasses import replace

import numpy as np
import pytest

from app.inverse.solver_inverse import (
    fit_scenario,
    predict_sensor_temp,
    sample_temp_field_at_points,
)
from app.physics.baseline import DEFAULT_BASELINE
from app.physics.geometry import DEFAULT_GEOMETRY
from app.physics.solver import Solver


def test_sample_temp_field_at_points_reproduces_linear_field_and_order():
    lattice_x = np.array([0.0, 2.0, 4.0])
    lattice_y = np.array([0.0, 5.0, 10.0])
    temp_field = lattice_y[:, None] + lattice_x[None, :]  # T(x, y) = x + y
    points = np.array(
        [
            [1.0, 2.5],
            [4.0, 10.0],
            [0.0, 0.0],
            [3.0, 7.5],
            [0.0, 10.0],
            [4.0, 0.0],
        ]
    )

    sampled = sample_temp_field_at_points(
        temp_field=temp_field,
        lattice_x=lattice_x,
        lattice_y=lattice_y,
        points_mm=points,
    )

    expected = points[:, 0] + points[:, 1]
    assert np.allclose(sampled, expected)


def test_predict_sensor_temp_preserves_order_and_current_scaling():
    spacing_mm = 4.0
    points = [sensor.position for sensor in DEFAULT_GEOMETRY.sensors]
    kwargs = {
        "heat_gen_mult": (1.0, 1.3, 1.0, 1.0),
        "cooling_mult": (1.0, 1.0, 0.8, 1.0),
        "spacing_mm": spacing_mm,
    }

    at_ref = predict_sensor_temp(
        current_A=DEFAULT_BASELINE.ref_current,
        sensor_points_mm=points,
        **kwargs,
    )
    at_higher = predict_sensor_temp(
        current_A=27.0,
        sensor_points_mm=points,
        **kwargs,
    )
    reordered = predict_sensor_temp(
        current_A=DEFAULT_BASELINE.ref_current,
        sensor_points_mm=list(reversed(points)),
        **kwargs,
    )

    coolant = DEFAULT_BASELINE.coolant_temperature
    loading_ratio = (27.0 / DEFAULT_BASELINE.ref_current) ** 2
    assert np.allclose(
        at_higher - coolant,
        loading_ratio * (at_ref - coolant),
        rtol=1e-9,
        atol=1e-9,
    )
    assert np.allclose(reordered, at_ref[::-1])


def test_fit_scenario_validates_inputs():
    record = {
        "scenario_id": "synthetic",
        "current_A": 27.0,
        "coolant_C": 25.0,
        "sensor_points_mm": [DEFAULT_GEOMETRY.sensors[0].position],
        "sensor_readings_C": [35.0],
    }

    with pytest.raises(ValueError, match="spacing"):
        fit_scenario(record, spacing_mm=0.0)

    misaligned = dict(record, sensor_readings_C=[35.0, 36.0])
    with pytest.raises(ValueError, match="aligned"):
        fit_scenario(misaligned, spacing_mm=4.0)

    with pytest.raises(ValueError, match="bounds"):
        fit_scenario(record, spacing_mm=4.0, multiplier_bounds=(0.0, 2.0))
    with pytest.raises(ValueError, match="bounds"):
        fit_scenario(record, spacing_mm=4.0, multiplier_bounds=(2.0, 1.0))


def test_noise_free_inverse_recovers_multipliers():
    m_true = (1.0, 2.0, 1.0, 1.0)
    c_true = (1.0, 1.0, 0.5, 1.0)

    baseline = replace(DEFAULT_BASELINE, coolant_temperature=25.0)
    points = [sensor.position for sensor in DEFAULT_GEOMETRY.sensors]

    readings = predict_sensor_temp(
        baseline=baseline,
        current_A=27.0,
        heat_gen_mult=m_true,
        cooling_mult=c_true,
        sensor_points_mm=points,
        spacing_mm=0.5,
    )

    record = {
        "scenario_id": "synthetic",
        "current_A": 27.0,
        "coolant_C": 25.0,
        "sensor_points_mm": points,
        "sensor_readings_C": readings.tolist(),
    }

    out = fit_scenario(
        record,
        spacing_mm=0.5,
        sigma_data_C=0.2,
        sigma_prior_log=10.0,  # nearly no prior for noise-free check
    )

    assert np.allclose(out["m"], m_true, atol=1e-2)
    assert np.allclose(out["c"], c_true, atol=1e-2)
    assert out["sensor_rmse_C"] < 1e-3


def test_noise_free_inverse_recovers_combined_faults_and_conserves_energy():
    m_true = (1.0, 1.6, 0.8, 1.0)
    c_true = (1.0, 1.2, 0.6, 1.0)
    spacing_mm = 2.0

    baseline = replace(DEFAULT_BASELINE, coolant_temperature=25.0)
    points = [sensor.position for sensor in DEFAULT_GEOMETRY.sensors]
    readings = predict_sensor_temp(
        baseline=baseline,
        current_A=27.0,
        heat_gen_mult=m_true,
        cooling_mult=c_true,
        sensor_points_mm=points,
        spacing_mm=spacing_mm,
    )

    record = {
        "scenario_id": "synthetic_combined",
        "current_A": 27.0,
        "coolant_C": 25.0,
        "sensor_points_mm": points,
        "sensor_readings_C": readings.tolist(),
    }
    out = fit_scenario(
        record,
        spacing_mm=spacing_mm,
        sigma_data_C=0.2,
        sigma_prior_log=10.0,
    )

    assert np.allclose(out["m"], m_true, atol=2e-2)
    assert np.allclose(out["c"], c_true, atol=2e-2)
    assert out["sensor_rmse_C"] < 1e-3

    solver = Solver(
        baseline=baseline,
        spacing_mm=spacing_mm,
        heat_gen_mult=tuple(out["m"]),
        cooling_mult=tuple(out["c"]),
        current_I=27.0,
    )
    balance = solver.energy_balance()
    assert balance["relative_error"] < 1e-6