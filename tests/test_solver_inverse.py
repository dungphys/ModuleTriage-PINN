from dataclasses import replace

import numpy as np

from app.inverse.solver_inverse import (
    fit_scenario,
    predict_sensor_temp,
)
from app.physics.baseline import DEFAULT_BASELINE
from app.physics.geometry import DEFAULT_GEOMETRY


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
        spacing_mm=1.0,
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
        spacing_mm=1.0,
        sigma_data_C=0.2,
        sigma_prior_log=10.0,  # nearly no prior for noise-free check
    )

    assert np.allclose(out["m"], m_true, atol=1e-2)
    assert np.allclose(out["c"], c_true, atol=1e-2)
    assert out["sensor_rmse_C"] < 1e-3