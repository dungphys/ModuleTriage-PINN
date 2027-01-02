import numpy as np
import pytest

from app.inverse.classification import classify_faults
from app.inverse.evaluation import load_truth, multiplier_metrics


def test_classify_faults_direction_and_thresholds():
    none = classify_faults([1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0])
    assert none == {
        "category": "none",
        "cell_faults": [],
        "cooling_faults": [],
    }

    cell = classify_faults([1.0, 1.6, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0])
    assert cell == {
        "category": "cell_heating",
        "cell_faults": [2],
        "cooling_faults": [],
    }

    cooling = classify_faults([1.0, 1.0, 1.0, 1.0], [0.6, 1.0, 1.0, 1.0])
    assert cooling == {
        "category": "cooling_degradation",
        "cell_faults": [],
        "cooling_faults": [1],
    }

    combined = classify_faults(
        [1.0, 1.6, 1.0, 1.0],
        [1.0, 1.0, 0.6, 1.0],
    )
    assert combined["category"] == "combined"
    assert combined["cell_faults"] == [2]
    assert combined["cooling_faults"] == [3]

    benign = classify_faults(
        [1.0, 1.0, 0.7, 1.0],
        [1.0, 1.3, 1.0, 1.0],
    )
    assert benign["category"] == "none"

    at_cell_threshold = classify_faults(
        [1.0, 1.25, 1.0, 1.0],
        [1.0, 1.0, 1.0, 1.0],
    )
    assert at_cell_threshold["category"] == "none"

    at_cooling_threshold = classify_faults(
        [1.0, 1.0, 1.0, 1.0],
        [0.80, 1.0, 1.0, 1.0],
    )
    assert at_cooling_threshold["category"] == "none"


def test_multiplier_metrics_known_errors():
    metrics = multiplier_metrics(
        pred_m=[1.1, 1.0, 1.0, 1.0],
        pred_c=[1.0, 1.0, 0.9, 1.0],
        true_m=[1.0, 1.0, 1.0, 1.0],
        true_c=[1.0, 1.0, 1.0, 1.0],
    )
    assert metrics["mae"] == pytest.approx(0.025)
    assert metrics["rmse"] == pytest.approx(0.05)
    assert metrics["max_abs"] == pytest.approx(0.1)

    with pytest.raises(ValueError):
        multiplier_metrics([1.0] * 4, [1.0] * 3, [1.0] * 4, [1.0] * 4)


def test_load_truth_uses_header_names_and_rejects_bad_rows(tmp_path):
    truth_path = tmp_path / "truth.csv"
    truth_path.write_text(
        "c1,m4,scenario_id,c3,c4,m1,c2,m2,m3\n"
        "0.5,1.0,s1,1.0,1.0,1.0,1.0,2.0,1.0\n"
    )
    truth = load_truth(truth_path)
    assert list(truth) == ["s1"]
    assert np.allclose(truth["s1"]["true_m"], [1.0, 2.0, 1.0, 1.0])
    assert np.allclose(truth["s1"]["true_c"], [0.5, 1.0, 1.0, 1.0])

    duplicate_path = tmp_path / "duplicate.csv"
    duplicate_path.write_text(
        "scenario_id,m1,m2,m3,m4,c1,c2,c3,c4\n"
        "s1,1,1,1,1,1,1,1,1\n"
        "s1,1,1,1,1,1,1,1,1\n"
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_truth(duplicate_path)

    missing_path = tmp_path / "missing.csv"
    missing_path.write_text("scenario_id,m1,m2,m3,m4,c1,c2,c3\n")
    with pytest.raises(ValueError, match="missing"):
        load_truth(missing_path)


def test_solver_inverse_evaluation_uses_truth_mapping(monkeypatch):
    from scripts import evaluate_solver_inverse

    truth = {
        "first": {
            "scenario_id": "first",
            "true_m": np.array([1.0, 2.0, 1.0, 1.0]),
            "true_c": np.array([1.0, 1.0, 1.0, 1.0]),
        },
        "second": {
            "scenario_id": "second",
            "true_m": np.array([1.0, 1.0, 1.0, 1.0]),
            "true_c": np.array([0.5, 1.0, 1.0, 1.0]),
        },
    }
    records = [
        {"scenario_id": "second"},
        {"scenario_id": "first"},
    ]
    monkeypatch.setattr(evaluate_solver_inverse, "load_truth", lambda: truth)
    monkeypatch.setattr(evaluate_solver_inverse, "get_inputs", lambda: records)
    def fake_fit(record, spacing_mm=0.5):
        if record["scenario_id"] == "second":
            return {
                "scenario_id": "second",
                "m": [1.0, 1.0, 1.0, 1.0],
                "c": [0.5, 1.0, 1.0, 1.0],
                "sensor_rmse_C": 0.1,
            }
        return {
            "scenario_id": "first",
            "m": [1.0, 2.0, 1.0, 1.0],
            "c": [1.0, 1.0, 1.0, 1.0],
            "sensor_rmse_C": 0.1,
        }

    monkeypatch.setattr(evaluate_solver_inverse, "fit_scenario", fake_fit)

    report = evaluate_solver_inverse.evaluate_scenario(spacing_mm=4.0)
    assert [item["scenario_id"] for item in report] == ["second", "first"]
    assert report[0]["true_c"] == [0.5, 1.0, 1.0, 1.0]
    assert report[1]["true_m"] == [1.0, 2.0, 1.0, 1.0]
    assert report[0]["fault category"]["category"] == "cooling_degradation"
    assert report[1]["fault category"]["category"] == "cell_heating"
    assert report[0]["mae"] == 0.0
    assert report[1]["mae"] == 0.0

    summary = evaluate_solver_inverse.summarize_report(report)
    assert summary["n_scenarios"] == 2
    assert summary["mean_sensor_rmse_C"] == pytest.approx(0.1)

    missing = [{"scenario_id": "unknown"}]
    monkeypatch.setattr(evaluate_solver_inverse, "get_inputs", lambda: missing)
    with pytest.raises(ValueError, match="missing from demo_truth.csv"):
        evaluate_solver_inverse.evaluate_scenario(spacing_mm=4.0)
