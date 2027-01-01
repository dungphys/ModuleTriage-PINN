from dataclasses import replace
import csv
import re
import numpy as np

from app.inverse.solver_inverse import (
    fit_scenario,
    predict_sensor_temp,
)
from app.inverse.data import get_inputs
from app.physics.baseline import BaselineParameters
from app.physics.geometry import ModuleGeometry

def classify_faults(
    m: list[float],
    c: list[float],
    cell_threshold: float = 1.25,
    cooling_threshold: float = 0.8,
) -> dict:
    cell_faults = [
        cell_id
        for cell_id, value in enumerate(m, start=1)
        if value > cell_threshold
    ]
    cooling_faults = [
        zone_id
        for zone_id, value in enumerate(c, start=1)
        if value < cooling_threshold
    ]

    if cell_faults and cooling_faults:
        category = "combined"
    elif cell_faults:
        category = "cell_heating"
    elif cooling_faults:
        category = "cooling_degradation"
    else:
        category = "none"

    return {
        "category": category,
        "cell_faults": cell_faults,
        "cooling_faults": cooling_faults,
    }
    
    
def evaluate_scenario(
    spacing_mm: float=0.5,
):
    # read demo truth
    m_pattern = re.compile(r"[Mm][1-4]")
    c_pattern = re.compile(r"[Cc][1-4]")

    with open("data/demo_truth.csv", newline="") as stream:
        reader = csv.DictReader(stream)
        headers = reader.fieldnames
        m_cols = [col for col in headers if m_pattern.fullmatch(col)]
        c_cols = [col for col in headers if c_pattern.fullmatch(col)]
    
        if headers is None:
            raise ValueError("Input CSV has no header")
        true_values: list[dict] = []
        seen_scenarios: list[str] = []
        for row_number, row in enumerate(reader, start=2):
            scenario_id = (row.get("scenario_id") or "").strip()
            if not scenario_id:
                raise ValueError(f"Row {row_number}: scenario_id is missing")
            if scenario_id in seen_scenarios:
                raise ValueError(f"Duplicate scenario_id: {scenario_id!r}")
            true_values.append({
                "scenario_id": scenario_id,
                "true_m": np.array([float(row[col]) for col in m_cols]),
                "true_c": np.array([float(row[col]) for col in c_cols]),
            })
            seen_scenarios.append(scenario_id)
        
    records = get_inputs()
    report: list[dict] = []
    truth: dict
    for rec in records:
        out = fit_scenario(record=rec, spacing_mm=spacing_mm)
        #print(out)
        for t in true_values: 
            if t["scenario_id"] == rec["scenario_id"]:
                truth = t.copy()
        pred = np.array(out["m"] + out["c"], dtype=float)
        true = np.concatenate([truth["true_m"], truth["true_c"]], dtype=float)

        error = pred - true

        mae = float(np.mean(np.abs(error)))
        rmse = float(np.sqrt(np.mean(error ** 2)))
        max_abs = float(np.max(np.abs(error)))
        report.append({
            "scenario_id": rec["scenario_id"],
            "true_m": truth["true_m"],
            "predicted_m": out["m"],
            "true_c": truth["true_c"],
            "predicted_c": out["c"],
            "mae": mae,
            "rmse": rmse,
            "max_abs": max_abs,
            "sensor_rmse_C": out["sensor_rmse_C"],
            "fault category": classify_faults(out["m"], out["c"])
        })
    return report

if __name__ == "__main__":
    report = evaluate_scenario()
    for r in report:
        print(r)
        print('\n')
