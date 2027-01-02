"""Evaluation-only truth loader and multiplier metrics.

This module reads ``data/demo_truth.csv``. It must never be imported by
training data generation or inference paths.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

TRUTH_PATH = "data/demo_truth.csv"
REQUIRED_TRUTH_COLUMNS = (
    "scenario_id",
    "m1",
    "m2",
    "m3",
    "m4",
    "c1",
    "c2",
    "c3",
    "c4",
)
MULTIPLIER_COLUMNS = ("m1", "m2", "m3", "m4", "c1", "c2", "c3", "c4")


def load_truth(path: str | Path = TRUTH_PATH) -> dict[str, dict]:
    """Load ground-truth multipliers keyed by ``scenario_id``.

    Columns are selected by header name, never by position.
    """
    truth_path = Path(path)
    if not truth_path.exists():
        raise FileNotFoundError(f"Truth CSV not found: {truth_path}")

    truths: dict[str, dict] = {}
    with truth_path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fieldnames = reader.fieldnames
        if fieldnames is None:
            raise ValueError(f"Truth CSV has no header: {truth_path}")

        missing = [col for col in REQUIRED_TRUTH_COLUMNS if col not in fieldnames]
        if missing:
            raise ValueError(
                f"Truth CSV missing required column(s): {', '.join(missing)}"
            )

        for row_number, row in enumerate(reader, start=2):
            scenario_id = (row.get("scenario_id") or "").strip()
            if not scenario_id:
                raise ValueError(
                    f"Truth CSV row {row_number}: scenario_id is missing"
                )
            if scenario_id in truths:
                raise ValueError(
                    f"Truth CSV duplicate scenario_id: {scenario_id!r}"
                )

            values: dict[str, float] = {}
            for column in MULTIPLIER_COLUMNS:
                raw = row.get(column)
                try:
                    value = float(raw)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Truth CSV row {row_number}: column {column!r} "
                        "must be numeric"
                    ) from exc
                if not math.isfinite(value):
                    raise ValueError(
                        f"Truth CSV row {row_number}: column {column!r} "
                        "must be finite"
                    )
                values[column] = value

            truths[scenario_id] = {
                "scenario_id": scenario_id,
                "true_m": np.array(
                    [values["m1"], values["m2"], values["m3"], values["m4"]],
                    dtype=float,
                ),
                "true_c": np.array(
                    [values["c1"], values["c2"], values["c3"], values["c4"]],
                    dtype=float,
                ),
            }

    return truths


def multiplier_metrics(
    pred_m: list[float] | np.ndarray,
    pred_c: list[float] | np.ndarray,
    true_m: list[float] | np.ndarray,
    true_c: list[float] | np.ndarray,
) -> dict[str, float]:
    """Return MAE, RMSE, and max absolute error over all eight multipliers."""
    pred = np.concatenate(
        [
            np.asarray(pred_m, dtype=float).reshape(-1),
            np.asarray(pred_c, dtype=float).reshape(-1),
        ]
    )
    true = np.concatenate(
        [
            np.asarray(true_m, dtype=float).reshape(-1),
            np.asarray(true_c, dtype=float).reshape(-1),
        ]
    )
    if pred.shape != true.shape:
        raise ValueError(
            "Predicted and true multiplier counts differ: "
            f"{pred.shape} != {true.shape}"
        )
    if pred.size == 0:
        raise ValueError("No multiplier values supplied")

    error = pred - true
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "max_abs": float(np.max(np.abs(error))),
    }
