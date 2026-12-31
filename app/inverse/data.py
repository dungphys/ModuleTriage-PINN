import csv
import math
import re

from app.physics.geometry import DEFAULT_GEOMETRY

INPUT_PATH = "data/demo_inputs.csv"
REQUIRED_COLUMNS = ("scenario_id", "module_id", "current_A", "coolant_C")
SENSOR_COLUMN_PATTERN = re.compile(r"[Ss]\d+")
MIN_READING_C = -50.0 # demo value
MAX_READING_C = 150.0 # demo value


def _parse_float(value: str | None, *, column: str, scenario_id: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Scenario {scenario_id!r}: column {column!r} must be numeric"
        ) from exc
    if not math.isfinite(parsed):
        raise ValueError(
            f"Scenario {scenario_id!r}: column {column!r} must be finite"
        )
    return parsed


def get_inputs(path: str = INPUT_PATH) -> list[dict]:
    sensors = DEFAULT_GEOMETRY.sensors
    sensor_labels = [sensor.label for sensor in sensors]

    with open(path, newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError("Input CSV has no header")

        fieldnames = reader.fieldnames
        missing_columns = [
            column for column in REQUIRED_COLUMNS if column not in fieldnames
        ]
        if missing_columns:
            raise ValueError(
                f"Missing required column(s): {', '.join(missing_columns)}"
            )

        missing_sensors = [
            label for label in sensor_labels if label not in fieldnames
        ]
        if missing_sensors:
            raise ValueError(
                f"Missing sensor column(s): {', '.join(missing_sensors)}"
            )

        unexpected_sensors = [
            column
            for column in fieldnames
            if SENSOR_COLUMN_PATTERN.fullmatch(column.strip())
            and column not in sensor_labels
        ]
        if unexpected_sensors:
            raise ValueError(
                "Unexpected sensor column(s): "
                f"{', '.join(repr(column) for column in unexpected_sensors)}"
            )

        cases: list[dict] = []
        seen_scenarios: set[str] = set()

        for row_number, row in enumerate(reader, start=2):
            scenario_id = (row.get("scenario_id") or "").strip()
            if not scenario_id:
                raise ValueError(f"Row {row_number}: scenario_id is missing")
            if scenario_id in seen_scenarios:
                raise ValueError(f"Duplicate scenario_id: {scenario_id!r}")
            seen_scenarios.add(scenario_id)

            module_id = (row.get("module_id") or "").strip()
            if module_id != "default":
                raise ValueError(
                    f"Scenario {scenario_id!r}: unsupported module_id {module_id!r}"
                )

            current_A = _parse_float(
                row.get("current_A"),
                column="current_A",
                scenario_id=scenario_id,
            )
            if current_A <= 0:
                raise ValueError(
                    f"Scenario {scenario_id!r}: current_A must be positive"
                )

            coolant_C = _parse_float(
                row.get("coolant_C"),
                column="coolant_C",
                scenario_id=scenario_id,
            )

            readings: list[float] = []
            for sensor in sensors:
                reading = _parse_float(
                    row.get(sensor.label),
                    column=sensor.label,
                    scenario_id=scenario_id,
                )
                if not (MIN_READING_C <= reading <= MAX_READING_C):
                    raise ValueError(
                        f"Scenario {scenario_id!r}: column {sensor.label!r} "
                        f"is outside [{MIN_READING_C}, {MAX_READING_C}] degC"
                    )
                readings.append(reading)

            cases.append(
                {
                    "scenario_id": scenario_id,
                    "module_id": module_id,
                    "current_A": current_A,
                    "coolant_C": coolant_C,
                    "sensor_points_mm": [sensor.position for sensor in sensors],
                    "sensor_readings_C": readings,
                }
            )

    return cases


if __name__ == "__main__":
    print(get_inputs())
