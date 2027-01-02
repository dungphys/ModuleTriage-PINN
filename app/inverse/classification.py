"""fault classification for recovered module multipliers."""

from __future__ import annotations

from collections.abc import Sequence

DEFAULT_CELL_THRESHOLD = 1.25
DEFAULT_COOLING_THRESHOLD = 0.80


def classify_faults(
    m: Sequence[float],
    c: Sequence[float],
    cell_threshold: float = DEFAULT_CELL_THRESHOLD,
    cooling_threshold: float = DEFAULT_COOLING_THRESHOLD,
) -> dict:
    """Classify faults from recovered cell and cooling multipliers.

    Only directional faults are reported:

    - ``m_i > cell_threshold``: excess heat generation in cell ``i``;
    - ``c_j < cooling_threshold``: degraded cooling in zone ``j``.

    Lower heat generation (``m_i < 1``) and stronger cooling (``c_j > 1``)
    are benign deviations and are not reported as faults.
    """
    cell_faults = [
        cell_id
        for cell_id, value in enumerate(m, start=1)
        if float(value) > cell_threshold
    ]
    cooling_faults = [
        zone_id
        for zone_id, value in enumerate(c, start=1)
        if float(value) < cooling_threshold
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
