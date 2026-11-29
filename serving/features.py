"""Validate Gather snapshots while preserving the dictionary adapter contract."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Annotated

from pydantic import BeforeValidator

_SCHEMA = json.loads((Path(__file__).resolve().parents[1] / "configs" /
                      "gather_recommendation_schema_v1.json").read_text(encoding="utf-8"))
_CATEGORICAL = frozenset(_SCHEMA["categoricalFeatures"])
_NUMERIC = frozenset(_SCHEMA["numericFeatures"])
_SNAPSHOT_KEYS = {"schemaVersion", "categorical", "numeric"}
_HOUR_FIELDS = {"hour_sin_utc", "hour_cos_utc"}


def validate_snapshot(value):
    if not isinstance(value, dict) or value.keys() - _SNAPSHOT_KEYS:
        raise ValueError("Expected a Gather feature snapshot.")
    if value.get("schemaVersion") not in (None, _SCHEMA["schemaVersion"]):
        raise ValueError("Unknown feature snapshot version.")

    categorical = value.get("categorical", {})
    numeric = value.get("numeric", {})
    if not isinstance(categorical, dict) or categorical.keys() - _CATEGORICAL:
        raise ValueError("Unknown categorical feature.")
    if not isinstance(numeric, dict) or numeric.keys() - _NUMERIC:
        raise ValueError("Unknown numerical feature.")
    for item in categorical.values():
        if item is not None and (not isinstance(item, str) or len(item) > 512):
            raise ValueError("Invalid categorical feature value.")
    for name, item in numeric.items():
        if item is None:
            continue
        lower, upper = (-1, 1) if name in _HOUR_FIELDS else (0, 100)
        if type(item) not in (int, float) or not lower <= item <= upper or not math.isfinite(item):
            raise ValueError("Invalid numerical feature value.")
    return value


FeatureSnapshot = Annotated[dict, BeforeValidator(validate_snapshot)]
