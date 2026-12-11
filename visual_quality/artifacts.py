"""Local, versioned JSON artifacts with no executable model payloads."""
import json
from pathlib import Path
import stat

import numpy as np

from .features import GROUPS
from .models import RULE


def canonical_bytes(payload):
    return (json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def save_json(path, payload):
    with Path(path).open("xb") as stream:
        stream.write(canonical_bytes(payload))


def _numbers(values, shape):
    values = np.asarray(values, dtype=np.float64)
    if values.shape != shape or not np.isfinite(values).all():
        raise ValueError("Invalid artifact numeric data")
    return values


def validate_model(model):
    if not isinstance(model, dict) or not isinstance(model.get("features"), list):
        raise ValueError("Invalid reliability model")
    kind = model.get("type")
    features = tuple(model["features"])
    if kind == "raw" and features == ("confidence",):
        return
    if kind == "rule" and features == tuple(RULE):
        if (np.diff(_numbers(model["reference"], (len(features), 101))) < 0).any():
            raise ValueError("Nonmonotone rule reference")
        return
    if features not in GROUPS.values():
        raise ValueError("Unknown feature schema")
    count = len(features)
    _numbers(model["mean"], (count,))
    if (_numbers(model["scale"], (count,)) <= 0).any():
        raise ValueError("Invalid scaling")
    if kind == "logistic":
        _numbers(model["weights"], (count+1,))
    elif kind == "mlp" and model.get("width") in (8, 16):
        width = model["width"]
        for key, shape in {"0.weight": (width, count), "0.bias": (width,),
                           "2.weight": (1, width), "2.bias": (1,)}.items():
            _numbers(model["tensors"][key], shape)
    else:
        raise ValueError("Unsupported reliability model")


def validate_calibration(mapping):
    if mapping["type"] == "platt":
        _numbers(mapping["weights"], (2,))
    elif mapping["type"] == "temperature":
        if not float(_numbers(mapping["temperature"], ())) > 0:
            raise ValueError("Invalid temperature")
    elif mapping["type"] == "isotonic":
        n = len(mapping["x"])
        x = _numbers(mapping["x"], (n,))
        y = _numbers(mapping["y"], (n,))
        if not n or (np.diff(x) <= 0).any() or (np.diff(y) < 0).any() or (y < 0).any() or (y > 1).any():
            raise ValueError("Invalid isotonic map")
    else:
        raise ValueError("Unknown calibration map")


def load_frozen(path):
    """Load a caller-selected trusted local artifact. JSON cannot execute code."""
    path = Path(path)
    if path.drive.startswith(("\\\\", "//")):
        raise ValueError("Use a trusted local JSON artifact")
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_size > 8_000_000:
        raise ValueError("Expected a bounded local JSON file")
    with path.open("rb") as stream:
        raw = stream.read(8_000_001)
    if len(raw) > 8_000_000:
        raise ValueError("Artifact exceeds the read limit")
    payload = json.loads(raw)
    try:
        if payload["schema"] != 1 or payload["selected"] not in payload["models"]:
            raise ValueError("Unknown artifact schema or selection")
        for model in payload["models"].values():
            validate_model(model)
        for name, maps in payload["calibration"].items():
            if name not in payload["models"]:
                raise ValueError("Calibration has no model")
            for mapping in maps.values():
                validate_calibration(mapping)
    except (AttributeError, KeyError, OverflowError, TypeError) as exc:
        raise ValueError("Malformed reliability artifact") from exc
    return payload
