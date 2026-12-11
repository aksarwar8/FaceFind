"""Optional research metadata alongside untouched generic detections."""
import numpy as np

from .calibration import calibrate
from .features import quality_features
from .models import predict_logits, probability


def annotate(image, detections, model=None, calibration=None):
    """Return global and per-detection metadata in original detection order."""
    if calibration is not None and model is None:
        raise ValueError("A calibration mapping requires its fitted model")
    global_quality, rows = quality_features(image, detections)
    metadata = [{"quality": row} for row in rows]
    if rows and model is not None:
        x = np.asarray([[row[name] for name in model["features"]] for row in rows])
        scores = (calibrate(calibration, predict_logits(model, x))
                  if calibration is not None else probability(model, x))
        for row, score in zip(metadata, scores):
            row["estimated_correctness"] = float(score)
    return {"image_quality": global_quality, "detections": metadata}
