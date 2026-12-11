"""Bounded category evidence keyed by anonymous tracks in one session."""
from collections import Counter, deque
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class TemporalConfig:
    method: str = "latest"
    window: int = 5
    alpha: float = .35
    minimum: int = 1
    threshold: float = 0.

    def __post_init__(self):
        if self.method not in ("latest", "majority", "ema", "weighted"):
            raise ValueError("Unknown temporal category method")
        if not 1 <= self.minimum <= self.window <= 100 or not 0 < self.alpha <= 1 or not 0 <= self.threshold <= 1:
            raise ValueError("Invalid temporal category parameters")


class TemporalClasses:
    def __init__(self, config):
        self.config = config
        self.history = {}

    def step(self, outputs, active_ids):
        self.history = {key: value for key, value in self.history.items() if key in active_ids}
        return [self._classify(row) for row in outputs]

    def _classify(self, row):
        history = self.history.get(row.track_id)
        detection = row.detection
        if row.observed and detection is not None and detection.class_scores:
            history = self.history.setdefault(row.track_id, deque(maxlen=self.config.window))
            history.append((dict(detection.class_scores), detection.score))
        if not history or len(history) < self.config.minimum:
            return row
        method = self.config.method
        if method == "latest":
            scores = history[-1][0]
        elif method == "majority":
            winners = Counter(max(scores, key=scores.get) for scores, _ in history)
            scores = {key: count / len(history) for key, count in winners.items()}
        else:
            scores = Counter()
            if method == "ema":
                weights = [(1 - self.config.alpha)**age for age in range(len(history)-1, -1, -1)]
            else:
                weights = [confidence for _, confidence in history]
            total = sum(weights)
            if not total:
                return row
            for (observation, _), weight in zip(history, weights):
                for name, score in observation.items():
                    scores[name] += weight * score / total
        label = max(scores, key=lambda key: (scores[key], key))
        confidence = scores[label]
        return replace(row, category=label if confidence >= self.config.threshold else None,
                       category_score=confidence)
