"""Temporal category metrics and disjoint synthetic score fixtures."""
from collections import Counter
from dataclasses import asdict
from itertools import groupby, product

import numpy as np

from video_tracking.temporal import TemporalClasses, TemporalConfig
from video_tracking.tracker import Detection, TrackOutput


FPS = 25
LABELS = ("car", "truck", "bus")


def classification_metrics(series, fps=FPS):
    confusion = Counter()
    track_correct = changes = total = stable_misses = 0
    stable, wrong = [], []
    for expected, labels in series:
        confusion.update((expected, label) for label in labels)
        votes = Counter(label for label in labels if label is not None)
        track_correct += bool(votes) and max(votes, key=lambda k: (votes[k], k)) == expected
        changes += sum(a != b for a, b in zip(labels, labels[1:]))
        total += len(labels)
        streak = 0
        first_stable = None
        for index, label in enumerate(labels):
            streak = streak + 1 if label == expected else 0
            if streak == 5:
                first_stable = (index - 4) / fps
                break
        if first_stable is None:
            stable_misses += 1
        else:
            stable.append(first_stable)
        states = [label is not None and label != expected for label in labels]
        wrong.extend(len(list(run)) / fps for incorrect, run in groupby(states) if incorrect)
    f1 = []
    for name in sorted({expected for expected, _ in series}):
        tp = confusion[name, name]
        denominator = sum(value * ((a == name) + (b == name)) for (a, b), value in confusion.items())
        f1.append(2 * tp / denominator)
    return {"frame_accuracy": sum(v for (a, b), v in confusion.items() if a == b) / total,
            "track_accuracy": track_correct / len(series), "macro_f1": float(np.mean(f1)),
            "changes_per_second": changes * fps / total,
            "stable_correct_seconds": float(np.mean(stable)) if stable else None,
            "never_stable_rate": stable_misses / len(series),
            "wrong_persistence_seconds": float(np.mean(wrong)) if wrong else 0.,
            "uncertain_rate": sum(v for (a, b), v in confusion.items() if b is None) / total}


def fixture(seed, expected, regime):
    rng = np.random.default_rng(seed)
    wrong = LABELS[(LABELS.index(expected) + 1) % len(LABELS)]
    for frame in range(100):
        if rng.random() < .12:
            yield None
            continue
        scores = {name: rng.uniform(.08, .36) for name in LABELS}
        scores[expected] = rng.uniform(.38, .9)
        if regime == "biased" and 20 <= frame < 58:
            scores[wrong] = rng.uniform(.74, .94)
            scores[expected] *= .58
        elif regime == "ambiguous" and frame < 25:
            scores[expected], scores[wrong] = rng.uniform(.28, .46, size=2)
        elif rng.random() < .27:
            scores[wrong] = scores[expected] + rng.uniform(.01, .08)
        yield Detection((0, 0, 40, 40), max(scores.values()), tuple(scores.items()))


def evaluate(config, seeds):
    series = []
    for index, (seed, label, regime) in enumerate(product(seeds, LABELS, ("flicker", "biased", "ambiguous"))):
        aggregator = TemporalClasses(config)
        labels = []
        for item in fixture(seed * 100 + index, label, regime):
            row = TrackOutput(1, (0, 0, 40, 40), item is not None, "confirmed", None, item)
            labels.append(aggregator.step([row], {1})[0].category)
        series.append((label, labels))
    return classification_metrics(series)


def develop():
    grid = {"latest": [TemporalConfig()],
            "uncertain": [TemporalConfig("weighted", w, minimum=m, threshold=t)
                          for w, m, t in product((3, 5, 9), (2, 3), (.45, .55, .65))],
            "majority": [TemporalConfig("majority", w) for w in (3, 5, 9)],
            "weighted": [TemporalConfig("weighted", w) for w in (3, 5, 9)],
            "ema": [TemporalConfig("ema", w, a) for w, a in product((3, 5, 9), (.2, .35, .6))]}
    curves = {}
    selected = {}
    for name, configs in grid.items():
        trials = [{"config": asdict(config), "metrics": evaluate(config, (410, 411))} for config in configs]
        curves[name] = trials
        selected[name] = max(trials, key=lambda row: (row["metrics"]["frame_accuracy"],
                                                    -row["metrics"]["changes_per_second"]))["config"]
    return {"grid": curves, "selected": selected}
