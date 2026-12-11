"""Score frozen Phase 1 recognizer variants on existing held-out LFW crops."""
from argparse import ArgumentParser
import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np

from face_engine.cpu_settings import AdaFaceCPUSettings
from face_engine.research_models import AdaFaceEmbedder, AdaFaceGalleryMatcher
from scripts.evaluation.compare_open_set_recognizers import verification_metrics
from scripts.evaluation.phase1_cohorts import AlignedCohort
from scripts.evaluation.phase1_common import assert_pins, read, write


def evaluate(model, gallery_crops, probes):
    gallery = model.get_embeddings(gallery_crops)
    vectors = model.get_embeddings([crop for crop, _ in probes])
    labels = np.asarray([label for _, label in probes])
    names = list(range(len(gallery)))
    enrolled = {"names": names, "embeddings": gallery}
    matcher = AdaFaceGalleryMatcher()
    decisions = [matcher.match(vector, enrolled) for vector in vectors]
    ranked = np.asarray([[c["name"] for c in row["candidates"]] for row in decisions])
    scores = np.asarray([row["best_score"] for row in decisions])
    gaps = np.asarray([row["margin"] for row in decisions])
    best_pass = scores >= matcher.recognition_threshold
    margin_pass = gaps >= matcher.margin_threshold
    known = labels >= 0
    unknown = ~known
    accepted = best_pass & margin_pass
    correct = ranked[:, 0] == labels
    known_n, unknown_n = int(known.sum()), int(unknown.sum())
    genuine = np.clip(np.sum(vectors[known] * gallery[labels[known]], axis=1), -1, 1)
    all_scores = np.clip(vectors @ gallery.T, -1, 1)
    mask = np.ones(all_scores.shape, dtype=bool)
    mask[np.flatnonzero(known), labels[known]] = False
    verification = verification_metrics(genuine.tolist(), all_scores[mask].tolist())
    corrected = int((accepted & known & correct).sum())
    false = int((accepted & unknown).sum())
    return {
        "known_probes": known_n, "unknown_probes": unknown_n, "gallery": len(gallery),
        "rank1_correct": int((known & correct).sum()), "correct_known_accepted": corrected,
        "correct_unknown_rejected": unknown_n - false, "unknown_false_accepts": false,
        "rank1": float((known & correct).sum() / known_n), "known_id_rate": corrected / known_n,
        "unknown_rejection": (unknown_n - false) / unknown_n,
        "fpir": false / unknown_n, "fnir": (known_n - corrected) / known_n,
        "score_threshold": matcher.recognition_threshold, "margin_threshold": matcher.margin_threshold,
        **verification,
    }, (np.vstack([gallery, vectors]), ranked, best_pass, margin_pass, accepted, scores, gaps)


def parity(baseline, variant):
    a, top, threshold, margin, acceptance, scores, gaps = baseline
    b, top_b, threshold_b, margin_b, acceptance_b, scores_b, gaps_b = variant
    cosine = np.sum(a.astype(np.float64) * b, axis=1) / (
        np.linalg.norm(a.astype(np.float64), axis=1) * np.linalg.norm(b.astype(np.float64), axis=1))
    return {
        "embedding_rows_compared": len(b), "probes_compared": len(top_b),
        "max_embedding_absolute_difference": float(np.max(np.abs(a - b))),
        "max_unit_norm_error": float(np.max(np.abs(np.linalg.norm(b, axis=1) - 1))),
        "minimum_embedding_cosine": min(1.0, float(np.min(cosine))),
        "rank1_changes": int(np.sum(top[:, 0] != top_b[:, 0])),
        "top3_order_changes": int(np.sum(np.any(top != top_b, axis=1))),
        "threshold_gate_changes": int(np.sum(threshold != threshold_b)),
        "margin_gate_changes": int(np.sum(margin != margin_b)),
        "acceptance_changes": int(np.sum(acceptance != acceptance_b)),
        "assigned_identity_changes": int(np.sum(np.where(acceptance, top[:, 0], -1)
                                                != np.where(acceptance_b, top_b[:, 0], -1))),
        "max_top_score_change": float(np.max(np.abs(scores - scores_b))),
        "max_margin_change": float(np.max(np.abs(gaps - gaps_b))),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--selections", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert_pins()
    if args.output.exists():
        parser.error("Use a new output")
    options = read(args.selections)
    crops, probes = AlignedCohort().test()
    sequence = hashlib.sha256()
    for crop in [*crops, *(crop for crop, _ in probes)]:
        sequence.update(crop.tobytes())
    settings = AdaFaceCPUSettings(**options["runtime_settings"])
    configurations = {
        "A": AdaFaceCPUSettings(),
        "B": AdaFaceCPUSettings(max_batch_size=options["batch_size"]),
        "C": settings,
        "D": replace(settings, max_batch_size=options["batch_size"]),
    }
    output = {}
    baseline = None
    for key, config in configurations.items():
        model = AdaFaceEmbedder(config)
        metrics, fingerprint = evaluate(model, crops, probes)
        del model
        if baseline is None:
            baseline = fingerprint
        output[key] = {"metrics": metrics, "parity_vs_a": parity(baseline, fingerprint)}
        print(f"{key} scored {len(probes)} held-out probes", flush=True)
    write(args.output, {"crop_sequence_sha256": sequence.hexdigest(), "selection": options,
                        "results": output, "scope": "Fixed aligned LFW crops, recognizer-only",
                        "fixed_fpir": None, "fixed_fpir_reason": "No designated calibration/confirmation "
                        "of a fixed-FPIR point at the required support was completed."})


if __name__ == "__main__":
    main()
