# Phase 7 frozen protocol

Use KITTI tracking's public labeled training partition as an external evaluation for FaceFind. Take the centered 60 contiguous left-color frames of each of the 21 sequences, or the full sequence when shorter, at 10 Hz. Break half-frame ties toward the earlier start. Freeze source selection and byte hashes before inference. All arms are fixed before inference. Use only generic car boxes and anonymous run-local tracker IDs. Keep media, annotations, and caches in the ignored workspace.

## Detection, robustness and calibration

Use the Phase 4 NanoDet FP32 checkpoint with a car-only allowlist. Cache common candidates at .05. Transfer Phase 6 A and B and the hard-NMS alternative I at its original floor and at .10. A is native .10/.60, B is native .40/.60, I is hard .40/.50, and the floor-matched I comparison is hard .10/.50. Assess clean frames and apply Phase 5 level-3 motion blur, JPEG compression and underexposure separately to offsets 0, 10, 20, 30, 40 and 50 that exist. Use the same clean frames for each corruption contrast.

Use score-ordered one-to-one .50 IoU assignment to cars with visibility labels 0–2, including truncated cars. Count unmatched predictions overlapping a scored car at .50 IoU as duplicates. Ignore other unmatched predictions with .50 IoU to Van or unknown-visibility Car, or more than .50 intersection over prediction area with DontCare. Score remaining predictions as annotation-relative false positives. Report detection metrics and genuine visibility, truncation and crowded recall (IoU >= .10 to another scored car).

On A emissions evaluate raw confidence, frozen confidence-only Platt and frozen Phase 5 logistic-combined plus Platt. Calculate the original Phase 5 features from the raster and car-only scores. Use the raw-ordered correctness labels in all score arms. Report Brier, NLL, ECE, ROC-AUC, AP, reliability bins and tie-safe risk at 90% target coverage. Use common actual coverage for risk deltas when attainable within .005 of target. Report the clean and corruption panels separately. Time feature and calibration execution separately from quality.

## Tracking and systems

Run greedy, SORT, two-stage, SORT with camera compensation and greedy at intervals 2 and 3 with Phase 4 settings (.35 high, .10 low and Phase 4 geometry defaults). Evaluate observed and predicted boxes. All quality arms consume the same clean A detections wherever scheduled. Camera estimation sees pixels and detections only. Use pinned TrackEval KITTI preprocessing and metric classes on each window. Report pooled HOTA, DetA, AssA, MOTA, ID switches and IDF1, per-sequence metrics and support. Time PNG decode, direct clean inference and online tracking twice, in seeded interleaving, on the first 12 window frames per sequence after three excluded warm-ups. Record frame p50/p95, detector calls, throughput and process peaks on supported hosts.

## Estimation, gates and reproducibility

Use a paired 2,000-draw percentile cluster bootstrap, seed 7071. Resample whole published recording sequences, preserving window alignment. A sequence-to-raw-drive crosswalk was unavailable in the tracking devkit, so intervals assume independence between sequences and may understate uncertainty if drives are shared. Pool numerators and denominators per draw. Report Bonferroni simultaneous intervals for primary clean IDF1 contrasts of SORT, two-stage, greedy/2 and greedy/3 versus greedy/1. Use publisher OXTS horizontal speed for camera compensation strata. Classify a window as stationary if at least 90% of speeds are <= .5 m/s, moving if at least 90% are >= 2 m/s, and mixed otherwise.

Carry forward the original Phase 4–6 thresholds. Require a positive simultaneous IDF1 lower bound for tracker gains and lower bounds above the tolerated deterioration for scheduling. Camera compensation additionally requires moving and stationary evidence, temporal aggregation requires genuine multiclass labels, and any missing gate blocks promotion. Record measurements and unavailable evidence explicitly.

Reproduce scoring from the same cache and rerun fresh inference independently. Verify the checkpoint, evaluator, frozen prior configurations, inputs and evaluation source. Separate timing from deterministic hashes. Audit the historical Phase 1–6 evidence within its original scope.
