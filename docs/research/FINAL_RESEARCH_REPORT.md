# FaceFind — consolidated research and engineering report

## Abstract

FaceFind began as a local open-set group-photo workflow and grew into a portfolio of controlled CPU vision studies. The static application enrolls authorized references, assigns a known identity when the existing rules support it, and can score outputs against independent truth in the browser. Separate research programs evaluate generic tracking and quality, train classification and segmentation networks, and measure local API reliability. The strongest external result was a KITTI-specific improvement from SORT that passed its panel gates. Generic PyTorch training and ONNX export were verified. Several ablations, including learned confidence transfer and higher detector score floors, document useful negative evidence.

## Research design

The project isolates stages before interpreting whole-system effects. For faces, WIDER FACE provides a screened detector cohort and LFW supports fixed-reference recognition comparisons. Composites retain a separate, controlled evidence label. The video studies progress from procedural boxes and re-encoded clips to sparse recorded smoke and labeled KITTI windows. Generic reliability and suppression start with licensed COCO data. Phase 8 uses a new, balanced license-screened sample from COCO train2017, with deterministic independent test partitions. These evaluation subsets have different estimands and none substitutes for a complete official benchmark score.

CPU costs use warm-up exclusion, interleaving where applicable, real model sessions and disclosed timing boundaries. Detection reports independent misses and extra predictions. Tracking estimates temporal association with identity metrics and, on KITTI, pinned TrackEval preprocessing. Confidence quality separates rank, probability error and selective risk. The paired KITTI bootstrap resamples sequences and adjusts the four primary IDF1 contrasts simultaneously. Phase 8 pairs resampling by held-out sources within class. Individual frames, pixels and repeated variants do not count as independent sources.

## Architecture and related approaches

The static application uses OpenCV preprocessing, YuNet/SFace fallback and the compatible SCRFD/AdaFace bundle, with exact cosine ranking and fixed score/margin rules for the current gallery. The browser owns independent Evaluation Studio state. The CPU studies examined batching and optional device settings. Multi-pass detection reprojects all boxes to the common image coordinate space. Geometry-only generic tracking uses greedy/Hungarian association, constant-velocity Kalman estimates, and independently evaluated alternatives. Background ORB with robust similarity fitting supports optional camera compensation. Temporal class aggregation reads matched generic observations.

Visual-quality research uses interpretable pixel and crop statistics, logistic/MLP correctness models and Platt or alternative reliability maps. Suppression compares native hard NMS, class-aware variants, Soft-NMS and DIoU. Geometry-only global assignment solves explicit unmatched cases and stays separate from detection scoring. The generic training package learns a small CNN and U-Net with controlled objectives and cross-task transfer. The deployment layer measures shareable CPU execution boundaries and runs a bundled local image.

[Ten architecture diagrams](../architecture/ROADMAP_DIAGRAMS.md) · [Architecture decision records](../../ARCHITECTURE.md#architecture-decision-records) · [Model governance and rights](MODEL_GOVERNANCE.md)

## Consolidated benchmarks

Values are rounded for reading. The evidence IDs link to exact values, cohorts, configuration, metric definitions, artifact hashes and reproduction commands in the [machine-readable registry](phase10/evidence.json).

| ID | Study and independent sample | Verified result | Evidence scope |
| --- | --- | --- | --- |
| A | Static detection, 500 selected WIDER FACE images | YuNet F1 .6716 and SCRFD .7570 at IoU .50 | Genuine-image subset with custom matching. |
| B | Historical LFW recognition-only, 1,313 attempted probes | AdaFace and ArcFace each accepted 576/578 eligible known probes. Unknown false accepts were 10/442 and 0/442 respectively. | Fixed detector eligibility and frozen research operating points. |
| C | CPU inference, four timing images and 24 warm requests per arm | Batch cap 1 p95 1,107.12 ms versus batch cap 2 p95 1,445.46 ms. Matching parity on 1,313 separate probes. | Measured workstation workload and shared probe sources. |
| D | Multi-pass SCRFD, 64 screened images and 281 small targets | Recall 132/281 single and 156/281 with 1280+1600. | Holdout gain with unmet FP/resource limits. |
| E | Procedural tracking, 24 encoded clips | Greedy IDF1 .8083, SORT-style .8259. MOTA .8372 and .8085 respectively. | Controlled fixtures and internal metric definitions. |
| F | Real KITTI tracking, 21 recordings and 1,260 frames | IDF1 .4001 greedy and .4528 SORT. Simultaneous gain interval +1.38 to +10.21 points. | Official TrackEval logic on short labeled windows. |
| G | KITTI reliability, 21 recordings and 29,969 clean emissions | Raw Brier .06743, confidence-only Platt .04841, learned Platt .07587. | External conditional-emission calibration. |
| H | COCO postprocessing, 48 holdout images | Raising native floor .10 to .40 moved precision .0791 → .6349 and recall .5526 → .2105. | Matched genuine-image subset, failed recall gate. |
| I | CNN classification, 384 train, 80 validation and 96 test images | Validation-selected fine-tuned CNN 42/96, scratch 49/96. | Independent custom COCO holdout, cross-task pretraining shares train images. |
| J | U-Net segmentation, same source counts | Selected no-augmentation U-Net .3598 foreground IoU and .5292 foreground Dice. | Target-present binary masks scored at 64 × 64. |
| K | API scheduling, six source images and 18 analysis plus 18 health calls per arm | Health p95 156.35 → 14.59 ms, analysis p95 696.16 → 733.96 ms. | ASGI generic detector fixture and one bounded worker. |
| L | Evaluation Studio, five composites and 57 faces | 56 correct known or unknown decisions. | Controlled composite evidence and approximate truth. |

![Three scoped comparisons from KITTI, COCO segmentation and API timing](phase10/benchmark-overview.svg)

## What transferred and what failed

The KITTI result supports optional SORT in comparable car footage, with the global greedy configuration retained. Camera compensation gained too little in independently identified moving windows. Temporal class aggregation has controlled results and lacks required genuine multiclass evidence. Confidence-only Platt transferred as an optional reliability estimate, while the learned candidate lost ranking and Brier quality in the external context. A higher suppression floor repeatedly traded recall for precision. Geometry tests for global assignment establish unmatched and competition behavior separately from real detection quality.

In Phase 8, both models underwent substantial optimization, including genuine parameter updates in the fine-tuned encoder. Validation-selected fine-tuning transferred poorly to the small independent test compared with scratch training. BCE plus Dice was more suitable than BCE alone on the held-out masks. The paired interval for removing augmentation spans zero. Both exports preserve decisions within tested settings. Phase 9 supports optional worker isolation for responsiveness under single native inference ownership.

## Validity, licensing and next experiments

Source selection, image licensing filters, detector pretraining overlap, modest independent source counts and one primary workstation limit claims. KITTI contributes one road domain with short windows. Fine training masks and detection boxes reflect annotation conventions. Small classification classes expose variance in model selection. A confidence mapping changes the meaning of scores and does not establish safer threshold behavior. The local single-worker runtime has no durable gallery, multi-user assurance or public deployment validation. Published reports and plots exclude private inputs and restricted checkpoints. Code, weights, source images and annotation rights are tracked separately.

Broader evaluation would benefit from new consented static fixtures, more generic domains, full-trip association, genuine multiclass temporal truth, representation-level transfer with independently licensed weights and repeated measurements on other CPU hardware. These remain open research questions.

## Reproducibility

Historical artifacts stay byte-matched to the captured baseline. Phase 7 repeated scoring exactly from the same cache and reproduced fresh detection and tracking exactly, with minute floating-point calibration drift. Phase 8 archives split, checkpoint and export checksums and verifies deterministic interrupted training in a controlled fixture. The production packaging was built and exercised locally. Hosted CI and public deployment remain unverified. Use the [reproduction workflows](../portfolio/DEMONSTRATIONS.md), [artifact register](phase10/evidence.json) and [final status](../portfolio/PROJECT_STATUS.md) for the supported scope.
