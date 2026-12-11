# Phase 7 — External generalization and reproducibility

## Research questions and scope

Do Phase 4’s motion and scheduling results transfer from procedural scenes and sparsely labeled footage to annotated road video? Does the Phase 5 correctness model improve probabilities or selective ranking for external car detections, including genuinely occluded vehicles? Do Phase 6’s suppression and score-floor trade-offs persist when the dataset changes?

The evaluation uses [the frozen Phase 7 protocol](phase7-protocol.md) and [KITTI’s labeled tracking partition](https://www.cvlibs.net/datasets/kitti/eval_tracking.php). All 21 recordings contribute their centered 60-frame left-color window, for 1,260 frames at nominal 10 Hz. The 126-frame robustness panel uses every tenth frame within each window. Its three synthetic interventions use the severe Phase 5 settings and reuse the same clean frames and labels. Neither analysis fits a model or chooses a setting using these outcomes. The study uses the existing NanoDet checkpoint and produces only generic car detections and anonymous run-local track IDs. Face matching, recognition thresholds and galleries were left as they were.

KITTI data are from Andreas Geiger, Philip Lenz, Christoph Stiller and Raquel Urtasun and are used under [CC BY-NC-SA 3.0](https://www.cvlibs.net/datasets/kitti/index.php). Local acquisition uses byte ranges of the original ZIP with its publisher ETag, checks ZIP member CRCs and records SHA-256 for each selected frame and the annotation and sensor archives. The published bundle contains manifests and aggregate numeric evidence. Media, annotations, position logs and full detection caches stay under ignored local paths.

## What the earlier evidence could support

| Phase | Prior evidence and how Phase 7 uses it |
| --- | --- |
| 1 | CPU profile and embedding ablation on historical recognition cohorts. Phase 7 preserves the recorded scope, including its host dependence. |
| 2 | The single-pass detector retained its default after held-out WIDER FACE and composite gates. Those evaluations concern faces and their existing results remain the evidence for that decision. |
| 3 | Greedy IoU at interval 1 survived selection on procedure-generated scenes. It anchors the external tracking comparison. |
| 4 | Pinned TrackEval validated metrics on controlled sequences. The recorded pilot had 12 assessed target boxes and insufficient evaluation regions for tracking promotion. KITTI adds dense labels and independent ego-speed records. |
| 5 | A frozen learned model improved calibration on COCO-derived images but missed ranking, risk and timing gates. KITTI measures transfer on new recorded images and clean frames containing annotated occluded cars. |
| 6 | A source-disjoint COCO subset still shared the benchmark family. KITTI adds an external source and genuine occlusion labels. The matched-floor arm isolates the transfer of suppression, with the .40 arms measuring the floor trade-off. |

The audit records the earlier reports, protocols and decision artifacts by checksum. Historical decisions keep their original evidentiary scope. [Machine-readable historical audit](phase7/historical-audit.json)

## Measurement definitions

- **Detection** uses confidence-ordered .50 IoU matching to scored cars, including truncation and visibility levels 0–2. The priority is scored car, duplicate, then Van, unknown-visibility car or DontCare ignore. Precision and false positives are relative to these labels and regions. Crowding is car-to-car IoU of at least .10. Recall includes missed targets.
- **Calibration** conditions on emissions from native A after the detection ignore policy. Every score arm uses the same correctness labels. The car-only allowlist changes the Phase 5 input distribution, including setting the class margin to zero. A frame-level occlusion slice includes all eligible emissions from frames with at least one occluded car, so the slice retains false positives. Equal-score blocks stay intact in selective risk.
- **Tracking** uses the official KITTI preprocessing and HOTA, CLEAR and Identity classes from the pinned TrackEval revision. The preprocessing scope differs from the detection recall scope, especially for truncated cars and ignored predictions. Tracking uses all eligible observations and predictions in each sampled window and starts new run-local state per sequence. The resulting estimates apply to windows from KITTI training.
- **Uncertainty** uses paired sequence-cluster bootstrap intervals with 2,000 draws. Whole correlated windows travel together in each draw, as do all paired conditions. The four primary IDF1 contrasts use simultaneous Bonferroni-adjusted intervals. Other intervals are descriptive. The tracking devkit did not provide a raw-drive crosswalk, so the analysis treats published sequences as clusters. Shared raw drives could make intervals too narrow.

## Detection transfer and robustness

| Clean operating point | Precision | Recall | Crowded recall | Duplicates | FP/frame |
| --- | ---: | ---: | ---: | ---: | ---: |
| A · native .10/.60 | .1065 | .7126 | .6614 | 1,543 | 21.25 |
| B · native .40/.60 | .7946 | .4178 | .3744 | 41 | .38 |
| I · hard .40/.50 | .8165 | .4160 | .3715 | 8 | .33 |
| I · hard .10/.50 | .1288 | .6882 | .6250 | 436 | 16.55 |

Native A matched 3,193 of 4,481 scored car boxes. It recovered 1,966/2,280 fully visible cars (86.2%), 906/1,457 partly occluded cars (62.2%) and 321/744 largely occluded cars (43.1%). This is a visibility association on genuine annotations. Other differences among those groups, including box size, can contribute to the measured gap.

Raising the native floor again traded recall for precision. The loss was 29.48 points [−34.89, −24.71]. At the matched .10 floor the alternative reduced duplicates by 71.7%, while crowded recall fell 3.64 points [−4.33, −2.66] and overall recall fell 2.43 points [−3.06, −1.55]. Its precision gain was 2.23 points [1.65, 2.85], below the Phase 6 gate. The car-only panel isolates suppression between boxes in one class. All tested alternatives missed the external quality gates. [Operating results and intervals](phase7/quality.json)

| Native A on matched robustness panel | Precision | Recall | Recall change vs clean, percentage points [95% CI] |
| --- | ---: | ---: | ---: |
| Clean | .1051 | .7149 | — |
| Level-3 JPEG | .0982 | .7240 | +0.90 [−3.90, +5.32] |
| Level-3 motion blur | .1097 | .4864 | −22.85 [−29.97, −17.45] |
| Level-3 underexposure | .1214 | .6878 | −2.71 [−6.97, +0.86] |

The matched motion intervention produced the largest recall drop. JPEG and underexposure intervals span zero for recall. The synthetic panel measures sensitivity to these specific interventions on recorded scenes. Genuine visibility strata are reported separately.

## Calibration transfer

| Clean score, 29,969 eligible emissions | ROC-AUC | Brier | ECE |
| --- | ---: | ---: | ---: |
| Raw confidence | .9285 | .06743 | .13423 |
| Frozen confidence-only Platt | .9285 | .04841 | .01673 |
| Frozen learned logistic + Platt | .9182 | .07587 | .07658 |

The learned model's Brier gain was −.00845 [−.01782, +.00107] and its AUC gain was −.01030 [−.01907, −.00273]. At matched 90.003% coverage its risk gain was −.00019 [−.00071, +.00018]. On 21,377 eligible emissions from frames containing an annotated partly or largely occluded car, learned Brier was .09177 versus .07562 raw. The paired Brier gain on that slice was −.01615 [−.02483, −.00749]. Confidence-only Platt improved Brier by .01902 [.01587, .02210] and retained exactly the same clean AUC and matched selective risk. The existing learned candidate missed the quality gates and raw confidence stays the runtime score. [Reliability bins, selective risk and corruption slices](phase7/quality.json)

## Recorded tracking

| Arm | HOTA | IDF1 | MOTA | ID switches | IDF1 difference vs greedy, simultaneous interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Greedy/1 | .3481 | .4001 | .0091 | 120 | — |
| SORT/1 | .3706 | .4528 | .0681 | 76 | +.0527 [+.0138, +.1021] |
| Two-stage/1 | .3616 | .4368 | −.0910 | 83 | +.0367 [−.0169, +.0934] |
| SORT + camera/1 | .3700 | .4520 | .0718 | 70 | secondary comparison |
| Greedy/2 | .3280 | .3914 | .0725 | 82 | −.0087 [−.0499, +.0189] |
| Greedy/3 | .2980 | .3425 | .0814 | 65 | −.0576 [−.1105, −.0158] |

KITTI preprocessing retained 4,067 ground-truth boxes from 145 sequence-local tracks. SORT improved identity continuity on this panel, with its simultaneous interval above zero, and gained 5.90 MOTA points. Two-stage had more output boxes and lost 10.01 MOTA points. Greedy/2's average IDF1 loss was inside the permitted budget, while its lower confidence bound exceeded the tolerated loss in magnitude. Greedy/3 missed both IDF1 criteria. Fewer detected frames also produce fewer opportunities to record a switch, so switches are read alongside recall-sensitive metrics.

Publisher OXTS speeds yielded 13 moving, five stationary and three mixed windows. On moving windows SORT IDF1 was .51718 and compensated SORT was .51714. The camera arm missed the required gain despite five fewer switches in that stratum. Stationary MOTA was identical for both arms on the sampled windows. The car-only cohort cannot assess the Phase 4 multiclass smoothing gate. [Sequence-level tracking and motion results](phase7/quality.json)

## CPU cost and promotion gates

| Arm | CPU p50 / p95, ms per frame | Processing FPS | Detector calls across 504 timed frames |
| --- | ---: | ---: | ---: |
| Greedy/1 | 103.37 / 200.12 | 8.39 | 504 |
| SORT/1 | 105.38 / 202.94 | 8.43 | 504 |
| Two-stage/1 | 97.40 / 176.50 | 9.24 | 504 |
| SORT + camera/1 | 131.44 / 272.75 | 6.31 | 504 |
| Greedy/2 | 62.64 / 178.48 | 15.67 | 252 |
| Greedy/3 | 12.30 / 129.49 | 22.71 | 168 |

SORT alone passed the external tracking gates on this panel. Its p95 was 1.014× greedy, inside the 1.15× ceiling. This establishes eligibility under the sampled KITTI protocol. Phase 7 delivers the evidence and leaves the CLI at greedy/1. The timed prefixes cover two interleaved passes of 12 frames per recording and the shared timing process peaked at 170.66 MiB. [Timing runs](phase7/runtime.json) · [Machine-readable gate decisions](phase7/promotion.json)

In fresh-process comparisons on 63 frames per repeat, the floor-matched hard arm raised postprocess p95 from 1.39 to 3.90 ms and added 0.63 MiB to peak working set. It met the resource limits and failed the quality limits. The learned path added 18.71 MiB to peak working set. Its features took 73.94 ms p95 per image, above the 15 ms budget. Applying the probability mappings took 0.026 ms p95 per detection when normalized by the number of detections in each frame. [Isolated resource measurements](phase7/resources.json)

## Remaining evidence gaps

The 60-frame windows support short-run association comparisons. Long occlusions and full-drive tracking remain unresolved. KITTI provides one road domain and one benchmark taxonomy. The study therefore leaves transfer to other environments, true low-light acquisition and other categories open. Model pretraining overlap could not be verified. The Phase 5 transfer combines changes in scene distribution, correctness prevalence and class margin, so the learned model's loss cannot be assigned to any one factor. A single host bounds the runtime conclusions. The static biometric evaluations retain the scope documented in Phases 1 and 2.

## Reproducibility result

Same-cache rescoring reproduced the quality JSON byte for byte. A second full extraction reproduced candidate geometry, raw confidence, camera transforms, detection metrics and tracking metrics exactly. Learned probabilities differed by at most 1.34 × 10⁻⁹, and the largest change in any reported calibration value was 3.34 × 10⁻¹¹. After observing the floating-point drift, the verifier adopted an absolute tolerance of 10⁻⁸ for these fresh-run probability and calibration comparisons. [Reproduction checks](phase7/reproduction.json)

The regression suite passed 247 Python tests and all 14 JavaScript tests. Four existing Python cases skipped because the host lacks the required shaping fonts or directory-symlink privileges. [Regression totals](phase7/regression.json)

## Reproduction

Run from the repository root in the pinned Python 3.11 research environment. Reuse the Phase 4 [NanoDet and TrackEval setup](PHASE4_ROBUST_VIDEO_ANALYTICS.md#reproduction). Both are checked against the original checkpoint digest and evaluator commit. Use fresh output paths.

~~~powershell
$root = 'data/benchmarks/phase7_repro'
$assets = (Resolve-Path 'data/private/evaluation/phase4_assets').Path
$weights = Join-Path $assets 'nanodet.onnx'
$trackeval = Join-Path $assets 'TrackEval'
$env:OPENBLAS_NUM_THREADS = '1'
python -m scripts.evaluation.phase7_data $root
python -m scripts.evaluation.phase7_study extract $root $weights "$root/cache-a"
python -m scripts.evaluation.phase7_study extract $root $weights "$root/cache-b"
python -m scripts.evaluation.phase7_study score $root "$root/cache-a" $trackeval "$root/quality-a.json"
python -m scripts.evaluation.phase7_study score $root "$root/cache-a" $trackeval "$root/quality-a-replay.json"
python -m scripts.evaluation.phase7_study score $root "$root/cache-b" $trackeval "$root/quality-b.json"
python -m scripts.evaluation.phase7_study runtime $root $weights "$root/runtime.json"
python -m scripts.evaluation.phase7_resources $root $weights "$root/resources.json"
$env:FACEFIND_PHASE4_ASSETS = $assets
$env:PYTHONPATH = Join-Path $assets 'portable'
python -m pytest -p no:cacheprovider -q tests scripts/evaluation -rs |
  Out-File -Encoding utf8 "$root/python-regression.txt"
node --experimental-default-type=module --test tests/test_desktop_frontend.mjs tests/test_evaluation_studio.mjs |
  Out-File -Encoding utf8 "$root/javascript-regression.txt"
python -m scripts.evaluation.phase7_publish $root "$root/published"
~~~

Run timing sequentially on an otherwise idle host. Direct tracking timing includes PNG read and decode, online detection and online association. The resource comparison launches a clean process per arm and measures candidate decode through emission, plus the additional working set for the optional quality model. The publisher requires byte-identical same-cache scoring. Fresh extraction must retain exact boxes, raw confidence, transformations, tracking and detection metrics. Floating-point differences in learned probabilities and calibration metrics must stay within an absolute tolerance of 1e−8. Timing and resource measurements are stored separately. The [checksum register](phase7/checksums.json) anchors the published bundle.
