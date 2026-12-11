# Phase 6 · Global assignment and generic detection postprocessing

**Decision.** Keep the current NanoDet candidate floor .10, native class-agnostic hard NMS at .60, and the existing video CLI settings. The Phase 6 alternatives are opt-in research functions. Existing tracker consumers still receive low-confidence candidates. Static image recognition, personal identity galleries and face decisions were outside this work. [Frozen protocol](phase6-protocol.md) · [Promotion evidence](phase6/promotion.json)

## Research questions

1. Why did Phase 5 record so many unmatched NanoDet emissions?
2. How much precision does a higher static threshold buy, and what does it cost in recall, especially for crowded and small objects?
3. Do same-class hard suppression, linear and Gaussian Soft-NMS, or DIoU-NMS recover adjacent objects or reduce duplicates at a matched confidence floor?
4. When do global assignment and explicit unmatched options improve geometry-only matching over greedy choices?
5. How do algorithm cost and resource use scale from 10 to 500 boxes?

The Phase 5 reference remains ROC-AUC .9197 and PR-AUC .7294 for raw emitted correctness, Brier .04062 and ECE .00669 for confidence-only Platt, ROC-AUC .9072 for combined logistic + Platt and .8873 for combined MLP, and 94.04 ms feature extraction p95. Its cohort was examined previously. Its report, trained artifacts and definitions remain historical. [Phase 5 report](PHASE5_QUALITY_CALIBRATION.md)

## 6A · Historical failure audit

The frozen Phase 5 adapter retains anchors with maximum allowed sigmoid score ≥.10, decodes and clips XYXY in source pixels, then calls OpenCV `NMSBoxes` with a score threshold of zero and IoU .60. It takes at most 128 outputs. The adapter keeps the top class of six allowed categories even when another COCO class has a stronger score on that anchor. The COCO80 ordering from the network and the annotation category names were resolved separately. Numeric COCO category IDs are discontinuous. Phase 5 excluded images with annotated people and allowed-class crowd regions. The evaluator used all valid allowed-class instance boxes, confidence ordering, an inclusive IoU ≥.50 rule, exact class equality and one-to-one ties by annotation ID. It had no remaining allowed crowd regions to ignore. The raw model supplies independent allowed-class scores and class margins.

All 1,008 saved Phase 5 observations replayed exactly for matched annotation IDs, correctness labels and misses. Fresh NanoDet inference on the 36 original sources also reproduced their emission counts, scores and classes, with box coordinates checked within 1e−6 pixels. The retained annotation-relative labels were allocated in the frozen order below. Poor localization here is same-class IoU in [.10,.50). Wrong class requires IoU ≥.50 to another allowlisted class after checking duplicates. The outside-allowlist overlap is a geometric diagnostic, and residual boxes can contain background, semantic labeling ambiguities or unannotated objects.

| Historical outcome | Genuine originals | Synthetic variants |
| --- | ---: | ---: |
| Correct / emitted | 51 / 553 | 1,194 / 13,884 |
| Duplicate | 35 | 822 |
| Wrong allowlisted category | 4 | 156 |
| Poor localization | 111 | 2,880 |
| Overlap with annotated outside-allowlist object | 27 | 790 |
| Remaining unmatched below .30 | 313 | 7,792 |
| Remaining unmatched at or above .30 | 12 | 250 |
| Missed / annotated | 21 / 72 | 750 / 1,944 |

In a fixed, single-reviewer sample of 20 genuine residual boxes, 6 showed background, 7 another object or object part, 3 a small part of a correctly annotated target, 2 were indeterminate, 1 showed an integrated laptop keyboard with ambiguous annotation scope, and 1 showed a small pump-bottle-like object that could be missing from the labels. The sampling intentionally included high-score residuals and used distinct sources. There was no independent reannotation or adjudication, so the original precision denominators stand.

On the same 36 originals, **469 of 1,882** pre-NMS candidates at the .10 floor had their full-head winner outside the six-class allowlist. Requiring the full-head winner to be allowed changed 51/553 correct to **50/427**, with recall changing from 51/72 to 50/72. The permissive floor, class projection, poor localization and duplicate outputs all contributed. Full-head gating is a separate diagnostic with a measurable recall cost. [Historical replay](phase6/audit.json) · [Manual sample notes](phase6-review.json) · [Projection experiment](phase6/audit-projection.json)

## 6B and 6F · Source cohort and operating-point protocol

Use licensed COCO 2017 validation images and the existing Apache-2.0 OpenCV Zoo NanoDet FP32 checkpoint. The annotation archive was already local. The new run downloaded 14,281,889 bytes of individual JPEGs during the final acquisition. Sources were allowed only with COCO license IDs 4 or 5, corresponding to attribution and attribution-share-alike terms. The final sample contains 64 and 32 images respectively. The source manifest records Flickr provenance, image license, source SHA-256 and complete valid allowlisted annotations. Release artifacts contain numeric geometry and URLs. Original media remain separate. [COCO terms](https://cocodataset.org/dataset/termsofuse.htm) · [NanoDet license](https://huggingface.co/opencv/object_detection_nanodet/tree/main) · [Source manifest](phase6/manifest.json)

All 144 Phase 5 source IDs and their hashes were excluded. The annotation-only feasibility census found only seven same-class overlapping examples among the six Phase 5 categories and 23 after the first expansion to fifteen. Before looking at detector outcomes, Phase 6 expanded the allowlist to twenty generic classes and froze the source and split rules. The final 96 distinct sources use 48 development and 48 held-out images. Each split contains 12 sources in each exclusive stratum, assigned in order by same-class overlap, mixed-class overlap, other density ≥3, then lower density. Pairwise overlap means ground-truth IoU ≥.10. No accepted sources matched across either phase at exact byte hash or within six bits of the 63-bit low-frequency pHash. This audit cannot detect every near duplicate.

All images are genuine COCO photographs. We retain all allowed non-crowd boxes and exclude annotated people and allowed-class crowd images. The curated subset has 190 held-out objects, 68 crowded objects, 73 source boxes under 32² pixels, and 41 boundary-touching boxes. There are 33 same-class and 36 different-class crowded boxes, with one object participating in both groups. Thirteen of the twenty allowed classes have held-out truth. Class predictions in the other seven contribute operational errors, while COCOeval excludes categories with no eligible truth from its macro mean. There are no visibility or occlusion ratings. Geometric overlap is a proxy for crowding. Gold boxes cannot certify absence of unannotated objects.

Cache complete source-coordinate NanoDet candidates at score .05. The shared frame inference supplies identical decoded rows to every offline method. Reproduce native A scores and classes and boxes within 1e−6 through the cache. Choose raw threshold by development F1, select suppression parameters on development, freeze the manifest and selection digests, and only then decode the 48 held-out sources. The later test grid is descriptive. H uses the historical Phase 5 confidence-only Platt map as a transfer diagnostic, with the calibrated cutoff mapped from B's raw cutoff. Low-score pools in live video continue to use their original policy.

| Raw floor | Development F1 | Test precision | Test recall | Test F1 | Test AP50 | FP/image | Cached p95 ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| .05 | .0659 | .0338 | .5684 | .0639 | .4353 | 64.25 | 1.776 |
| .10 | .1471 | .0791 | .5526 | .1384 | .4337 | 25.46 | .508 |
| .15 | .2560 | .1542 | .5211 | .2380 | .4300 | 11.31 | .316 |
| .20 | .3656 | .2390 | .4579 | .3141 | .4149 | 5.77 | .280 |
| .25 | .4434 | .3333 | .4053 | .3658 | .3923 | 3.21 | .258 |
| .30 | .5015 | .4459 | .3474 | .3905 | .3611 | 1.71 | .259 |
| .40 | .5094 | .6349 | .2105 | .3162 | .2600 | .48 | .232 |
| .50 | .3611 | .7576 | .1316 | .2242 | .1974 | .17 | .216 |
| .60 | .1959 | .9474 | .0947 | .1722 | .1653 | .02 | .193 |
| .70 | .0782 | 1.0000 | .0211 | .0412 | .0221 | .00 | .184 |

Development selected .40. The .30 row has higher held-out F1, which illustrates operating-point instability under source transfer. It remains a descriptive result. At .40, the transferred Platt probability cutoff is .35385, computed as ?(a logit(s)+b) at s=.40. H retained exactly B's boxes and rankings. On A's complete emitted set, the transfer reduced Brier from .06434 to .05078 and ECE from .11625 to .01655. Emitted-correctness ROC-AUC (.88955) and PR-AUC (.55510) were identical. These are reliability endpoints, separate from detection AP. [Precision versus threshold](phase6/figures/precision-threshold.svg) ? [Recall versus threshold](phase6/figures/recall-threshold.svg)

## 6C · Suppression mathematics

For boxes A and B, IoU is the intersection area divided by the union area. Each step selects the highest remaining score. Native A and B use the historical OpenCV hard suppression across classes. The opt-in alternatives compare only predictions whose top class matches. Their ties use the original candidate row index. Original detector confidence, adjusted ranking score, source row and XYXY coordinates remain separately available. Capacity is 128 outputs for the image study. The 4,096 input bound is above the 3,549 anchors in the stock 416 input.

| Method | Rule for remaining comparable box j relative to selected box i |
| --- | --- |
| Hard NMS | Suppress j when IoU(i,j) > τ. |
| Linear Soft-NMS | Above τ, replace sⱼ by sⱼ × (1 − IoU(i,j)). Otherwise retain its score. |
| Gaussian Soft-NMS | Replace sⱼ by sⱼ × exp(−IoU(i,j)²/σ). |
| DIoU-NMS | Suppress when IoU(i,j) − ||centerᵢ − centerⱼ||² / diagonal² > τ. The diagonal belongs to the smallest enclosing axis-aligned box. |

Soft-NMS removes candidates whose decayed score falls below the operating floor. The ranking score expresses suppression-aware priority. Weighted Box Fusion was excluded because the benchmark has one detector pass and no validated independent ensemble or multiscale streams. [Soft-NMS paper](https://arxiv.org/abs/1704.04503) · [Distance-IoU paper](https://arxiv.org/abs/1911.08287)

## 6D · Global assignment

The geometric affinity matrix S has one row per prediction and one column per ground-truth target, with shared IoU implementation. Valid edges satisfy the threshold and exact generic class equality. One-to-one assignment allows each row and column at most once. Confidence-greedy chooses each prediction in descending score order and takes its best remaining eligible target. IoU-greedy scans eligible pairs in descending overlap. The ungated solver minimizes −S on the rectangular matrix, then vetoes assignments that fail the class or IoU gate and returns the unmatched sets. This post-veto can discard feasible global alternatives.

Gated Hungarian uses the existing SciPy-backed assignment utility. For n predictions and m targets, its n × (m+n) cost matrix has m real columns and n zero-cost dummy columns. A valid pair costs −(1+min(n,m)) − Sᵢⱼ. An invalid real pair costs +1. This structure maximizes valid cardinality before summed IoU, with an explicit unmatched option per prediction. Any unused target is also returned. Greedy ties resolve by source row, then target column. SciPy receives a deterministic row and column order. Tied optimal permutations can differ across solver versions, so tests freeze behavior on the pinned environment without perturbing the cost.

In the competition fixture, targets span x=[0,10] and [4,14] and predictions span x=[1,11] and [−2,8], all with identical y extent. The first prediction has confidence .95. Both greedy strategies take its .8182 overlap with the first target and leave the second prediction unmatched. The global solution takes .5385 and .6667 for **two matches and summed IoU 1.2051**. A separate fixture with swapped classes demonstrates two valid cross-pairs with gated assignment, versus zero after vetoing the ungated optimum. Duplicate, ambiguous, rectangular, all-invalid and empty fixtures show explicit unmatched lists. These are synthetic geometry results and are separate from benchmark metrics. [Fixtures and assignment traces](phase6/geometry.json)

## 6E and 6G · Held-out crowding and ablation

Operating metrics use the fixed class-aware confidence-ordered matcher at IoU .50. Official COCOeval 2.0.10 code runs separately on the selected sources and classes using stock per-image per-class maxDets 100, 101 recall points, and the 10 IoU thresholds .50–.95. The table reports COCOeval **subset** AP, while the plot’s pooled precision–recall curves show the operating matcher. Global assignment does not affect these figures. [COCO detection metric definition](https://cocodataset.org/dataset/detection-eval.htm) · [PR curves](phase6/figures/precision-recall.svg)

| Arm | Precision | Recall | F1 | AP50 | AP50:95 | Duplicates | Crowd recall | Small recall | FP/image | Mean IoU | Post p95 ms | Total p95 ms | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A ? Native hard .10/.60 | .0791 | .5526 | .1384 | .4337 | .2623 | 55 (4.1%) | .6029 | .2603 | 25.46 | .7536 | 7.25 | 348.26 | 128.59 |
| B ? Native hard .40/.60 | .6349 | .2105 | .3162 | .2600 | .1814 | 4 (6.3%) | .3235 | .0411 | 0.48 | .8141 | 6.82 | 320.48 | 128.54 |
| C ? Class-aware hard .40/.50 | .6721 | .2158 | .3267 | .2652 | .1840 | 1 (1.6%) | .3382 | .0411 | 0.42 | .8129 | 7.21 | 347.91 | 128.76 |
| D ? Linear .40/.50 | .6721 | .2158 | .3267 | .2652 | .1840 | 1 (1.6%) | .3382 | .0411 | 0.42 | .8129 | 7.31 | 326.08 | 128.91 |
| E ? Gaussian .40, ?=.30 | .6964 | .2053 | .3171 | .2598 | .1810 | 0 (0.0%) | .3088 | .0411 | 0.35 | .8136 | 5.90 | 349.50 | 128.86 |
| F ? DIoU .40/.45 | .6721 | .2158 | .3267 | .2652 | .1840 | 1 (1.6%) | .3382 | .0411 | 0.42 | .8129 | 6.72 | 326.61 | 128.54 |
| H ? Platt equivalent of B | .6349 | .2105 | .3162 | .2600 | .1814 | 4 (6.3%) | .3235 | .0411 | 0.48 | .8141 | 6.36 | 360.15 | 129.21 |
| I ? Combined, same as C | .6721 | .2158 | .3267 | .2652 | .1840 | 1 (1.6%) | .3382 | .0411 | 0.42 | .8129 | 7.07 | 327.92 | 128.76 |

G (Weighted Box Fusion) was ineligible. H changed calibration only. For example, native A recovered 7/9 annotated chairs, 21/40 bowls, and 19/36 cars. Per-class precision, recall, F1, and COCO AP50 are in the results.

At the common .10 score floor, class-aware hard, linear, and DIoU each matched **43/68 crowded objects** versus **41/68** for A. Each reached **112/190** overall versus **105/190** for A. Gaussian reached 40/68 crowded and 108/190 overall. Its AP50 was highest among the common-floor arms at **.4723** versus **.4337** for A, with FP/image reduced from 25.46 to 14.46. Hard, linear and DIoU recovered two crowded objects, below the +.05 absolute promotion gain. Results at .40 are dominated by score selection. C, D, and F produced the same held-out metrics in that regime. The preselected combined arm I resolved to C.

Against A, C’s paired source-bootstrap 95% intervals were **[+.4532,+.7021]** for precision, **[−.4201,−.2671]** for recall and **[−.3860,−.1563]** for crowded recall. Under A, an eligible raw candidate was absent even at .05 for 63 of the 85 missed targets. Five had an eligible candidate only below .10, and 17 had one at or above .10 before NMS, capacity and one-to-one assignment. Among examples, A matched 19/73 small targets and 32/41 boundary-touching targets. C at .40 matched 3/73 and 16/41 respectively. [Duplicate rates](phase6/figures/duplicates.svg) · [Crowded recall](phase6/figures/crowded.svg) · [Observed failure geometry](phase6/figures/failure-cases.svg) · [Full subgroup and class results](phase6/results.json)

The 20-class full-head winner diagnostic showed 3,195 projected-class changes among 11,306 candidate anchors at .05. Its A-floor gate removed 181 final emissions while losing four correct detections (101/1,146 with recall .5316). This diagnostic therefore does not explain all low precision, and it also lost AP50.

## 6H · Computational complexity and runtime

Hard and Soft-NMS can require O(n²) pair comparisons when many proposals survive. Selecting at most k pivots bounds pair work by O(kn). Same-class grouping reduces geometry comparisons. Candidate ordering and array filtering add implementation overhead. Native OpenCV does not expose its internal box-comparison count. The additional storage per suppression call is linear in n for the active indices, score and pivot overlap vectors. Geometry association computes n × m IoUs. Confidence-greedy adds sorting and up to n row scans. Pair-greedy sorts up to nm eligible edges, with O(nm log(nm)) sorting work in the dense limit. Classical Hungarian has a cubic square worst-case bound. The pinned SciPy implementation is a rectangular Jonker–Volgenant variant. Dummy columns expand the gated solve to n × (m+n). Observed timing depends on geometry, gating density, compiler and host load.

| Mode | p95 at 10 | 25 | 50 | 100 | 250 | 500 | Geometry comparisons at 500 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native | .080 | .117 | .211 | .416 | 1.652 | 8.317 | Opaque |
| hard | 1.641 | 5.407 | 9.399 | 21.987 | 53.159 | 182.004 | 29,096 |
| linear | 3.421 | 5.550 | 12.808 | 20.011 | 52.723 | 251.548 | 31,340 |
| gaussian | 1.617 | 4.214 | 12.178 | 19.232 | 73.011 | 189.373 | 31,061 |
| diou | 2.094 | 6.179 | 15.531 | 28.225 | 93.270 | 223.906 | 29,338 |
| confidence | .311 | .890 | 1.692 | 3.228 | 18.454 | 62.679 | 187,500 |
| iou | .417 | .433 | .672 | 2.519 | 12.684 | 53.678 | 187,500 |
| hungarian | .200 | .350 | .797 | 1.622 | 19.227 | 46.966 | 187,500 |
| gated | .295 | .643 | .628 | 2.171 | 22.127 | 70.556 | 187,500 |

Values are milliseconds from the repeated synthetic sweep of 25 calls per point. The two executions preserve comparison counts, matrix shapes and assignments. Their runtime spread shows the sensitivity of these microbenchmarks to host contention. At 500 predictions and 375 targets, the primary rectangular matrix is 500 ? 375 and the gated matrix is 500 ? 875. The maximum tracked per-call allocation was about 11.45 MiB for assignment, with the broadcast IoU work included. Runtime-library native allocations vary, so the synthetic process high-water and isolated detector RSS are also provided. [Runtime by size](phase6/figures/algorithm-scale.svg) ? [First sweep](phase6/geometry.json) ? [Repeated sweep](phase6/geometry-repeat.json)

The complete NanoDet timing used two interleaved repeats per arm over the same 48 held-out JPEGs and one OpenCV CPU thread. It reran resize, fresh model forward, box decode and suppression in each arm. It excludes source-file decoding and evaluation. Fresh process peak working set uses the same 48 images per distinct configuration. The selected high-floor arms used at most .62 MiB more process peak memory than A. At the equal .10 floor, native candidate filtering and suppression took .51 ms p95 on cached rows, versus 9.94 hard, 8.90 linear, 5.43 Gaussian and 12.73 DIoU. Complete timings also include decode work and should be compared separately. Small differences belong to this shared workstation and sample. [Quality versus latency](phase6/figures/quality-latency.svg) · [Inference runtime and memory](phase6/runtime.json) · [Cached floor and suppression runtime](phase6/cached-timing.json)

## Promotion, blocked endpoints and threats to validity

The frozen gates require a +.10 precision or +.05 crowded-recall gain with paired interval above zero, ≤.02 recall loss, ≥10% fewer duplicates per image without increasing duplicate fraction, no FP/image increase, added p95 postprocess ≤5 ms, added peak ≤64 MiB, verified unmatched handling, and API and video regressions passing. Higher-threshold arms improved precision but exceeded the recall-loss limit by a wide margin. The common-floor diagnostics show modest genuine recall gains and motivate research on a broader dataset. No configuration met the promotion criteria. Native A is retained. [Machine decision](phase6/promotion.json)

The originally planned six-class new crowd cohort was blocked by source availability after license, crowd and past-source filters. The expanded cohort is a source-disjoint but curated sample from the same benchmark family. The small number of sources per stratum, seven test classes without annotated positives, stock COCO annotation gaps and the single-reviewer audit limit generalization. Occlusion severity is unmeasured on the genuine cohort, and object overlap also reflects nearby or nested objects. WBF lacked compatible prediction streams. Detector pretraining overlap is unknown. Phase 6 makes no claim about full COCO leaderboard performance, future tracking gains, field prevalence, or latency across devices.

The implementation and feasible Phase 6 experiments are complete. The full pinned suite passed 240 Python tests with the four existing skips and 14 JavaScript tests. The Phase 4 greedy video CLI at interval 1 passed a real NanoDet smoke with seven frames and seven detector calls. Held-out rescoring from the same frozen candidates reproduced the published results byte for byte. [Test results](phase6/regression.json) · [Held-out replay](phase6/score-replay.json). Phase 7 was left unstarted.

## Reproduction

Run from the repository root with the pinned Python 3.11 environment. Reuse the Phase 4 checkpoint and Phase 5 observation caches in their existing ignored paths. Install the optional official COCO evaluator and plotting package in the research environment. Use a fresh output directory. The initial acquisition is bounded to 40 MiB of original JPEGs locally, plus the existing 241 MiB compressed COCO annotation archive. The report can be regenerated without JPEGs once the numeric artifacts are produced.

~~~powershell
$root = 'data/benchmarks/phase6_repro'
$prior = 'docs/research/phase5/manifest.json'
$assets = (Resolve-Path 'data/private/evaluation/phase4_assets').Path
$model = Join-Path $assets 'nanodet.onnx'
python -m pip install pycocotools==2.0.10 matplotlib==3.10.9
python -m scripts.evaluation.phase6_data prepare --root $root --previous $prior --archive data/benchmarks/phase5/annotations.zip
python -m scripts.evaluation.phase6_audit --phase5 data/benchmarks/phase5 --output "$root/audit.json" --sheet "$root/audit-sheet.png"
python -m scripts.evaluation.phase6_audit --phase5 data/benchmarks/phase5 --checkpoint $model --output "$root/audit-projection.json"
python -m scripts.evaluation.phase6_data development --root $root --previous $prior --checkpoint $model
python -m scripts.evaluation.phase6_study freeze --root $root --phase5-frozen docs/research/phase5/frozen.json
python -m scripts.evaluation.phase6_data test --root $root --previous $prior --checkpoint $model --frozen "$root/frozen.json"
python -m scripts.evaluation.phase6_study score --root $root
python -m scripts.evaluation.phase6_geometry --output "$root/geometry.json"
python -m scripts.evaluation.phase6_runtime --root $root --checkpoint $model
$env:FACEFIND_PHASE4_ASSETS = $assets
$env:PYTHONPATH = (Join-Path $assets 'portable')
python -m pytest -p no:cacheprovider -q tests scripts/evaluation -rs | Out-File -Encoding utf8 "$root/python-regression.txt"
node --experimental-default-type=module --test tests/test_desktop_frontend.mjs tests/test_evaluation_studio.mjs | Out-File -Encoding utf8 "$root/javascript-regression.txt"
python -m scripts.evaluation.phase6_publish --root $root --destination "$root/published" --python-log "$root/python-regression.txt" --js-log "$root/javascript-regression.txt"
python -m scripts.evaluation.phase6_runtime --root $root --cached-output "$root/published/cached-timing.json"
python -m scripts.evaluation.phase6_geometry --output "$root/published/geometry-repeat.json"
python docs/research/render_phase6.py --source "$root/published" --destination "$root/published/figures"
~~~

Phase 5 preparation and clean environment instructions are in its [reproduction section](PHASE5_QUALITY_CALIBRATION.md#reproduction). Phase 4’s optional tracking assets are in its [reproduction section](PHASE4_ROBUST_VIDEO_ANALYTICS.md#reproduction).

