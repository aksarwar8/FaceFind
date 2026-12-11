# Phase 2 · Advanced SCRFD detection

## Research questions

1. Does the current detector reproduce the historically measured small-face recall, and where do its misses concentrate?
2. Can a smaller full-frame pass, a larger pass, or overlapping tiles recover useful faces without adding too many duplicate or false detections?
3. Can a bounded adaptive detector recover enough of the fixed strategy’s benefit with fewer calls?
4. Do the extra detections improve end-to-end identification and unknown rejection on the frozen composite cohort at acceptable CPU cost?

## Existing detection path and frozen replay

The legacy group detector downsizes only above a 1280 px long edge, preserves aspect ratio, and pads bottom/right with zeros to stride 32. InsightFace presents a BGR-to-RGB blob with pixel mean 127.5 and divisor 128. The export decodes point-relative XYXY boxes and five landmark pairs at strides 8/16/32. Score floor .50 and score-ordered NMS .40 are applied within a pass. The adapter invokes InsightFace with `max_num=0`, so there is no explicit top-N detection cap. The legacy adapter removes scale by dividing coordinates by the nominal resize factor. Bounding boxes are clipped for the working-image API geometry. The old evaluator used un-clipped XYXY for historical parity. Enrollment runs 1280 first, then a 640 cap only after zero usable boxes. Its control flow is independent of all new group options.

The [frozen replay](phase2-baseline.json) produced exactly **3,519 TP, 163 FP and 2,096 FN** on the original **500 images and 5,615 faces**. Precision **95.57%**, recall **62.67%**, F1 **75.70%**, and **0.326 FP/image**. A 20 px face means an original annotation whose bottom minus top is at most 20, measured before resizing. Ground truth retains positive-width/height boxes as in the original evaluator. Score-ordered greedy assignment matches each prediction at most once with an unmatched face at IoU ≥.50.

| Original annotation height | Correct / total | Recall |
|---|---:|---:|
| ≤20 px | 1,287 / 2,931 | 43.91% |
| >20–40 px | 1,016 / 1,331 | 76.33% |
| >40 px | 1,216 / 1,353 | 89.87% |

Replay latency was **630.21 ms mean, 574.29 ms p50, 1,036.13 ms p95**, 500 forward calls. This timer includes geometry mapping and excludes image decode and scoring. Process peak was approximately **1,481 MiB**, including an initial five-image shape-specialized parity probe. The five probe images had identical dynamic-versus-specialized row counts and coordinates close within 1e−3 absolute and 1e−5 relative tolerance. The entire matched TP/FP/FN replay used a single dynamic CPU session. The historic 526.14 ms mean used a different run/runtime/timing boundary. Neither latency difference is an optimization result.

The frozen version of the Phase 1 image pipeline remains the compatibility baseline. AdaFace batch cap 1, ONNX Runtime automatic threading and FP32 checkpoints are unchanged. INT8 remains out of scope with checkpoint rights unresolved. The Phase 1 metrics refer to their own fixed workloads.

## Cohorts, protocols and separation

The [predeclared protocol](phase2-protocol.md) freezes eligibility and promotion gates. The legacy 500 is historical, and its first 24 supplied development data. The later 64-image holdout excludes the entire historical 500, all single-eligible-annotation cases and prior recoverable YOLO/SCRFD prediction paths. Use these as Phase 2 held-back images. They cannot rule out exposure in model training, unlogged experiments, or near-duplicate scenes. WIDER FACE contains uneven image density and representativeness by design. Pure coordinate tests use synthetic geometry. Composite recognition uses existing LFW-derived annotated images and a frozen 50-reference gallery.

The selector screened 1,945 prior paths using four recovered prediction logs and the saved 500-image manifest. The eligible pool had 737 multi-face images. The seeded holdout contains 64 images, 574 faces and 281 faces at most 20 px. The artifact fingerprints the cohort order and annotation bytes.

The main .50 precision, recall and F1 reuse the historical matching convention. The same matching at .75 gives a stricter localization measure. Custom AP integrates the precision envelope over retrieved recall using the retained ≥.50 ranked scores. This operational score does not sweep detections filtered out by the network threshold and merge rules. A duplicate FP is an unmatched prediction whose IoU with an already assigned annotation reaches .50. This diagnostic is separate from all FP. Cluster uncertainty uses a paired image-level bootstrap with 2,000 seed-926 draws. It does not resample individual faces as independent observations.

The local assets provide validation images, raw boxes, and a previously retained official evaluator bundle with Easy/Medium/Hard masks. This phase did not run the full official evaluation with its difficulty/ignore rules. The 500-image mean implies roughly 34 CPU minutes for a single full 3,226-image pass on this host before adding other strategies, so the bounded Phase 2 matrix used custom held-out metrics. WIDER FACE is used here for offline noncommercial detector research. Nothing here grants image redistribution or checkpoint-derivative rights. Genuine group-photo recognition with appropriate consent and identity truth remains unavailable. [WIDER FACE benchmark and protocol](https://mmlab.ie.cuhk.edu.hk/projects/WIDERFace/index.html) · [Project model and dataset rights](../../models/face/MODEL_LICENSES.md)

## Geometry and experimental strategies

- Group requests default to the legacy single 1280 cap. The 1280-only candidate is the same baseline A. The other caps preserve aspect and do not upscale except the explicit 1600 candidate, which can enlarge the content. Identical prepared raster shapes are skipped within a scale plan. For the 1280 pass in a multi-pass plan, the implementation calls the existing baseline geometry.
- Tile origins distribute hops evenly between origin and the final image edge. Tile width, height and nominal overlap are startup options. Actual overlap can exceed nominal overlap when the last edge is constrained. Every raw tile uses its own working-image origin and bottom/right stride padding. A small image that fits a single tile uses the full pass once.
- Alternate jobs map boxes through the realized x/y scale and inverse pad/origin; their mapped boxes are clipped at the ROI, while all landmark points are preserved and mapped. Cross-pass NMS sorts by original confidence with stable ties, suppresses only overlapping candidates from different passes, and keeps the winning box and landmark set together. The .55 default and .45 development ablation use no score or geometry averaging.
- The adaptive candidate uses the first full pass. Above 1280 px original long edge, a sparse result (<3) or median detection height ≤40 px triggers tiles. On 720–1280 px inputs, an empty/small median (≤36 px) with no detected face reaching .40 of image height triggers 1600. Otherwise it stays single. Low counts and observed sizes are imperfect proxies for missing faces. The adaptive policy is deterministic and has no ground-truth access.
- All experimental plans cap source dimensions (≤8192 edge, ≤16 MP and aspect ≤1280:1), tiles (9 default), passes (10), and cumulative padded detector pixels (8 million). Over-budget plans fall back to the complete existing single result, with a diagnostic flag, without dropping a suffix of tiles or faces. Each pass shares the same initialized dynamic CPU session. Synthetic shape probes confirm output anchors/dimensions at 640, 1280 and 1600 on square and rectangular tensors.

## Development failure analysis and selection

Small size, boundary, crowd, close-up and occlusion are labeled diagnostic strata and can overlap. The close-up stress is a crop-derived controlled test of actual WIDER FACE examples. The historical three difficult references are retained as established prior observations and are not newly reused without consent evidence. Partial seam faces can be clipped on one tile and duplicated or missed after merging. Two nearby but distinct faces must remain separate, and masks for seam cases use a fixed 640/.25 tile grid for comparisons across all strategies. Synthetic tests exercise exact seam correspondence, overlap, and deterministic tie-breaking. Annotated examples remain in the ignored `data/private/evaluation/phase2_development_failure_examples/` directory.

| Arm | Recall | ≤20 px matches | FP/image | Mean detector calls | Warm p95 ms |
|---|---:|---:|---:|---:|---:|
| 640 | 75.79% | 3/14 | 0.167 | 1.00 | 928 |
| 1600 | 76.84% | 5/14 | 0.333 | 1.00 | 3610 |
| single | 76.84% | 6/14 | 0.208 | 1.00 | 5172 |
| 640+1280 | 78.95% | 6/14 | 0.250 | 2.00 | 3968 |
| 1280+1600 | 80.00% | 6/14 | 0.375 | 2.00 | 5154 |
| tile640-25 | 77.89% | 6/14 | 0.375 | 4.67 | 4501 |
| full+640-15 | 77.89% | 6/14 | 0.417 | 5.67 | 9483 |
| full+640-25 | 77.89% | 6/14 | 0.417 | 5.67 | 9276 |
| full+640-35 | 77.89% | 6/14 | 0.375 | 6.33 | 7019 |
| adaptive | 76.84% | 6/14 | 0.333 | 2.63 | 2983 |
| full+1024-25 | 77.89% | 6/14 | 0.292 | 1.92 | 5233 |
| 1280+1600-nms45 | 80.00% | 6/14 | 0.375 | 2.00 | 6773 |

The .45 merge ablation did not improve the 1280+1600 counts, so .55 stayed fixed. Full+1024 tiles matched full+640's development recall with 7 versus 10 false positives and 1.92 versus 5.67 logical calls/image. It advanced to held-out evaluation. No policy was changed using holdout or composite outcomes. [Frozen arm selection](phase2/selection.json)

The low-confidence diagnostic on 8 development images gave 22 TP, 0 FP and 4/11 small matches at .50. At .35 there were 25 TP, 5 FP and 4/11 small matches. On 6 controlled close crops, 1280 matched 0 targets with 6 empty results, and 640 matched 3 targets with 3 empty results. The small-floor experiment left production thresholds unchanged. [Failure audit](phase2/failure-audit.json)

## Held-out ablation

Timing below is detector-only, with separate warm-ups and two interleaved rounds on a fixed six-image prefix. Score counts cover all 64 images. Detections with the same actual prepared raster share a cache only in the accuracy pass, never in timed runs. Inference calls per image represent the logical plan without the shared research cache. Detector working-set peaks are sampled in separate processes for selected candidates. Shared-process runs are not used as curve-by-curve memory estimates.

| Strategy | TP / FP / FN | Precision | Recall | F1 | AP50 / AP75¹ | ≤20 px | >20–40 px | >40 px | FP/image | Duplicate FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| single | 386/18/188 | 95.54% | 67.25% | 78.94% | 66.92% / 43.33% | 46.98% | 78.35% | 90.82% | 0.281 | 0 (0.00%) |
| 640 | 320/13/254 | 96.10% | 55.75% | 70.56% | 55.39% / 39.27% | 22.06% | 77.32% | 93.37% | 0.203 | 0 (0.00%) |
| 640+1280 | 395/26/179 | 93.82% | 68.82% | 79.40% | 68.28% / 43.18% | 46.98% | 82.47% | 93.37% | 0.406 | 0 (0.00%) |
| 1600 | 410/18/164 | 95.79% | 71.43% | 81.84% | 70.92% / 44.76% | 52.67% | 81.44% | 93.37% | 0.281 | 0 (0.00%) |
| 1280+1600 | 418/28/156 | 93.72% | 72.82% | 81.96% | 72.26% / 45.40% | 55.52% | 81.44% | 93.37% | 0.438 | 0 (0.00%) |
| tile640-25 | 391/26/183 | 93.76% | 68.12% | 78.91% | 67.53% / 43.64% | 48.04% | 78.35% | 91.84% | 0.406 | 1 (0.24%) |
| full+640-15 | 391/26/183 | 93.76% | 68.12% | 78.91% | 67.56% / 43.04% | 48.04% | 78.35% | 91.84% | 0.406 | 0 (0.00%) |
| full+640-25 | 391/26/183 | 93.76% | 68.12% | 78.91% | 67.56% / 43.05% | 48.04% | 78.35% | 91.84% | 0.406 | 0 (0.00%) |
| full+640-35 | 391/26/183 | 93.76% | 68.12% | 78.91% | 67.57% / 43.22% | 48.04% | 78.35% | 91.84% | 0.406 | 0 (0.00%) |
| full+1024-25 | 386/20/188 | 95.07% | 67.25% | 78.78% | 66.90% / 43.34% | 46.98% | 78.35% | 90.82% | 0.312 | 0 (0.00%) |
| adaptive | 411/26/163 | 94.05% | 71.60% | 81.31% | 70.98% / 44.61% | 54.80% | 81.44% | 90.82% | 0.406 | 0 (0.00%) |

¹ Truncated operational AP with retained scores ≥.50.

| Strategy | Calls total / mean | Mean ms | p50 ms | p95 ms | Isolated peak MiB | Cross-pass removals | Budget fallbacks |
|---|---:|---:|---:|---:|---:|---:|---:|
| single | 64 / 1.00 | 517.39 | 485.84 | 775.59 | 502.7 | 0 | 0 |
| 640 | 64 / 1.00 | 194.33 | 193.66 | 296.32 | — | 0 | 0 |
| 640+1280 | 128 / 2.00 | 720.18 | 697.86 | 1005.07 | 504.6 | 316 | 0 |
| 1600 | 64 / 1.00 | 1112.20 | 1127.07 | 1609.32 | — | 0 | 0 |
| 1280+1600 | 128 / 2.00 | 1665.25 | 1742.03 | 2286.62 | 887.0 | 386 | 0 |
| tile640-25 | 244 / 3.81 | 992.46 | 1058.16 | 1543.29 | 276.1 | 418 | 0 |
| full+640-15 | 306 / 4.78 | 1531.29 | 1590.43 | 2391.63 | — | 820 | 0 |
| full+640-25 | 308 / 4.81 | 1534.70 | 1554.18 | 2329.04 | 500.2 | 822 | 0 |
| full+640-35 | 320 / 5.00 | 1547.61 | 1629.63 | 2335.97 | — | 834 | 0 |
| full+1024-25 | 80 / 1.25 | 750.93 | 526.77 | 2075.21 | 518.1 | 29 | 0 |
| adaptive | 112 / 1.75 | 1020.30 | 614.29 | 2326.41 | 584.0 | 213 | 0 |

The strongest small-face result was **1280+1600**, 156/281 (55.52%) versus 132/281 (46.98%) for single. Its paired 95% image-bootstrap gain interval was 4.48 to 14.78 percentage points. Each isolated run reported one unique ORT session for its resolved shapes. A dash indicates isolated memory was not measured.

Baseline diagnostic stratum matches/annotations: small 132/281, crowd20 138/273, closeup40pct 0/4, occluded 66/175, border2px 8/17, aspect_ge_1_8 100/228, tile_seam_640_25 59/73. Seam comparison: single 59/73, tile640-25 60/73, full+640-25 60/73, full+1024-25 59/73, adaptive 61/73. The strata overlap and may include the same border faces. Seam geometry uses the fixed 640/.25 grid. The controlled large-face fixture demonstrates that two fragments can survive tiles-only NMS when their IoU stays below .55, and the higher-scoring full pass can recover the complete box and its own landmarks.

## Downstream recognition

The direct application pipeline includes the existing decode/color conversion, SCRFD pass, AdaFace alignment/embedding, exact similarity, threshold and margin gates, duplicate resolution, annotation, JPEG/base64, original-byte hash and JSON construction. Multipart and HTTP transport are excluded. The genuine photo from the timing study has no usable consent-and-truth pairing for this evaluation. Misses, extra detections, wrong known labels, accepted unknowns and alignment/embedding failures use separate counts.

| Strategy | TP / FP / FN | Known correct / 50 | Unknown rejected / 50 | Unknown false accepts | Wrong known | Known unassigned | Duplicate FP / accepted extras | Align / embed errors | Calls | Mean / p50 / p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| single | 98/4/2 | 46 | 46 | 2 | 0 | 4 | 0 / 0 | 0 / 0 | 10 | 955.69 / 965.45 / 1193.60 |
| 640+1280 | 98/4/2 | 46 | 46 | 2 | 0 | 4 | 0 / 0 | 0 / 0 | 20 | 1061.21 / 1069.56 / 1304.48 |
| 1280+1600 | 100/5/0 | 45 | 48 | 2 | 0 | 5 | 0 / 1 | 0 / 0 | 20 | 1637.41 / 1683.27 / 1792.77 |
| tile640-25 | 98/6/2 | 45 | 46 | 2 | 0 | 5 | 0 / 1 | 0 / 0 | 26 | 1156.56 / 1136.78 / 1588.43 |
| full+640-25 | 98/6/2 | 45 | 46 | 2 | 0 | 5 | 0 / 0 | 0 / 0 | 36 | 1562.54 / 1612.83 / 2238.72 |
| full+1024-25 | 98/4/2 | 45 | 46 | 2 | 0 | 5 | 0 / 0 | 0 / 0 | 26 | 1619.50 / 1709.88 / 2338.19 |
| adaptive | 100/5/0 | 46 | 48 | 2 | 0 | 4 | 0 / 1 | 0 / 0 | 16 | 1353.04 / 1437.29 / 1708.55 |

All configurations shared one gallery, AdaFace session and CPU process. Shared peak was 596.8 MiB. Per-strategy isolated peaks above are detector-only. End-to-end rates use all 50 known and 50 unknown ground truths. Person-level false acceptance excludes predictions on extra boxes, which are counted separately.

## Promotion, limitations and acceptance

**Selected production strategy: `single`.** No candidate passed every predeclared gate. Adaptive recovered 22 of the fixed 1280+1600 arm’s 24 extra small-face matches, while averaging 1.75 versus 2.00 calls. It passed the recognition, memory and complete-composite p95 gates, but its WIDER FACE detector p95 was 2,326.41 ms against a 1,163.39 ms limit. Fixed 1280+1600 also exceeded the detector and complete-pipeline p95 limits, the false-positive budget by one detection and the isolated-memory allowance by about 128 MiB. The isolated 1600 pass gave the same total false positives as single and 16 extra small matches, with an interval touching zero and a detector p95 outside the gate. Full plus 640 tiles gave identical aggregate counts at 15%, 25% and 35% overlap. Tiling alone retained its +3 small-face matches with fewer calls than full plus tiles. The optional settings remain available for image research. [Gate-by-gate results](phase2/promotion.json)

**Phase 2 status.** Implemented and verified: single baseline replay, optional multi-scale/tiled/adaptive paths, held-out ablation, composite comparison, artifact generation and pinned suites (**139 Python passes, 4 existing skips; 14 JavaScript passes**). Incompletely evaluated: isolated memory and composite metrics for secondary arms, and separate genuine consented group performance. Untested: 1920, full official WIDER FACE difficulty evaluation and broader hardware/generalization. No video or tracking work began.

Latency blocks were run on Intel Core i5-1155G7 (4 physical/8 logical), Windows 11, Python 3.11.9, OpenCV 4.10.0, InsightFace 2.1 and ORT 1.32.0 CPU. The baseline and ablation artifacts record the full hardware/version snapshots, checkpoint SHA-256 and working-tree status. Independent memory checks include process import/warm-up/arena overhead. Detector p95 uses 12 requests on just six unique inputs per split. Host occupancy, power/clock state, and sample composition limit subtle latency and memory comparisons. The known/unknown composite counts measure the tested sheets only. Faster media transport or general-purpose identity accuracy was not tested.

## Reproduction and artifacts

Run from the repository root in the pinned FaceFind environment with local authorized assets and use new output locations. Keep annotated development examples private.

~~~powershell
python -m scripts.evaluation.benchmark_phase2_baseline --output phase2-local-baseline.json
python -m scripts.evaluation.benchmark_phase2_detection --split development --output phase2-local-development.json
python -m scripts.evaluation.benchmark_phase2_detection --split holdout --output phase2-local-holdout.json
python -m scripts.evaluation.benchmark_phase2_groups --output phase2-local-groups.json
python -m scripts.evaluation.benchmark_phase2_audit --output phase2-local-audit.json
python -m scripts.evaluation.benchmark_phase2_audit --memory single --output phase2-local-memory-single.json
python -m pytest -p no:cacheprovider -q tests scripts/evaluation -rs
node --experimental-default-type=module --test tests/test_desktop_frontend.mjs tests/test_evaluation_studio.mjs
~~~

Set `FACEFIND_SCRFD_STRATEGY` before starting a fresh local worker to opt into group detection changes. [Startup settings](../../ARCHITECTURE.md#experimental-scrfd-detection-strategies). Render the sanitized SVGs using a separate Matplotlib environment and `python docs/research/render_phase2.py --output-dir docs/research/phase2/figures`. Plot sources are the existing aggregate files, and the plotter needs no images. [Frozen baseline](phase2-baseline.json) · [Development](phase2/development.json) · [Holdout](phase2/holdout.json) · [Group recognition](phase2/groups.json) · [Gate results](phase2/promotion.json) · [Figures](phase2/figures)
