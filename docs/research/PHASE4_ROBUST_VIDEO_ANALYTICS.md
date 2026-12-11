# Phase 4 · Robust video analytics and temporal consistency

**Decision.** Keep greedy IoU and detection interval 1 as the CLI defaults. Phase 4 verifies the new offline components, replays the Phase 3 failure and measures direct CPU inference on recorded vehicles. The annotated pilot is too small to validate a new default. Track IDs are anonymous integers scoped to a single run. The video package is separate from the FaceFind image API and identity gallery.

## Research questions and cohort design

Can a licensed compact neural detector supply usable boxes, low-band confidences and category evidence on CPU? How does canonical ByteTrack compare at matched inputs? When does background compensation improve SORT, and when does a visually plausible transform follow the wrong motion? Can bounded temporal evidence improve class accuracy and stability together? What does frame skipping trade against measured end-to-end cost?

Phase 3 used synthetic box streams and encoded MJPG procedural clips. There was no direct neural throughput, generic class evidence, independent camera estimator, official evaluator or genuine benchmark. Its high/low cascade was a local comparator. Historical artifacts and configurations were preserved. [Phase 3 report](PHASE3_VIDEO_TRACKING.md)

| Evidence | Development | Held-out use |
| --- | --- | --- |
| Synthetic boxes and encoded procedural video | Phase 3 seeds 101–102 | Seeds 301–303, 24 clips and 2,160 frames per modality. Trackers receive matched cached detections |
| Controlled camera rasters and synthetic class scores | Phase 4 seeds 410–411 | Seeds 810–812. Separate motion intervention and category experiments |
| Genuine video | East Coast railway excerpt, execution smoke | Munich rush-hour excerpt, direct neural timing and independent sparse foreground annotation scored with cached detections |

Phase 3 replay uses its historical configurations. Motion quality gates were frozen in code. Temporal parameters were selected on synthetic development only. The recorded detector, allowlist, thresholds, excerpts and promotion gates were set separately from the held-out scores. Machine-readable artifacts contain digests of recordings, checkpoint, derived clips and caches. [Protocol](phase4-protocol.md)

## Neural detector integration and licensing

OpenCV Zoo publishes the NanoDet-Plus m 1.5x 416 FP32 export, object_detection_nanodet_2022nov.onnx, at Hugging Face revision 5bfd47077350a726ad440dd7bd1e1e35e8ebcfb2. Expected and acquired size was 3,800,954 bytes, SHA-256 4b82da9944b88577175ee23a459dce2e26e6e4be573def65b1055dc2d9720186. The publisher explicitly licenses all files under Apache 2.0, including the checkpoint. The Zoo demo and original NanoDet implementation each have Apache 2.0 code licensing. The local model inventory contained no compatible generic checkpoint. We acquired the exact published file into the ignored evaluation directory. The adapter uses existing NumPy 1.26.4 and OpenCV-contrib 4.10.0.84, with no extra model runtime, training, quantization or checkpoint conversion. [Model and weight license](https://huggingface.co/opencv/object_detection_nanodet), [checkpoint pointer](https://huggingface.co/opencv/object_detection_nanodet/blob/main/object_detection_nanodet_2022nov.onnx), [Zoo implementation](https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_nanodet), [NanoDet implementation license](https://github.com/RangiLyu/nanodet/blob/main/LICENSE)

One OpenCV DNN CPU session is reused per detector. Letterbox uint8 BGR to 416×416 and normalize using the model's BGR mean and standard deviation. Feed contiguous FP32 NCHW. The exact graph emits classification and regression heads at strides 8, 16 and 32. Decode four 8-bin softmax expectations as distances from stride anchors. Undo padding and rounded rescale, clip to the source raster and use class-agnostic NMS at .60 to avoid duplicate tracks from category changes. The highest allowed sigmoid score is detection confidence and each accepted observation retains its allowed category vector. The default allowlist covers eight COCO transport categories. Custom non-person COCO object classes are supported. Projecting scores onto an allowlist can admit secondary category evidence for background objects. Scores are uncalibrated.

The recorded floor was .10 and the tracker high threshold .35. The rush clip retained 1,073 high and 9,167 low detections, hitting the 128-box cap on all frames. The railway clip retained 83 high and 742 low. Cap truncation can lose candidates at the bottom of the low band. Initialization, preprocessing, synchronous inference and postprocessing are timed separately.

## Canonical ByteTrack

The optional adapter calls the actual FoundationVision update, Kalman and lifecycle code at commit d1bf0191adff59bc8fcfeaa0b33d3d1642552a99, MIT. The preparation script extracts four tracker modules and preserves the license. It uses existing NumPy, SciPy and OpenCV plus pinned optional LAP 0.5.12. The cython-bbox 0.1.5 build needed unavailable Microsoft Visual C++ 14.0+. The local build uses an inclusive-pixel NumPy IoU shim, compatible NumPy type names and relative imports, and removes unused PyTorch imports on the five-column path. The native extension was unavailable for compiled parity testing. [Upstream source and license](https://github.com/FoundationVision/ByteTrack/tree/d1bf0191adff59bc8fcfeaa0b33d3d1642552a99), [LAP wheel](https://pypi.org/project/lap/0.5.12/)

Input is NumPy source-frame XYXY and confidence with unit resize scale. The first stage matches high observations to predicted active and lost tracks with score-fused IoU and LAP cost limit .8. The second uses IoU cost limit .5 on unmatched active tracks and observations strictly between .10 and the high threshold. Low-confidence evidence cannot create tracks. A .24 observation keeps an established track in the integration fixture. Birth requires high threshold plus .10. First-frame births emit immediately, and later births need a second high observation. Lost tracks expire according to frame rate and buffer. The adapter remaps upstream IDs to the session, bounds removal bookkeeping and emits observation-backed tracks. Local predictions, camera warps and category evidence are unavailable on the upstream adapter path.

## Camera-motion mathematics

Extract up to 900 ORB features outside observed boxes and a six-pixel margin. On skipped frames use previous output boxes as an approximate mask. Use a .75 descriptor ratio test and mutual Hamming match. Estimate the inter-frame source-to-current similarity transform with partial affine RANSAC at 2.5 px. Validate ≥12 matches, ≥10 inliers, ≥55% consensus, horizontal and vertical inlier span ≥25%, noncollinearity, ≤1.8 px median residual, scale .75–1.30, rotation ≤25° and center shift ≤35% of the frame diagonal. A rejected fit falls back to the uncompensated prediction. Each frame replaces the previous features, so estimation can resume after a cut.

For inter-frame transform $p'=Ap+b$, first predict the Kalman state by elapsed seconds. Then transform centers and their velocities with $A$, use componentwise $|A|$ for axis-aligned extents and extent rates, and add $b$ to the center. Propagate covariance as $P'=JPJ^T$ with $J=\operatorname{diag}(A,|A|,A,|A|)$ in center, extent, center-rate, extent-rate order. Assignment follows in the current raster. This propagates axis-aligned bounds approximately under rotation and does not model camera-fit uncertainty in the covariance.

## Official metrics and matched tracker comparison

Use official MIT TrackEval HOTA, CLEAR and Identity metric classes at commit 12c8791b303e0a0b50f753af204249e622d0281a. The loader checks the revision and confines legacy NumPy aliases to those modules. Pass contiguous clip-local GT and prediction IDs, per-frame XYXY IoU matrices and sequence counts. CLEAR and Identity use .50 IoU. Mean HOTA, DetA, AssA and LocA use the official .05 through .95 grid. Pool via each metric's official sequence combination. The source dataset adapters and ignore policies are outside this generic evaluation. [TrackEval source](https://github.com/JonathonLuiten/TrackEval/tree/12c8791b303e0a0b50f753af204249e622d0281a)

The internal Identity score pools overlaps from selected framewise matches. TrackEval Identity considers all eligible overlaps for its global matching, and CLEAR applies its own matching preferences. Numerical fixtures verify exact perfect scores and a gap with new ID. In the four-frame gap fixture both evaluators count one switch. The official CLEAR fast path reports zero fragments when the prediction frame is wholly empty, while Phase 3 counts one. Adding an unmatched false positive to the gap makes CLEAR count one fragment. [CLEAR source](https://github.com/JonathonLuiten/TrackEval/blob/12c8791b303e0a0b50f753af204249e622d0281a/trackeval/metrics/clear.py)

| Held-out encoded procedural video | Internal IDF1 | MOTA | Switches | Internal fragments | HOTA | DetA | AssA | LocA | Official fragments |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy IoU | .8083 | .8372 | 18 | 91 | .7201 | .7575 | .6851 | .8762 | 91 |
| Hungarian IoU | .8083 | .8372 | 18 | 91 | .7201 | .7575 | .6851 | .8762 | 91 |
| SORT-style | .8259 | .8085 | 23 | 30 | .7651 | .7549 | .7782 | .8874 | 30 |
| Local high/low | .8359 | .8049 | 19 | 33 | .7657 | .7555 | .7783 | .8812 | 33 |
| Canonical ByteTrack compatibility build | .8943 | .8777 | 7 | 99 | .7871 | .7987 | .7765 | .9023 | 91 |

Official IDF1, MOTA and switches agreed at displayed precision in this table. ByteTrack reduced unmatched predictions by emitting observations only, with higher internal fragmentation. Results on the parallel synthetic box sequences are separate. [Full tracking results](phase4/controlled-holdout.json), [metric plot](phase4/figures/tracker-metrics.svg)

## Camera-motion robustness

The frozen abrupt subset reproduced greedy IDF1 .6576 and SORT .1794. ByteTrack reached .8608 and three switches on the same cached detections. The detector had 528 matches and 12 misses across that subset. Greedy missed 65 GT boxes, 63 with a viable detection. SORT missed 171, 161 with a viable detection. Mean prior IoU among previously matched objects was .717 for greedy and .654 for SORT. These counts distinguish detection misses from the downstream combination of prediction, association and confirmation, without identifying a sole cause for each miss. The original background was nearly blank. ORB rejected all 267 eligible pairs, leaving the compensated SORT score at .1794.

Controlled scenes move objects independently at an average 1.55 px/frame in world coordinates. In the abrupt condition, mean image-space displacement was 4.02 px/frame. Compensation raised mean prior IoU on the continuing matched set from .856 to .954 and reduced misses with a usable detection from 39 to nine. On rotation the corresponding prior IoU moved from .670 to .883.

| Controlled held-out scenario | Greedy IDF1 | SORT IDF1 | SORT + motion IDF1 | SORT MOTA before → after | Switches before → after | Fragments before → after | Reject rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Horizontal | .9744 | .8181 | .9744 | .6452 → .9500 | 0 → 0 | 24 → 0 | 0% |
| Vertical | .9548 | .3531 | .9744 | .3643 → .9500 | 6 → 0 | 22 → 0 | 0% |
| Rotation | .9719 | .8694 | .9744 | .7452 → .9500 | 0 → 0 | 14 → 0 | 0% |
| Zoom | .9744 | .8791 | .9744 | .7643 → .9500 | 0 → 0 | 17 → 0 | 0% |
| Abrupt | .2954 | .2627 | .9744 | .3738 → .9500 | 19 → 0 | 24 → 0 | 0% |
| Low texture | .2954 | .2627 | .2627 | .3738 → .3738 | 19 → 19 | 24 → 24 | 100% |
| Dominant foreground | .2954 | .2627 | .2627 | .3738 → .3738 | 19 → 19 | 24 → 24 | 0% |
| Cut | .5128 | .5128 | .5128 | .9500 → .9500 | 0 → 0 | 0 → 0 | 1.45% |

All three cut boundaries were rejected. Track continuity can still cross a cut because rejection leaves the original age policy in control. The dominant foreground produced plausible wrong-plane fits, with 7.77 px median corner error and 25.59 px p95, and lowered prior IoU from .856 to .798. The estimator cannot reliably identify the background plane from feature consensus alone. Estimation averaged 1.29 ms per frame on the original sparse-background subset and 1.61–20.48 ms across the new controlled conditions. [Before/after plot](phase4/figures/camera-before-after.svg), [failure examples](phase4/figures/camera-failures.png)

## Temporal object categories

Store at most a fixed window of matched category vectors per active track. Off-schedule frames and motion-only outputs retain prior category evidence without updating it. Expiry releases the history. Latest uses the new vector. Majority votes over recent peaks. Bounded EMA uses normalized geometric weights proportional to $(1-\alpha)^{age}$. Confidence-weighted aggregation uses detection confidence as weight. The uncertain arm emits null if too few observations are present or the winning score fails its gate. Development selection ranked class accuracy, then lower instability. It selected majority window 9, weighted window 9, EMA window 5 with α=.20, and the uncertain variant window 5 with two observations and threshold .45. The real ablation used the development-selected weighted arm.

Frame accuracy counts uncertainty as incorrect. Track accuracy uses known-label plurality and counts all-unknown tracks as wrong. Macro F1 includes false negatives caused by uncertainty. Changes include transitions to and from unknown. Time to stable correct is the start of the first five-frame correct run. Wrong persistence measures contiguous known-wrong runs. Held-out class results are from 27 synthetic tracks of 100 frames with intermittent missing, ambiguous and systematically biased evidence.

| Synthetic held-out method | Frame accuracy | Track accuracy | Macro F1 | Label changes/s | Stable correct, s | Wrong persistence, s | Uncertain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Latest | 61.52% | 66.67% | .6151 | 7.657 | .573 | .099 | .04% |
| Majority | 74.96% | 92.59% | .7494 | 1.343 | .270 | .346 | .04% |
| EMA | 81.59% | 100% | .8161 | .778 | .204 | .431 | .04% |
| Confidence-weighted | 80.48% | 100% | .8050 | .500 | .213 | .679 | .04% |
| Uncertain | 76.52% | 100% | .8031 | .565 | .381 | .892 | 9.44% |

Every track reached a five-frame correct run during the fixture.

Every smoothing arm had longer mean wrong-label persistence than latest. EMA had the highest class accuracy on this score generator. The recorded annotation does not establish whether it improves real temporal stability. [Development grid](phase4/class-development.json), [accuracy and stability plot](phase4/figures/temporal-accuracy-stability.svg)

## Genuine video provenance and evaluation

Taurus Media Technik's *Video Codec Test rush hour 1080p25* (CC0, 14,122,530 bytes) and John Seb Barber's *Train on the East Coast main line* (CC BY 2.0, 7,785,237 bytes) are genuine recordings. The railway footage is credited to John Seb Barber under the linked license. We used original frames 25–104 and 330–409 respectively, resized to 960×540 and re-encoded to MJPG at 25 and 23.976 FPS. The rush WebM backend reported 1000 FPS despite decoded intervals of 40 ms and the source's 25 FPS description. The derived file uses 25 FPS. The videos require about 21.9 MB of download and 12.3 MB of derived clips and cached boxes. The rush excerpt shows slow, crowded and partially occluded traffic. The train excerpt shows a fast approaching object. [Rush source and rights](https://commons.wikimedia.org/wiki/File:Video_Codec_Test_rush_hour_1080p25.y4m.webm), [train attribution](https://commons.wikimedia.org/wiki/File:Train_on_the_East_Coast_main_line.webm), [train license](https://creativecommons.org/licenses/by/2.0/)

The held-out sparse annotation was drawn before inspecting detections. It covers two foreground cars, eight sampled instants and 12 visible boxes. Match with one-to-one IoU ≥.50. Interval-1 detector hit all 12 target boxes at the retained floor. Greedy and SORT each matched 11/12 with 11 correct car labels. ByteTrack matched 12/12 with no target ID changes. All other vehicles and unannotated frames are unassessed, so full MOT precision, MOTA, IDF1 and HOTA cannot be estimated from this pilot. The same targets are used for cached tracking replay, while latency comes from fresh inference. [Annotation](phase4/recorded-targets.json), [genuine cached quality](phase4/recorded-target-results.json)

KITTI Tracking is a stronger candidate with vehicle tracks, moving cameras, occlusion, truncation and official evaluation semantics. Its left-image archive is advertised as 15 GB and requires registered purpose disclosure. The data are noncommercial and share-alike. No registered authorized local archive was available. A full benchmark needs the approved archive, matching labels, ZIP extraction, space for the archive and extracted images, and disjoint labeled drives selected before development. No large dataset was acquired. [Tracking dataset](https://www.cvlibs.net/datasets/kitti/eval_tracking.php), [registration](https://www.cvlibs.net/datasets/kitti/user_login.php), [dataset license](https://www.cvlibs.net/datasets/kitti/index.php)

## Frame scheduling and accuracy versus latency

Direct inference used Windows 11 and an Intel Core i5-1155G7 with two OpenCV threads. For each configuration, run three seeded interleaved repeats. Each repeat uses a new process and network, decodes three untimed warm-up frames, then measures all 80 frames. Throughput includes decoding, loop completion and instrumentation, with setup outside the measured clip. Percentiles pool individual frame spans. Peak working set includes runtime imports and warm-up. The recorded clips run at 25 and 23.976 source FPS. With greedy at interval 1, held-out throughput was 7.90 FPS. Median session initialization was 33.71 ms. Per frame the average decode, preprocessing, inference, postprocessing and tracking times were 3.07, 5.39, 113.92, 3.80 and 0.39 ms. The railway smoke was 7.25 FPS. The experiment did not establish real-time per-frame inference.

| Rush-hour tracker | Interval | Calls / 80 | FPS | p50 ms | p95 ms | Mean inference ms / call | Mean tracker ms / frame | Peak MiB | Matched targets |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 1 | 80 | 7.90 | 114.48 | 181.15 | 113.92 | .39 | 117.18 | 11/12 |
| Greedy | 2 | 40 | 13.41 | 44.04 | 202.92 | 128.71 | .28 | 115.15 | 11/12 |
| Greedy | 3 | 27 | 23.46 | 3.52 | 135.33 | 108.34 | .17 | 116.53 | 11/12 |
| Greedy | 5 | 16 | 46.51 | 2.49 | 103.90 | 88.08 | .09 | 116.49 | 11/12 |
| Greedy | 10 | 8 | 73.72 | 2.40 | 93.66 | 101.22 | .06 | 115.13 | 11/12 |
| SORT | 1 | 80 | 5.31 | 125.17 | 447.70 | 160.81 | 6.57 | 120.34 | 11/12 |
| SORT | 2 | 40 | 15.76 | 50.90 | 148.42 | 107.78 | 2.34 | 115.48 | 11/12 |
| SORT | 3 | 27 | 15.73 | 7.30 | 305.25 | 151.31 | 3.16 | 117.10 | 11/12 |
| SORT | 5 | 16 | 36.67 | 3.99 | 137.63 | 107.99 | 1.26 | 117.94 | 11/12 |
| SORT | 10 | 8 | 81.05 | 2.88 | 97.53 | 85.95 | .72 | 115.54 | 11/12 |

The larger intervals reduce calls and improve throughput, with timing spread across repeats and configurations. Individual detector frames remain expensive. All annotated targets were sampled at multiples of ten, so for some intervals they preferentially coincide with detector frames. These partial scores are insensitive to errors between samples. Phase 3's separately reported SORT interval 3 held-out IDF1 remains .8099 with 720 versus 2,160 detector calls. [Neural timing](phase4/recorded-timing.json), [interval quality](phase4/figures/interval-quality.svg), [latency breakdown](phase4/figures/neural-latency.svg), [quality versus throughput](phase4/figures/quality-throughput.svg)

## Ablations and promotion

| Arm | Configuration and evidence | IDF1 / MOTA / HOTA | ID switches / fragments | Target matches / correct class | Processing FPS | p95 ms | Calls | Peak MiB |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| A | Phase 3 procedural Greedy, interval 1 | .8083 / .8372 / .7201 | 18 / 91 | — | 778.28 | 1.66 | 1,080 timed | 82.18 |
| B | Recorded NanoDet + Greedy | — | — | 11/12 · 11/12 | 7.90 | 181.15 | 80 | 117.18 |
| C | Recorded NanoDet + SORT | — | — | 11/12 · 11/12 | 5.31 | 447.70 | 80 | 120.34 |
| D | Recorded NanoDet + canonical ByteTrack | — | — | 12/12 · — | 6.65 | 263.11 | 80 | 118.21 |
| E | Recorded NanoDet + SORT and camera compensation | — | — | 11/12 · 11/12 | 5.94 | 257.26 | 80 | 161.51 |
| F | Recorded NanoDet + Greedy and weighted class smoothing | — | — | 11/12 · 11/12 | 6.85 | 234.64 | 80 | 118.81 |
| G | Recorded NanoDet + SORT at interval 10, fastest pilot arm | — | — | 11/12 · 11/12 | 81.05 | 97.53 | 8 | 115.54 |
| H | Recorded NanoDet + SORT, camera and weighted classes | — | — | 11/12 · 11/12 | 5.63 | 373.02 | 80 | 161.82 |

Classification accuracy in this table includes unmatched target boxes. Recorded class instability is unassessed. The standalone camera arm applied 26/79 estimates and rejected 53 as implausible or local, with 23.76 ms/frame for estimation. Dense input masks and a fixed camera make the resulting valid-fit rate a poor proxy for camera quality. Weighted aggregation cost 0.98 ms/frame when enabled alone, and 0.94 ms/frame in the combined arm. Camera and category logic were measured independently before interpreting the combined result. Their observed end-to-end wall changes include ordinary host variation, as shown by the differing inference means. Arm A pairs archived procedural runtime with the official Phase 4 replay score. [Historical timing](phase3/timing-final.json), [recorded evaluation](phase4/recorded-target-results.json), [recorded timing](phase4/recorded-timing.json)

Tracker promotion required at least .02 genuine held-out IDF1 improvement, at most .02 MOTA loss and p95 no more than 1.15× baseline. Motion required gain on genuine moving-camera material and controlled loss on stationary material. Category smoothing needed at least 20% lower instability with frame accuracy and macro F1 within .01, uncertainty at most .05 and limited extra delay. Skipping had to reduce calls and p95 while meeting quality and switch budgets. The recorded sample cannot satisfy these evidence requirements. Adaptive scheduling remains an unimplemented proposal. [Gates](phase4-protocol.md)

## Threats to validity and acceptance

The synthetic scenes use shared generator families, a small object count and sparse occlusion regimes. The recorded study has one annotated stationary camera, 12 assessed boxes of a single category and one unannotated railway clip. It cannot establish full MOT performance, genuine moving-camera gains, multiclass stability, long occlusion recovery or timing on other hardware. The detector is uncalibrated and held-out model training overlap with the recorded sources is unknown. The camera fit can accept the wrong plane and rejection does not certify a cut. ByteTrack compensation and category aggregation were not run because the pinned adapter lacks a validated warp and matched-class hook.

Phase 4 implementation and the reported offline experiments meet the scoped research acceptance criteria. Full genuine tracking validation and production promotion remain open. The complete pinned Python suite passed **185 tests with four existing skips**, including real-model, canonical ByteTrack, official metrics and image API regression checks. JavaScript passed all **14 tests**. CLI smoke checks completed with a neural annotated output and a separate ByteTrack cached detection replay.

## Reproduction

Run from the project root and use fresh output directories. Prepare the pinned source commits, retain their license notices and use the asset URLs above. The benchmark checks all three asset hashes. A Git checkout of the exact TrackEval commit is required. Regenerate the Phase 3 corpus using the historical protocol if its local replay clips are absent.

~~~powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements-local-demo.txt
& $py -m pip install lap==0.5.12 matplotlib==3.10.9
$assets = 'data/private/evaluation/phase4_assets'
New-Item -ItemType Directory -Force $assets | Out-Null
curl.exe -fL 'https://huggingface.co/opencv/object_detection_nanodet/resolve/5bfd47077350a726ad440dd7bd1e1e35e8ebcfb2/object_detection_nanodet_2022nov.onnx' -o "$assets/nanodet.onnx"
curl.exe -fL 'https://upload.wikimedia.org/wikipedia/commons/a/a3/Video_Codec_Test_rush_hour_1080p25.y4m.webm' -o "$assets/rush.webm"
curl.exe -fL 'https://upload.wikimedia.org/wikipedia/commons/7/74/Train_on_the_East_Coast_main_line.webm' -o "$assets/train.webm"
git clone --no-checkout https://github.com/FoundationVision/ByteTrack.git "$assets/ByteTrack"
git -C "$assets/ByteTrack" checkout --detach d1bf0191adff59bc8fcfeaa0b33d3d1642552a99
git clone --no-checkout https://github.com/JonathonLuiten/TrackEval.git "$assets/TrackEval"
git -C "$assets/TrackEval" checkout --detach 12c8791b303e0a0b50f753af204249e622d0281a
& $py -m scripts.evaluation.prepare_phase4_bytetrack "$assets/ByteTrack" "$assets/portable"
$env:PYTHONPATH = (Resolve-Path "$assets/portable").Path
$env:FACEFIND_PHASE4_ASSETS = (Resolve-Path $assets).Path
$results = 'data/private/evaluation/phase4_repro_results'
$clips = 'data/private/evaluation/phase4_repro_clips'
$phase3 = 'data/private/evaluation/phase3_objects_01'
New-Item -ItemType Directory $results | Out-Null
& $py -c "from pathlib import Path; from scripts.evaluation.phase4_classes import develop; from scripts.evaluation.benchmark_phase3 import write; write(Path('$results/class-development.json'), develop())"
& $py -m scripts.evaluation.benchmark_phase4 $phase3 docs/research/phase3/selection.json "$results/class-development.json" "$assets/TrackEval" "$results/controlled-holdout.json"
& $py -m scripts.evaluation.benchmark_phase4_neural $assets $clips "$results/recorded-timing.json" "$results/class-development.json"
& $py -m scripts.evaluation.evaluate_phase4_recorded $clips docs/research/phase4/recorded-targets.json "$results/class-development.json" "$results/recorded-target-results.json"
& $py docs/research/render_phase4.py --source $results --destination "$results/figures"
& $py -m video_tracking "$clips/rush.avi" --detector nanodet --checkpoint "$assets/nanodet.onnx" --high-score .35 --tracker sort --camera-motion --temporal weighted --class-window 9 --annotated "$results/replay.avi"
& $py -m pytest -p no:cacheprovider -q tests scripts/evaluation -rs
node --experimental-default-type=module --test tests/test_desktop_frontend.mjs tests/test_evaluation_studio.mjs
~~~
