# Phase 3 — offline video processing and anonymous object tracking

## Research questions

Can motion prediction retain temporary object IDs through crossings and occlusion better than IoU alone? Does optimal geometric assignment help on the same detections? Can skipping detector calls preserve useful continuity at lower cost? Does retaining low-confidence boxes help when a detection is partial?

The selected offline default is **greedy IoU at detection interval 1**, with IoU ≥ 0.20, two confirmation hits and a 0.40-second expiry. This is a research CLI default. The existing image application retains single-pass SCRFD, opt-in advanced detection, the original FP32 weights, an AdaFace batch cap of 1 and automatic ONNX Runtime threading. Phase 1 and Phase 2 metrics and artifacts remain historical records.

## Video pipeline and integration

| Stage | Implementation |
| --- | --- |
| Local input | `video_tracking/video.py`, `VideoReader` validates a local file and signature, opens one OpenCV capture, reads one image at a time and releases native resources on exit or exception. |
| Frame clock | Each decoded frame exposes its source index and relative seconds. Use increasing `CAP_PROP_POS_MSEC` when usable, otherwise advance by the source FPS or the configured fallback. The frame index still advances for malformed decoded slots. |
| Preprocessing and detector | `video_tracking/detector.py` defines `Detector`. `GreenComponents` converts BGR to HSV and thresholds a color mask before connected components. `JsonlDetections` streams one indexed row at a time and preserves supplied scores and ordering. |
| Schedule and tracking | `video_tracking/runner.py` invokes the same detector instance on index multiples of the interval and feeds every decoded frame time into a fresh `Tracker` for the run. `None` denotes an unscheduled frame. An empty list denotes a scheduled frame with no observations. |
| Analytics | `process_video` reports counts, stop reason, clock sources and exclusive spans. It can pass per-frame data to a caller without retaining the whole stream. |
| Optional output | `video_tracking/video.py` writes a new MJPG AVI at nominal FPS. Draws generic boxes, temporary IDs, observed/predicted status, frame numbers and run counters. |
| Entry points | `python -m video_tracking` runs a local file. `scripts.evaluation.benchmark_phase3` generates and tests the controlled corpus. Neither imports the FaceFind image service or identity stack. |

Defaults cap a run at 10,000 frames, 300 seconds, a 4,096-pixel edge, 8,388,608 pixels per frame, four consecutive malformed decoded frames and 128 live tracks. Validate declared dimensions where available and check actual decoded dimensions. With a declared frame count, OpenCV returning false before that count yields an early decode stop. With missing or inaccurate metadata the backend can make corruption indistinguishable from EOF. Supported signatures cover AVI, ISO BMFF MP4/MOV, Matroska and WebM. The end-to-end benchmark covers MJPG AVI. The writer uses nominal FPS and therefore does not reproduce variable presentation timestamps. Memory grows with one frame's dimensions and capped association state. The evaluator can store bounded procedural sequences for scoring.

## Anonymous association and track lifecycle

`video_tracking/association.py` computes pairwise XYXY intersection over union. Greedy consumes valid pairs in decreasing IoU order, with track and detection order breaking ties. Hungarian uses SciPy linear sum assignment. Each row can choose a dummy unmatched option. Invalid edges carry positive cost, dummies have zero cost, and valid edges have cost `-(1 + min(number of tracks, number of detections)) - IoU`. This first maximizes eligible match count and then aggregate IoU. A fixture verifies that greedy can block two feasible Hungarian matches. It did not do so in a way that changed aggregate quality on this cohort.

In `video_tracking/tracker.py`, high-confidence unmatched observations can create tentative tracks. Repeated hits confirm a track. A tentative track that misses on a scheduled measurement is dropped; a confirmed track on a miss can become temporarily lost and may recover within the configured age. Expiry uses elapsed seconds since the last observation. Removal releases the state. Temporary integer IDs start afresh in each run. Skips and missed measurements produce explicitly marked predictions when the tracker emits a box. IoU trackers predict the last box. The frame-wise control emits a fresh ID for every high-confidence detection and serves as a detector-only continuity control.

## Kalman filter and SORT-style tracker

`BoxMotion` uses `x = [cx, cy, w, h, vx, vy, vw, vh]` and measurement `z = [cx, cy, w, h]` in pixels. With elapsed seconds `dt` and four-dimensional identity `I`:

~~~text
F(dt) = [[I, dt I], [0, I]]
H     = [I, 0]
G(dt) = [[dt² I / 2], [dt I]]
Q(dt) = sigma² G(dt) G(dt)ᵀ
R     = 9 I
P0    = diag(9, 9, 9, 9, 10000, 10000, 10000, 10000)
x⁻    = F x
P⁻    = F P Fᵀ + Q
K     = P⁻ Hᵀ (H P⁻ Hᵀ + R)⁻¹
x     = x⁻ + K (z - H x⁻)
P     = (I - K H) P⁻ (I - K H)ᵀ + K R Kᵀ
~~~

Use zero initial velocity and independent equal acceleration noise (`sigma = 65` by default); the measurement variance corresponds to a three-pixel standard deviation. Compute gain with a linear solve, symmetrize the Joseph covariance update and keep widths and heights positive. For a missing measurement use only the predict step. The runner uses the frame clock for `dt` and attaches a center-position uncertainty `sqrt(Pcx,cx + Pcy,cy)` to motion results. Hungarian IoU gates predicted boxes, with no appearance term. Observation-backed output is the corrected estimate and carries observed provenance. This uses the SORT predict-and-assign principle with an explicit width/height state and time-dependent matrices. [SORT paper](https://arxiv.org/abs/1602.00763)

## ByteTrack methodology and availability

The local `two_stage` arm first associates observations with score ≥ 0.65 against tracks. It then offers boxes scored from 0.25 to below 0.65 only to unmatched previously confirmed tracks. Low scores do not create tracks. Base arms consume the same ordered boxes and scores and ignore the low band by design. The fixture uses genuinely low-confidence inputs, and the video detector emits 0.45 for dim or small components and 0.90 for sufficiently bright and large components. Thresholding away the lower band in a future detector would remove the evidence that this comparison tests.

The upstream ByteTrack license is MIT. Its reference integration was outside the pinned environment because PyTorch, YOLOX and LAP were unavailable. No upstream modules were copied or installed. Full ByteTrack, including its reference confidence fusion and tracking lifecycle, remains untested. The table identifies the local arm separately. [ByteTrack paper](https://arxiv.org/abs/2110.06864), [upstream tracker](https://github.com/FoundationVision/ByteTrack/blob/main/yolox/tracker/byte_tracker.py), [upstream license](https://github.com/FoundationVision/ByteTrack/blob/main/LICENSE)

## Data, licensing and development protocol

Use two parallel modalities: deterministic bounding-box streams with known truth and real MJPG encode/decode of the same scene family. Images contain procedural rectangles only. The video detector uses pixels and receives no truth. Simulated faults include localization jitter, missed and false detections, partial or complete occlusion, and abrupt camera-relative motion. Ground truth remains amodal during occlusion. Development uses seeds 101–102 and held-out uses 301–303, each covering linear motion, acceleration, crossings, short and long occlusion, clutter/jitter, entry/exit and camera motion. Development contains 16 sequences per modality. Held-out contains 24 sequences and 2,160 frames per modality. The video clips are 360×216, 90 frames each, nominally 25 FPS. The camera fixture includes varying time steps while the encoded video modality uses decoder-reported times.

No compatible local generic neural checkpoint or licensed genuine generic tracking footage was found. Available model checkpoints and project demo footage are outside these experiments. There were no external media or weight downloads, new dependencies or model derivations. Generated media and raw detection caches live under an ignored directory. Clip and detector-cache SHA-256 hashes anchor replay, and `selection.json` records the manifest digest.

Freeze a small development grid at IoU 0.20 or 0.30 and expiry 0.40 or 0.60 seconds, with two hits. Compare trackers by mean development IDF1 across modalities using mean MOTA for ties. Promote complexity only for an absolute IDF1 gain ≥0.02 over the simpler method and MOTA loss ≤0.02, then assess held-out transfer. An interval must reduce calls, lose at most 0.03 IDF1 and 0.05 MOTA in either development modality, and add at most one mean ID switch per sequence in either modality. Fix this selection before held-out scoring. The extra SORT interval sweep was labeled and frozen separately after primary evaluation and did not participate in selection. [Frozen protocol](phase3-protocol.md), [development results](phase3/development.json), [selection](phase3/selection.json)

## Metric definitions and checks

At IoU ≥0.50, maintain valid previous-frame evaluation pairs and match the remaining boxes one-to-one. Score MOTA as `1 - (FN + FP + ID switches) / GT`, where a switch compares the current match with the object's preceding matched ID. A fragmentation occurs when a matched visible object becomes unmatched and then matched again. For IDF1, assign object and predicted trajectories one-to-one per clip using the number of overlap-qualified observations, then pool `IDTP`, `IDFP` and `IDFN` and compute `2 IDTP / (2 IDTP + IDFP + IDFN)`. Match continuity measures unchanged IDs per matched transition. Localization reports mean IoU among matches. False-positive tracks never matched truth. A recovery keeps the same ID in the five-frame windows around a labeled occlusion.

The evaluator keeps detector-only matches, misses and false positives separate from tracker errors, tracks whether a missed object had a viable detection, and counts skipped-frame misses and unmatched predictions. A viable observation alongside a miss can indicate association or lifecycle errors and requires case-level attribution. A four-frame numerical test verifies IDF1 0.50, MOTA 0.25, one switch and one fragmentation. These are local metrics following ID/CLEAR-style definitions and the stated matching policy. Official HOTA and cross-evaluator validation were unavailable, so HOTA is unreported in every row. [Identity metrics paper](https://arxiv.org/abs/1609.01775), [TrackEval](https://github.com/JonathonLuiten/TrackEval)

## Tracker ablation and synthetic video results

Quality pairs show **box fixtures / encoded video**, pooled over 24 sequences per modality. Latency, calls, throughput and process peak come from the separate timing sample of 1,080 frames per arm. Canonical ByteTrack and HOTA are unavailable. The selected schedule repeats greedy at interval 1.

| Arm | Interval | Timed calls | IDF1 | MOTA | ID switches | Fragments | Mean ms/frame | p95 ms/frame | Processing FPS | Peak MiB |
| --- | ---: | ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| Frame-wise | 1 | 1080 | 0.0129 / 0.0129 | -0.0019 / 0.0039 | 3175 / 3200 | 326 / 255 | 1.189 | 1.617 | 813.5 | 81.87 |
| Greedy IoU | 1 | 1080 | 0.8001 / 0.8083 | 0.8025 / 0.8372 | 22 / 18 | 139 / 91 | 1.247 | 1.664 | 778.3 | 82.18 |
| Hungarian IoU | 1 | 1080 | 0.8001 / 0.8083 | 0.8025 / 0.8372 | 22 / 18 | 139 / 91 | 1.362 | 1.893 | 712.3 | 82.28 |
| SORT-style | 1 | 1080 | 0.8274 / 0.8259 | 0.8075 / 0.8085 | 25 / 23 | 34 / 30 | 1.681 | 2.444 | 582.4 | 83.70 |
| High/low comparator | 1 | 1080 | 0.8354 / 0.8359 | 0.8244 / 0.8049 | 22 / 19 | 30 / 33 | 1.777 | 2.612 | 551.6 | 83.65 |
| Selected schedule | 1 | 1080 | 0.8001 / 0.8083 | 0.8025 / 0.8372 | 22 / 18 | 139 / 91 | 1.247 | 1.664 | 778.3 | 82.18 |

Development IDF1 for greedy/Hungarian was 0.8289/0.8244, SORT-style 0.8377/0.8384 and the local high/low comparator 0.8428/0.8436. Neither advanced arm met the frozen 0.02 improvement gate. On held-out video the high/low comparator gained 2.75 IDF1 percentage points over greedy while losing 3.23 MOTA points. SORT-style gained 1.76 IDF1 points and lost 2.87 MOTA points. Full precision and per-scene counters are archived. [Held-out results](phase3/holdout.json), [final timing](phase3/timing-final.json)

At interval 1, the frozen detector produced 276 misses and 150 false positives on box fixtures, and 230 misses and 116 false positives on video, using overlap-qualified detections across both score bands. Greedy produced 435/397 tracker misses and 362/260 unmatched tracker outputs, with zero never-matched tracks and matched IoU 0.7953/0.8673 (box/video). SORT-style brought misses down to 336/352, with 437/419 unmatched outputs and matched IoU 0.8693/0.8836. Tracker output can recover missed observations at the cost of extra predicted ghosts. Frame-wise IDs reset with each observation, so its near-zero MOTA reflects the metric's ID switch penalty as well as detection errors.

## Frame scheduling and quality versus throughput

Hold detections constant across tracker arms and sample the same frame indices at each interval. The table shows held-out detector calls per modality and timed calls; quality pairs show box/video. SORT is the secondary sensitivity comparison. It shows how prediction changes the cost of skipping even though its interval results do not change the selected default.

| Tracker | Interval | Calls per held-out modality / timed | IDF1 | MOTA | ID switches | Mean ms/frame | p95 ms/frame | Processing FPS | Peak MiB |
| --- | ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| Greedy | 1 | 2160 / 1080 | 0.8001 / 0.8083 | 0.8025 / 0.8372 | 22 / 18 | 1.247 | 1.664 | 778.3 | 82.18 |
| Greedy | 2 | 1080 / 540 | 0.6609 / 0.6669 | 0.6481 / 0.6773 | 47 / 41 | 0.771 | 1.417 | 1240.3 | 81.84 |
| Greedy | 3 | 720 / 360 | 0.4717 / 0.5578 | 0.3878 / 0.5159 | 80 / 62 | 0.579 | 1.410 | 1639.2 | 83.77 |
| Greedy | 5 | 432 / 216 | 0.2787 / 0.2976 | 0.0379 / 0.1097 | 96 / 97 | 0.476 | 1.375 | 1968.7 | 81.69 |
| Greedy | 10 | 216 / 108 | 0.0582 / 0.0484 | 0.0087 / 0.0031 | 0 / 0 | 0.355 | 1.256 | 2611.7 | 83.64 |
| SORT-style | 1 | 2160 / 1080 | 0.8274 / 0.8259 | 0.8075 / 0.8085 | 25 / 23 | 1.681 | 2.444 | 582.4 | 83.70 |
| SORT-style | 2 | 1080 / 540 | 0.8043 / 0.8125 | 0.7564 / 0.7767 | 32 / 26 | 1.019 | 1.994 | 951.0 | 81.50 |
| SORT-style | 3 | 720 / 360 | 0.7918 / 0.8099 | 0.7000 / 0.7414 | 30 / 25 | 0.858 | 2.135 | 1121.8 | 84.00 |
| SORT-style | 5 | 432 / 216 | 0.7735 / 0.7724 | 0.6483 / 0.6903 | 21 / 24 | 0.693 | 1.995 | 1376.2 | 84.09 |
| SORT-style | 10 | 216 / 108 | 0.1211 / 0.0726 | 0.0444 / 0.0207 | 0 / 0 | 0.522 | 1.583 | 1800.0 | 82.00 |

Greedy interval 2 halved detector calls and took video IDF1 from 0.8083 to 0.6669. SORT interval 2 kept video IDF1 at 0.8125 with MOTA at 0.7767. At interval 10, greedy video emitted 197 outputs for 4,146 ground-truth boxes and missed 4,041. Zero ID switches there reflect sparse matched tracks. Sparse observations interact with the fixed two-hit confirmation requirement and age budget. No adaptive skip policy was evaluated. [Primary schedule](phase3/holdout.json), [SORT sensitivity](phase3/motion-schedule.json)

## Crossings, occlusion and error attribution

- Box crossings produced 15 greedy fragments and zero with SORT. Both had zero switches. Encoded crossings produced 4 switches and 23 fragments with greedy, versus zero switches and 3 fragments with SORT. Encoded crossing IDF1 was 0.5894 versus 0.9323. Overlapping silhouettes can merge into one component and remove separate observations. Motion helped maintain continuity during some of these gaps.
- Across three short-occlusion clips per modality, greedy preserved the same ID on 0/3 and SORT/high-low on 3/3. All arms recovered 0/3 long occlusions per modality. The 22-frame hidden interval exceeded the expiry budget. Post-occlusion detection can still create a new anonymous track.
- Camera-motion video IDF1 fell from 0.6576 with greedy to 0.1794 with SORT. Switches rose from 8 to 20. In the box modality the same comparison was 0.5691 versus 0.1871 with switches rising from 10 to 20. Sudden shared displacement is a plausible contributor under the independent constant-velocity model. There was no separate intervention measuring its causal contribution.
- When detections exist but tracks miss, the recorded eligible-candidate and lifecycle counts help distinguish an association or confirmation gap from detector failure. Stale unmatched predictions and low measurement confidence account for different classes of observable error and remain labeled in the artifacts.

## Hardware, timing and validity

Measure on an Intel Core i5-1155G7 (4 physical, 8 logical), Windows 11 Home Single Language, 20,704,036 KiB visible RAM with 4,056,316 KiB free at sampling, Python 3.11.9, NumPy 1.26.4, SciPy 1.17.1 and OpenCV 4.10.0 reporting eight threads. Head was `d63b8999cd2497f487e527a5be7cdce5ee3652c9` with existing Phase 1/2 work in the working tree. Tracking and benchmarking ran without ONNX inference. Use four fixed clips, one excluded warm-up and three interleaved seeded repeats. Processing FPS is measured frames divided by clip wall time, including open/read completion and instrumentation. Mean/p95 frame latencies come from exclusive spans; evaluation and annotated writing are outside timed runs. Peak is the maximum process working set from an isolated worker and includes runtime imports. Greedy stage means were decode 0.3131 ms, preprocessing 0.4018 ms, detection 0.3764 ms, tracking 0.1480 ms, analytics 0.0067 ms and residual 0.0014 ms. The source is 25 FPS. The measured processing rates apply to these clips, codec, image sizes and color rule on this host.

Scenes share generator families across seeds and have few objects and only three held-out instances per scenario. The protocols support matched descriptive comparisons. No confidence interval or external validity claim is made. Representativeness, heavier detector cost, long-term tracking, imperfect metadata across codecs, camera-motion compensation and behavior at dense scales remain unverified. HOTA, canonical ByteTrack, external generic detector inference, genuine generic video evaluation and codec-specific recovery after real corruption are open.

## Tests and acceptance

Pinned Python suite: **167 passed, 4 existing skips**. JavaScript suite: **14 passed**. Phase 3 adds tests for local input and cleanup, timestamp and metadata behavior, limits, actual MJPG decoding and annotation, bounded memory, association and unmatched results, state transitions and ID scope, variable-time Kalman stability, occlusion and crossing behavior, scheduling, low-confidence behavior, a manual metric example and import isolation. Existing image regressions ran in the same suite. An end-to-end 90-frame annotated procedural crossing also completed via the CLI. Phase 3's offline research implementation and synthetic experiments are verified. External model, dataset and evaluator comparisons remain blocked. Greedy at interval 1 is retained under the frozen promotion gates.

## Reproduction

Use the pinned project Python and OpenCV environment. Run from the repository root. Choose fresh clips and output directories. The stages write exclusively and verify existing clip/cache hashes before scoring. Plot rendering requires Matplotlib in the research plotting environment.

~~~powershell
$py = '.\.venv\Scripts\python.exe'
$clips = 'data/private/evaluation/phase3_reproduction'
$results = 'data/private/evaluation/phase3_reproduction_results'
foreach ($stage in 'generate', 'development', 'holdout', 'timing', 'motion') {
    & $py -m scripts.evaluation.benchmark_phase3 --stage $stage --clips $clips --destination $results
    if ($LASTEXITCODE -ne 0) { throw "Phase 3 stage failed: $stage" }
}
& $py -m video_tracking (Join-Path $clips '301-crossing.avi') --detector green-components --tracker greedy --interval 1 --annotated (Join-Path $clips 'reproduction-annotated.avi')
& $py docs/research/render_phase3.py --source-dir $results --output-dir (Join-Path $results 'figures')
& $py -m pytest -p no:cacheprovider -q tests scripts/evaluation -rs
node --experimental-default-type=module --test tests/test_desktop_frontend.mjs tests/test_evaluation_studio.mjs
~~~

For replay of separately generated generic detections, pass `--detector jsonl --detections detections.jsonl`. Each line contains a strictly increasing zero-based `frame_index` and a `detections` array of objects with `box` (four XYXY numbers) and `score`. Use an empty array for a scheduled frame with no detections.

## Artifacts and plots

- [Fixture hashes and frame metadata](phase3/fixture-manifest.json), [development grid](phase3/development.json), [frozen selection](phase3/selection.json), [held-out scores and primary schedules](phase3/holdout.json), [additional SORT schedule](phase3/motion-schedule.json).
- [Initial timing](phase3/timing.json), [final runtime sample](phase3/timing-final.json).
- [IDF1 by tracker](phase3/figures/idf1-by-tracker.svg), [switches by tracker](phase3/figures/id-switches.svg), [quality versus FPS](phase3/figures/quality-throughput.svg), [interval versus calls](phase3/figures/interval-calls.svg), [interval versus quality](phase3/figures/interval-quality.svg), [processing latency breakdown](phase3/figures/latency-breakdown.svg), [procedural trajectories](phase3/figures/synthetic-trajectories.svg).
