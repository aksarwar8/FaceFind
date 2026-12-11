# FaceFind project context and Phase 0 audit

## Phase 10 update

The local application, independent generic research tracks, training package and verified deployment profile are indexed in the final documentation. The evidence register ties benchmark claims to cohorts, metric definitions, measured configurations, checksums and reproduction commands. The historical Phase 0 record below retains its original scope. [Final project status](docs/portfolio/PROJECT_STATUS.md) · [Consolidated research report](docs/research/FINAL_RESEARCH_REPORT.md)

## Phase 9 update

The local API adds explicit liveness/readiness routes, privacy-scoped request events, cancellation-safe optional CPU offload and consistent upload cleanup. The inline default, model sessions and recognition rules are preserved. The bundled-only container passed loopback readiness and image-preview smoke. [Phase 9 report](docs/research/PHASE9_PRODUCTION_ENGINEERING.md)

## Phase 8 update

The independent generic training package uses frozen COCO source and mask manifests, deterministic data loading, validation-only selection, trusted local PyTorch checkpoints and ONNX CPU export. The four-class CNN and binary U-Net use independent held-out scoring. Training and inference artifacts stay outside the static application and video CLI. [Phase 8 report](docs/research/PHASE8_PYTORCH_VISION_TRAINING.md)

## Phase 7 update

Phase 7 extends the generic studies to 1,260 annotated KITTI frames across 21 sequences. The external cohort supports matched suppression, robustness, calibration and TrackEval comparisons with paired sequence-level uncertainty. The release includes a frozen source manifest, promotion gates and independent cached and fresh replay checks. [Phase 7 report and evidence](docs/research/PHASE7_ADVANCED_EVALUATION.md)

## Phase 6 update

The generic detection study audited Phase 5, froze a separate 96-image COCO cohort, and compared operating floors and four opt-in suppression methods. It also evaluated geometry-only greedy and global assignment with explicit unmatched outcomes. The higher floor sacrificed recall, and equal-floor crowding gains were below the promotion gate. The existing NanoDet path retains native hard NMS and the video CLI continues to default to greedy IoU at interval 1. [Phase 6 protocol and findings](docs/research/PHASE6_GLOBAL_ASSIGNMENT.md)

## Phase 5 update

The optional generic image-quality study uses the existing NanoDet adapter with licensed COCO object images. It evaluates source and crop statistics, logistic and small PyTorch correctness models, independent calibration, and selective risk. Held-out calibration improved, but the learned candidate missed the ranking, risk and feature-latency gates. Generic inference keeps raw confidence. The study runs apart from the image API, video CLI, and personal identity gallery. [Phase 5 protocol and findings](docs/research/PHASE5_QUALITY_CALIBRATION.md)

## Phase 4 update

The offline video tracker can reuse a licensed NanoDet CPU session, replay class-score detections, run a pinned upstream ByteTrack adapter, estimate camera movement before local motion-based association, and smooth generic categories across observed boxes. Official TrackEval results complement the Phase 3 internal metrics. Genuine recorded footage verified inference and scheduling with sparse foreground labels. The pilot was too small for promotion, so greedy IoU at interval 1 remains the CLI default. [Phase 4 report](docs/research/PHASE4_ROBUST_VIDEO_ANALYTICS.md)

## Phase 3 update

The standalone offline video tracker streams local video frames, schedules generic detections, and associates anonymous run-local boxes using greedy IoU, Hungarian IoU or Kalman motion. It accepts precomputed JSONL boxes and includes a procedural video detector for research. The frozen rule selected greedy IoU with interval 1 for this cohort. Phase 3 has its own CLI and evaluation artifacts. [Phase 3 report](docs/research/PHASE3_VIDEO_TRACKING.md)

## Phase 2 update

Phase 2 adds opt-in SCRFD multi-scale, overlapping tiled and deterministic adaptive group detection. The default remains the original single pass. Experimental passes share one dynamic CPU session and map their boxes and five landmarks into the decoded raster before cross-pass NMS. Gallery enrollment keeps its original 1280/640 retry policy. The frozen WIDER FACE replay reproduced 1,287/2,931 matches for faces ≤20 px and the complete historical 500-image counts. [Phase 2 report](docs/research/PHASE2_ADVANCED_DETECTION.md)

## Phase 1 update

Phase 1 added opt-in CPU timing and ordered, bounded AdaFace batch encoding. Real LFW-derived crops passed model execution at batch sizes 1, 2, 4, 8, 16 and 32. The process reuses an AdaFace ONNX Runtime CPU session and validates startup settings for batch limit, intra-/inter-op threads, execution mode and graph optimizations. The application default remains singleton with ORT automatic threads, sequential execution and all graph optimizations. The API, UI, detector policy and pretrained checkpoints retain their existing contracts. [Phase 1 experiments and reproduction](docs/research/PHASE1_CPU_INFERENCE.md) · [Configuration](ARCHITECTURE.md#phase-1-cpu-configuration-and-profiling)

The material below records the Phase 0 snapshot, including the original per-face execution path and tracked file inventory. The Phase 1 report records the changed implementation and the new measurements. Its benchmark spans quantify a smaller backend remainder on the new cohort and preserve the earlier 127.04 ms figure as a historical observation with unresolved attribution.

**Repository baseline** · `main` at `d63b8999cd2497f487e527a5be7cdce5ee3652c9`. Initial Git status showed no tracked modifications and two untracked archives. No applicable `AGENTS.md` was found. The documented application release is `9734b203f524670b695e85b0ea2088f4c6794517`. The inspected application code, tests, and tracked runtime pins match that release. Line references refer to the inspected checkout.

**Evidence labels.** **[Source]** means directly inspected implementation or configuration. **[Reported]** means a repository document describes a result or upstream property. **[Measured]** identifies either a check performed during this audit or a named saved experiment with aggregate evidence. **[Hypothesis]** identifies an explanation or improvement requiring measurement. Tables retain the precision of the cited reports unless otherwise stated. This audit includes no photos, private identities, biometric vectors, credentials, API keys, or checkpoint contents.

## A–C. Project, capabilities and execution flow

FaceFind was built for Industry.AI Task A, *Who Is in the Photo?* The operator selects a folder of about 50 reference pictures named for their subjects, resolves ambiguous enrollments, then submits an unseen group photograph. The application localizes faces and identifies enrolled subjects where the scores support a decision. Unenrolled or uncertain faces can remain Unknown. The bundled pipeline also exposes Possible. The browser shows an annotated JPEG, linked face rows and CSV export. Independent Evaluation Studio measures correctness when the operator supplies ground truth.

**[Source]** One Uvicorn/FastAPI process serves a vanilla HTML/CSS/JS app and same-origin JSON/multipart APIs on loopback. The worker owns model sessions, gallery vectors, thumbnails and review state. The browser owns the current preview, analysis, evaluation and exports. Gallery data is keyed by pipeline because the 128- and 512-dimensional spaces are incompatible. No database, vector index, cloud inference or frontend build is required. The current system handles still images. Video ingestion, tracking, temporal decisions, confidence calibration, configurable detector scales/tiles, batched production inference, global identity assignment and training are future work.

~~~mermaid
flowchart LR
    Ref["Named references"] --> Intake["Bound multipart, decode, orient"]
    Group["Group photo"] --> Intake
    Intake --> Detect["Detect boxes and five landmarks"]
    Detect --> Enroll["Enroll or review intended face"]
    Enroll --> Align["Align on working image and embed"]
    Detect --> Align
    Align --> Gallery["Store reference vector by pipeline"]
    Align --> Rank["Cosine rank, gate and resolve duplicates"]
    Gallery --> Rank
    Rank --> Output["Per-face JSON and annotated JPEG"]
    Output --> Studio["Freeze result and evaluate in browser"]
    Truth["Independent truth"] --> Studio
~~~

### Startup and state ownership

- **[Source]** `app.py:20` initializes the POST lock, bundle registry and gallery/pending caches in FastAPI lifespan. `face_engine/configuration.py:32` builds bundles. `initialize_pipeline` at line 55 reads the requested ID via `FACEFIND_DEFAULT_PIPELINE` and tries the alternate if construction fails. Preferred ID `scrfd_adaface` and bundled ID `yunet_sface`. If both fail, diagnostics remain available. `activate_pipeline` at line 98 restores only compatible state. An interactive switch builds the new bundle before changing active state, and successful models are reused on subsequent switches.
- **[Source]** `app.py:65` checks local Host and same Origin where supplied, serializes API POSTs, and checks optional `X-FaceFind-Pipeline` / `X-FaceFind-Gallery` preconditions under the lock. A mismatch yields 409. Normal API responses carry `Cache-Control: no-store`. The service assumes one trusted local operator. The lock and cache are process-local.
- **[Source]** `web/app.js:54` invalidates incompatible analysis when backend state changes. `syncStatus` at line 72 polls status, `operate` at line 101 coordinates requests and recovery, `choosePhoto` at line 179 requests a preview, and `runAnalysis` at line 221 submits the original file. `web/settings.js` stores the enrollment policy in browser localStorage. Unsaved evaluation clears on reload and enrollment clears on worker restart.

### Upload and geometry

- **[Source]** `api/upload_route.py:11,60` uses a custom Starlette multipart parser with a 256 KiB spool threshold, termination and cleanup checks, 128 files for gallery or one for preview/analysis, 16 KiB part headers and 2 GiB aggregate gallery limit. Single-image request allowance is the per-file cap plus 2 MiB. Declared and streamed bytes are checked. Per-file default is 100 MiB, configurable from 1–512 MiB with `FACEFIND_MAX_UPLOAD_MIB`.
- **[Source]** `api/images.py:72,78` validates actual content, caps original decode at 48 MP, rejects insufficient dimensions and aspect ratio beyond 1,280:1, and bounds the working raster to 16 MP and 8,192 px per edge. JPEG draft decoding can reduce allocation. The decoder handles EXIF orientation, alpha against white, high-bit-depth conversion and LANCZOS resizing, then returns RGB uint8. Routes convert to BGR. Core formats are JPEG, PNG, WebP, BMP and TIFF. HEIF and AVIF depend on decoder registration. Preview at `api/routes.py:617` emits a separate PNG capped at 3 MP and 2,048 px per edge. Analysis coordinates refer to the oriented working raster.

### Enrollment

- **[Source]** `api/routes.py:204` derives names from filename stems, handles duplicate case-folded names and records per-reference errors. `valid_reference_face` (`face_engine/reference_selection.py:14`) rejects invalid or nonfinite candidates. Where supported, enrollment calls `detect_reference`. One usable face is embedded, zero yields rejection, and multiple candidates may be queued.
- **[Source]** Smart (`dominant_face_selection`, `face_engine/reference_selection.py:21`) accepts the largest face only if its area is at least 5× the runner-up, confidence is at least .75 and it has the uniquely highest detector score. Always Review queues every usable multi-face input. Review uses immutable IDs and original detector indices. Pending selection, skip and automatic correction are at `api/routes.py:435,567,536`. Correcting to a different candidate replaces the embedded vector and thumbnail in place, then changes the gallery revision. Same-choice correction or skip leaves embedding revision unchanged.
- **[Source]** `normalized_embedding` and `add_embedding` (`api/routes.py:45,55`) enforce finite dimensional vectors and norm >1e-12, normalize again and append matrix rows before appending names. Thumbnail generation at line 67 caps edge at 96 px. Pending and auto-review images share a 256 MiB budget for the active pipeline. Existing working enrollment survives all-rejected replacement. Pending-only builds can preserve embeddings and add queue entries. The separate `face_engine/gallery.py:13` filesystem helper uses OpenCV imread, a narrower extension set and optional manual selector. It supports scripts rather than the production upload lifecycle.

### Group inference, scores and duplicate claims

- **[Source]** `analyze_group_photo` (`api/routes.py:636`) requires compatible nonempty gallery, decodes the upload, calls `recognize_image` (`face_engine/pipeline.py:8`), sanitizes face errors, draws results (`api/annotations.py:70`), encodes JPEG/base64 and hashes the original file for provenance. Font support is runtime-dependent. Numbered JPEG fallback preserves access to the full label in structured output.
- **[Source]** `recognize_image` detects once, then aligns, embeds and matches each candidate sequentially. Each detected face has a row, including failed embeddings. A missed detector box has no row. The detector coordinate convention is working-image `[x,y,w,h]`, ten flattened landmark coordinates and raw detector confidence.
- **[Source]** `FaceMatcher.match` (`face_engine/match.py:18`) and `AdaFaceGalleryMatcher.match` (`face_engine/research_models.py:155`) score every gallery row by clipped cosine similarity. They return the top three candidates, top-two scores and margin. One enrolled identity uses second score −1. Similarity is a ranking score and has no calibrated probability interpretation.

| Live rule | Minimum top score | Minimum margin | Output |
|---|---:|---:|---|
| SFace confirmed | .50 | .12 | `recognised` |
| SFace tentative after confirmed rule fails | .35 | .087 | `possible` |
| AdaFace confirmed | .26362 | .07940 | `recognised` |
| Both fail their applicable gates | — | — | `unknown`, assigned identity null |

Representative excerpt from `face_engine/research_models.py:164–169`.

~~~python
scores = np.clip((matrix @ query) / (norms * qnorm), -1.0, 1.0)
order = np.argsort(scores)[::-1]
first = int(order[0]); best = float(scores[first])
second = float(scores[int(order[1])]) if len(order) > 1 else -1.0
margin = best - second
accepted = best >= self.recognition_threshold and margin >= self.margin_threshold
~~~

**[Source]** Duplicate handling (`face_engine/pipeline.py:86–121`) groups confirmed and tentative claims by name and keeps the strongest score, breaking ties by earliest detection. AdaFace losers become Unknown. SFace losers retain Possible if the score clears .35, without reapplying the tentative margin, or become Unknown. Losers reference the winner via `conflict_with`. The code does not explore runner-up assignments. A higher-scoring tentative claim can beat a confirmed SFace claim with a larger margin. `face_engine/similarity.py:5` provides a separate scalar utility used by diagnostic/evaluation code, while live matching uses matrix operations.

### API and deployment reference

| Method and route | Request | Reply and behavior |
|---|---|---|
| GET `/`, `/static/…`, `/openapi.json` | Browser or HTTP client | App shell, local assets, or API schema. Hosted docs interfaces are disabled. |
| GET `/api/health` | — | Process and engine readiness, active pipeline and fallback error. Engine unavailable can coexist with HTTP 200. |
| GET `/api/status` | — | Counts, identities, gallery revision, pending and automatic items, thumbnail indices, upload policy, timing and errors. |
| GET / POST `/api/pipeline` | POST JSON `pipeline_id` | Metadata or bundle activation and gallery status. Unknown ID → 400, failed known switch → 503. |
| POST `/api/gallery` | Multipart repeated `files`, optional `reference_selection_policy` | Enrollment summary and per-reference outcomes. Unavailable engine → 503. |
| GET `/api/gallery/pending/{pending_id}` | Optional `interactive=true` | Numbered review and candidate crops/boxes/scores in interactive mode. Stale ID → 409. |
| POST `/api/gallery/select` | `pending_id`, `face_index`, optional `expected_identity` | Confirm candidate and update state. |
| POST `/api/gallery/skip` | `pending_id`, optional `expected_identity` | Drop pending item. |
| GET `/api/gallery/automatic/{revision}/{reference_id}` | Current revision and reference ID | Candidate preview for an automatic enrollment. |
| POST `/api/gallery/automatic/{reference_id}` | `revision`, `face_index` | Correct enrolled face. Changed selection advances revision. |
| GET `/api/gallery/thumbnail/{revision}/{index}` | Revision and row index | JPEG or 404. |
| POST `/api/gallery/clear` | — | Clears active bundle's gallery and review cache. |
| POST `/api/image/preview` | Multipart `file` | PNG data URL and preview dimensions. |
| POST `/api/analyze` | Multipart `file` | Analysis ID, filename and SHA-256, source geometry, working dimensions, pipeline and gallery revision/identities, rules, timing, summary, per-face rows and JPEG data URL. |

`api/routes.py:124–801` defines the API. Body validation can yield 422, malformed intake 400, resource limits 413, unsupported formats 415 and boundary failure 403. Stale state generally yields 409. Unexpected encoding/model failures are 5xx. The documented bundled start is Python 3.11 from the repository root with `FACEFIND_DEFAULT_PIPELINE=yunet_sface` and `python -m uvicorn app:app --host 127.0.0.1 --port 8000`. A first install may require package access. Runtime startup performs no automatic checkpoint download. No container, separate model server or multi-worker coordination is defined.

### Evaluation Studio

**[Source]** `web/evaluation-core.js:10,23,43,94` freezes the result and validates it against analysis ID, pipeline and gallery revision. `web/evaluation-import.js:37,96` checks canonical CSV/JSON and local demo formats. Canonical fields are image basename or SHA-256, `face_id`, `actual_identity`, optional status and XYWH box. Demo import supports group/face number/source identity and canvas metadata. Membership is derived from frozen gallery names. Raw coordinates are mapped through EXIF and scale, oriented coordinates through scale, and working coordinates directly. The cap is 2 MiB and 256 predictions/actual faces per image for IoU assignment. Hash association is stronger than basename association. Boxless/unreliable truth can use explicit manual one-to-one correspondence. Partial review suppresses full detection claims.

**[Source]** Hungarian matching uses an eligible-pair bonus above possible total IoU so it maximizes match count first, then total overlap at IoU ≥ .50. Outcome rows distinguish correct known, wrong known, known rejected, correct unknown, false acceptance, missed face, processing failure and extra detection. Possible is unassigned. End-to-end denominators include misses/failures. Conditional denominators count matched faces with valid recognition outcomes. Detection precision/recall/F1 use TP/FP/FN, and zero denominators display N/A. `web/evaluation.js` handles manual/import state, `evaluation-view.js` renders, and `evaluation-export.js` produces separate JSON, CSV and evaluated JPEG. Recognition exports remain available through `web/exports.js`. Ground truth stays in browser memory.

## Model implementation and dependency audit

Tables use NCHW unless marked NHWC, and list float32 graph interfaces. **[Measured]** ONNX metadata was read locally for the seven exports. A symbolic dimension is a graph declaration. Runtime support requires execution and an adapter that preserves batch rows.

| Model, role and file | Graph input → output | Actual use, transforms and batching |
|---|---|---|
| YuNet, lightweight anchor-free five-landmark detector. OpenCV Zoo `face_detection_yunet_2023mar.onnx` | Static `[1,3,640,640]` declaration. Twelve outputs at strides 8/16/32, `[1,A,C]` with A=6400/1600/400 and C=1 for classification/objectness, 4 for box, 10 for landmarks. | `face_engine/detector.py:15,38` calls CPU OpenCV `FaceDetectorYN` with BGR and `setInputSize` for the actual raster, then receives one 15-field row per face. The graph declaration and working OpenCV spatial API differ. Single image, no batch path. Score .50, NMS .30, top K 5,000. |
| SCRFD-10G-KPS, five-landmark detector with multi-stride heads. InsightFace `scrfd_10g_bnkps.onnx` | `[1,3,H,W]` dynamic H/W, static batch 1. At the declared reference output sizes, nine rank-2 heads with anchor counts 12,800/3,200/800 and score/box/landmark widths 1/4/10. | `StridePaddedSCRFD` at `face_engine/research_models.py:34` calls `create_scrfd_adapter` at `scripts/evaluation/compare_widerface_detectors.py:475`. Uses InsightFace CPU selection via `prepare(ctx_id=-1)`. Inspecting the local InsightFace adapter confirmed RGB swapping, mean 127.5, divisor 128. Point/box distances are decoded around stride centers, then score filtering and NMS. No multi-image batch path. |
| SFace, MobileFaceNet-family 128-D recognizer using sigmoid-constrained hypersphere training objective. OpenCV Zoo `face_recognition_sface_2021dec.onnx` | Static `[1,3,112,112] → [1,128]`. | `FaceEmbedder.get_embedding` (`face_engine/embedder.py:31`) reconstructs the YuNet 15-value detection row, runs CPU OpenCV `alignCrop` and `feature`, flattens float32 and normalizes. No ONNX Runtime session or exposed batch path. The feature and raw norm exist before unit normalization and are discarded by the live interface. |
| AdaFace IR-18, 512-D recognition export. Quality-adaptive margin at training time. Local `adaface_ir_18_webface4m_yakhyo.onnx` from third-party export. | Symbolic `[N,3,112,112] → [N,512]`. | `AdaFaceEmbedder` (`face_engine/research_models.py:104,121`) fits a five-point similarity transform with scikit-image, warps a 112×112 BGR crop, subtracts 127.5 and divides by 127.5, then calls CPU ORT. The adapter flattens output for one face and discards raw norm after checking finite norm >1e-12. **[Measured]** Two synthetic tensors gave finite `(2,512)` output and agreed with two separate calls under `rtol=1e-4, atol=1e-5`. This was a shape/parity smoke, without timing or identity accuracy claims. |
| ArcFace ResNet100, 512-D recognizer using additive angular margin. InsightFace `glintr100.onnx`, recognition comparison only. | Symbolic input batch axis in `[N,3,112,112]`, output metadata `[1,512]`. | `Encoder.embed` (`scripts/evaluation/compare_open_set_recognizers.py:72,90`) aligns to 112×112, swaps BGR to RGB and applies the 127.5 normalization on CPU ORT. Raw vector is available before `unit`, but the method returns unit vector and crop. Adapter single-face only. Mixed metadata leaves batch behavior unresolved. |
| RetinaFace MobileNet 0.25 quantized detector, AMD `retinaface_int.onnx`, comparison only. | Symbolic batch `[N,608,640,3]` NHWC. Local ORT resolved output tails to `[15960,4]`, `[15960,2]` and `[15960,10]`. | `retinaface_preprocess` and `decode_retinaface_outputs` (`scripts/evaluation/compare_widerface_detectors.py:261,335`) resize aspect-preserving, pad right/bottom, subtract BGR means 104/117/123, decode priors, clamp and apply NMS (.40 confidence/.40 NMS defaults). CPU ORT. Decoder expects batch 1, so symbolic graph metadata alone supports no adapter batch claim. Tiny-face recall is poor on the saved export comparison. |
| YOLOv8n-Face compact YOLO-family third-party `yolov8n-face.onnx`, comparison only. | Dynamic `[N,3,H,W]`. Three stride-head graph outputs with symbolic axes. Adapter expects `[1,80,H/s,W/s]` at strides 8/16/32. | `YOLOv8FaceONNXAdapter.detect` (`scripts/evaluation/yolov8n_face_smoke.py:70,96`) center-letterboxes to 640, prepares RGB /255, decodes distance distributions, sigmoid scores and five landmarks, then filters/NMS and undoes padding. CPU ORT, singleton implementation, .50/.45 score/NMS defaults. Historical comparison scores boxes and has incomplete timing. |

**[Source/Measured]** FaceFind constructs ORT sessions with the CPU provider for AdaFace, ArcFace, RetinaFace and YOLO, with no explicit `SessionOptions`, thread count, execution mode, graph optimization setting, provider profiling, or OpenCV `setNumThreads` in those paths. AdaFace inspection in ORT 1.32.0 returned CPU only, intra/inter-op settings `0/0` (automatic), sequential execution and `ORT_ENABLE_ALL`. SCRFD uses the installed InsightFace implementation. That local 2.1 adapter defaults to shape-specialized derived sessions and maintains a resolution-session pool and center cache. FaceFind itself stores one SCRFD wrapper, which does not imply one underlying ORT session or one cold cost across all image shapes. Benchmark provider defaults and installed builds need capture per run.

The deployed AdaFace alignment template and tensor convention are visible in `face_engine/research_models.py:29,121–137`.

~~~python
ALIGN_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014],
                      [56.0252, 71.7366], [41.5493, 92.3655],
                      [70.7299, 92.2041]], dtype=np.float32)
# Aligned BGR crop is 112 × 112. The blob has shape [1,3,112,112].
blob = cv2.dnn.blobFromImage(
    aligned, 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=False
)
~~~

### Stack and configuration

- **[Source]** Base pins in `requirements.txt` are NumPy 1.26.4, opencv-contrib-python 4.10.0.84, Pillow 13.0.0, FastAPI 0.165.0, Starlette 1.10.0, Pydantic 2.11.4, Uvicorn 0.34.0, python-multipart 0.0.34 and pytest 8.3.5. JavaScript uses ES modules and Node's native test runner. Base Python runtime is 3.11.
- **[Source/Reported]** `requirements-research.txt` adds ONNX Runtime 1.32.0, scikit-image 0.26.0, ONNX 1.23.2, ml_dtypes 0.5.4, SciPy 1.17.1, requests 2.34.2 and tqdm 4.70.1. `requirements-local-demo.txt` includes both sets. The installation documentation uses a separate no-deps InsightFace 2.1 install to keep OpenCV contrib as the single `cv2` distribution. Optional codec plugins are detected at runtime. `check_environment.py` is a lightweight environment checker, and `scripts/download_models.py` is an explicit bundled-model utility, separate from startup.
- **[Reported]** Matplotlib 3.10.7 and NumPy 1.26.4 are the research figure generator's recorded environment. Archify 3.3.0 generated the architecture viewer. PowerShell builds presentation artifacts. No PyTorch dependency, training scripts, JS bundler, cloud service or database is part of the runtime.

## D. Performance audit and the 127 ms question

**[Measured historical]** `final_app_performance_20261124_01` used a real Uvicorn loopback API, one unannotated group photo, 52 common submitted references and one first plus five warm analyses per bundle. The harness chose the largest candidate in manual review. Final gallery sizes and detected face counts differ. The run took 30.82 seconds overall. CPU SKU and memory measurement were unavailable. The historical report uses loose “ASGI API” wording. `LocalApi` (`scripts/evaluation/benchmark_facefind_app.py:52–115`) shows a Uvicorn thread and stdlib HTTP client.

| Bundle | Init ms | Enrolled / rejected / manual within enrolled | Gallery client ms | Detections / assigned | First API ms | Warm API mean / median / p95 / max ms | Warm backend mean / median / p95 / max ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| SCRFD + AdaFace | 1,971.0 | 50 / 2 / 11 | 11,105.0 | 14 / 8 | 1,283.0 | 1,257.4 / 1,222.3 / 1,340.3 / 1,343.4 | 1,151.9 / 1,159.6 / 1,226.0 / 1,239.3 |
| YuNet + SFace | 143.1 | 52 / 0 / 10 | 2,225.6 | 13 / 6 | 645.4 | 552.7 / 551.6 / 581.2 / 582.1 | 462.6 / 451.9 / 501.9 / 505.3 |

| Warm stage means, ms | Detection | Alignment | Embedding | Match | Render/encode | Unaccounted backend | API minus backend |
|---|---:|---:|---:|---:|---:|---:|---:|
| SCRFD + AdaFace | 405.1 | 15.1 | 505.4 | 3.3 | 96.1 | 127.03565998235717 | 105.48849999322556 |
| YuNet + SFace | 65.0 | 5.2 | 181.7 | 2.4 | 105.8 | 102.47077997773886 | 90.11192001053132 |

**[Measured arithmetic / Source boundary]** `docs/research/benchmark-aggregates.json` gives SCRFD + AdaFace backend mean 1151.9499999994878 ms and named-stage sum approximately 1024.91434 ms. Their same-request difference is 127.03565998235717 ms. `api/routes.py:640–736` starts that timer after multipart parsing, before image decode. It stops while constructing the result dictionary, after original-upload SHA-256, before framework JSON serialization, final file close and HTTP transfer. `face_engine/pipeline.py:31–127` measures detector, per-face alignment, embed and matching, omitting duplicate resolution and Python result assembly. `api/routes.py:674–691` already includes drawing, JPEG encoding and base64 in rendering. The saved artifact lacks request spans for decode/orientation/BGR, hashing and Python orchestration, so none can be assigned a measured share of 127 ms. Multipart parsing, lock wait and HTTP response construction belong outside that backend timer. Their shares of the separate API-minus-backend remainder are also unresolved. Historical percentiles use five warm requests and give limited tail evidence.

| Finding | Code evidence and consequence |
|---|---|
| Detection and embedding dominate this workload | Saved stage means support profiling these first. AdaFace warm embedding total is 505.4 ms for the detected group. `recognize_image` dispatches one `get_embedding` per face. SFace's measured embedding subspan times `feature` and excludes normalization. AdaFace's subspan includes blob creation, model execution and norm calculation. Direct comparisons need aligned boundaries. |
| Full-frame raster churn | `api/images.py:78` creates/resizes/orients Pillow raster and materializes an RGB array. `api/routes.py:657` allocates BGR. `api/annotations.py:70` copies for annotation and can round-trip through Pillow and BGR. Original upload is read again for SHA-256. One 16 MP three-channel uint8 raster is about 48 MB by arithmetic. Simultaneous buffers, decoder allocation, encoded JPEG and base64 can increase peak memory by an unmeasured amount. |
| Session and memory reuse | `configuration.py:98` keeps loaded bundles and per-pipeline galleries. Review retention is bounded per active build/state, but cached inactive bundles, review images, transient replacement galleries, multipart spools and specialized detector sessions affect process-wide peak. Capture both same-shape and mixed-resolution warm behavior. |
| Search is small | The current matchers recompute row norms and full sort per query, giving O(FNd + FN log N) for F faces, N gallery rows and d dimensions. `api/routes.py:55–64` performs repeated `vstack` during enrollment. Zero gallery re-embedding was measured on warm analysis. Cached normalized matrix multiplication or top-k partial selection is feasible, but the observed 2.4–3.3 ms matching stage makes indexing low priority. Preserve tie behavior if touched. |
| Async route still does synchronous CPU work | `analyze_group_photo`, `preview_image` and `upload_gallery` perform heavy synchronous decoding/model work in async handlers. POSTs are serialized and models have mutable input sizes/timing fields. The existing spool rollover regression checks I/O responsiveness only. **[Hypothesis]** CPU inference may block GET responsiveness on the event loop. Measure before threading or queue changes. |
| Performance follow-up | Use exclusive monotonic spans for POST wait, stream parsing, decode/orient, BGR conversion, detect, warp/blob, runtime execution, norm/scoring, conflict/result packing, draw/encode/base64, raw upload hash, response construction and ASGI send. Record request IDs, encoded sizes, CPU, memory, threads, versions and shape counts. Compare isolated overhead of tracing off/on, report residual explicitly, and run measurements at the same image and gallery shape with cold/warm repetitions. |

## Detection audit and measured results

**[Source]** YuNet uses aspect-preserving downscale, no upscale, caps the long edge at 1,280, and divides boxes and landmark coordinates by scale (`face_engine/detector.py:38–84`). SCRFD uses the same cap, then zero pads right/bottom to multiples of 32, preserving the origin (`face_engine/research_models.py:71–101`). It converts detector XYXY corners to clipped working-image XYWH and divides landmarks by scale without clipping them. The local InsightFace `nms` uses stable descending scores and inclusive-pixel area (`.venv/Lib/site-packages/insightface/model_zoo/scrfd.py:887`). The finding describes this installed implementation. NMS operates within one detector pass and cannot suppress a distant false positive. Both live resize implementations use a single nominal scale after integer rounding of destination dimensions. Extreme aspect ratios and one-pixel edges deserve geometry tests. YOLO's comparison adapter subtracts floating half-padding although letterbox places the image at integer left/top offsets. Odd total padding can induce a subpixel coordinate discrepancy.

**[Source]** `detect_reference` (`face_engine/research_models.py:54`) retries SCRFD only if the 1,280 pass produces zero positive-size boxes. The 640 cap uses the same .50 threshold and .40 NMS. Analyze has one 1,280 pass. If the original long edge is ≤640, applying the smaller cap need not change the content scale. There is no cross-pass merging. Existing group-photo evaluations therefore cannot measure the impact of an always-on multi-scale or tile strategy.

**[Measured historical]** WIDER FACE runs match predictions in score order to the highest-IoU remaining annotation at IoU ≥.50. TP is a match, FP is an extra box, FN is a missed annotation. Precision=TP/(TP+FP), recall=TP/(TP+FN), F1=2TP/(2TP+FP+FN). These are fixed-threshold custom metrics. The official WIDER FACE AP protocol is separate. Timings for detector comparisons include preprocessing and inference, excluding file loads and match scoring.

| Run | Images / boxes | Model | TP / FP / FN | P / R / F1 | Mean / median / p95 ms |
|---|---:|---|---:|---|---|
| Seed-42 standalone mixed | 500 / 5,615 | YuNet | 3,342 / 983 / 2,273 | .7727 / .5952 / .6724 | — |
| Single eligible annotation census | 1,118 / 1,118 | YuNet | 1,004 / 383 / 114 | .7239 / .8980 / .8016 | — |
| Two-way fixed pilot | 25 / 96 | YuNet | 73 / 13 / 23 | .8488 / .7604 / .8022 | 82.06 / 84.50 / 144.14 |
| Two-way fixed pilot | 25 / 96 | SCRFD | 73 / 5 / 23 | .9359 / .7604 / .8391 | 500.06 / 481.28 / 731.58 |
| Two-way fixed full | 500 / 5,615 | YuNet | 3,338 / 987 / 2,277 | .7718 / .5945 / .6716 | 63.60 / 57.81 / 105.13 |
| Two-way fixed full | 500 / 5,615 | SCRFD | 3,519 / 163 / 2,096 | .9557 / .6267 / .7570 | 408.10 / 369.50 / 614.28 |
| Three-way fixed | 500 / 5,615 | YuNet | 3,338 / 987 / 2,277 | .7718 / .5945 / .6716 | 99.71 / 92.65 / 171.55 |
| Three-way fixed | 500 / 5,615 | SCRFD | 3,519 / 163 / 2,096 | .9557 / .6267 / .7570 | 526.14 / 483.75 / 891.80 |
| Three-way fixed | 500 / 5,615 | RetinaFace | 1,881 / 407 / 3,734 | .8221 / .3350 / .4760 | 106.59 / 94.05 / 185.96 |
| Partial common prefix | 1,500 / 25,263 | YOLOv8n-Face | 10,623 / 245 / 14,640 | .9775 / .4205 / .5880 | unavailable |
| Partial common prefix | 1,500 / 25,263 | SCRFD | 16,212 / 748 / 9,051 | .9559 / .6417 / .7679 | unavailable |

| Original annotated height | Three-way denominator | YuNet recall | SCRFD recall | RetinaFace recall | Partial-prefix YOLO / SCRFD recall |
|---|---:|---:|---:|---:|---|
| ≤20 px | 2,931 | .3937 | .4391 | .0389 | .1366 / .4538 |
| >20–40 px | 1,331 | .7431 | .7633 | .4568 | .6403 / .8268 |
| >40 px | 1,353 | .8832 | .8987 | .8566 | .8807 / .8992 |

The standalone and fixed detector runs use different padding policies. The same 500 fixed rows had different timing between two-way and three-way runs. No causal timing attribution follows. The YOLO attempt targeted 3,226 images, preserved 1,701 YOLO and 1,709 SCRFD rows, and reported the first common 1,500. Interruption cause and comparable latency were unavailable. The failure-enriched 20-image audit (ten miss cases, ten extra-detection cases) produced 8 TP, 22 FP and 12 FN. A single eligible annotation can coexist with other visible faces, and low IoU can generate one FP and one FN for a shifted prediction. These results quantify small-face weakness in the tested cohorts.

**[Measured historical]** Original 17 reference photos: coverage rose from 14/17 to 17/17 using three retries. The three 1,280 peaks .1202/.0750/.2891 became .8938/.7598/.8102 at 640. NMS and clipping were downstream of the empty confidence set. Holding tensor size fixed while reducing content scale also recovered all three. Under strict review, 14 direct, three queued, zero rejected. Retry total/median 714.0/228.8 ms. Separate 23-image cohort yielded nine direct, nine queued, five rejected, with 11 retries recovering six and retry total/median 2,419.2/203.8 ms. The five procedural negatives were rejected. These observations establish scale sensitivity in the tested cases. The experiment did not establish a universal boundary or recalibrate the matcher.

**[Measured historical]** A wall recess scored .5330 against the true face's .8286, with overlap 0. YuNet had one face at .9138. In the original 17, Smart reduced required reviews from three to one with two correct automatic choices. Six deliberate smaller-target images yielded three auto-selections and all three chose the wrong intended person. Six group/mixed-size controls and three similar-size pairs retained all reviews. A correction changed the embedding and revision. Detector confidence and area are insufficient evidence of enrollment intent.

**[Hypothesis]** Start a detection experiment with the deployed single pass, a small number of additional scales, and overlapping fixed-size tiles. Compare full-frame pass + tiles for large faces/context and tiny-face preservation. Map each box and its landmarks with explicit scale, pad and tile offsets before cross-scale suppression. Retain the originating prediction's landmarks when suppressing duplicates, handle seam-clipped boxes and densely adjacent faces, and sweep NMS separately from detector confidence on calibration. Check score comparability across scales. Report original-image and effective detector face height, AP only with the official protocol, and fixed-threshold P/R/F1 plus recall, candidate count, seam errors, peak memory and p95. Bound tile count and candidate memory. This experiment can reuse the detector identity and wrapper without changing default inference.

## E. Recognition, calibration and benchmark reproducibility

### Cohorts, thresholds and validity

**[Source/Measured]** `evaluate_open_set.py:89,133` preflights a gallery reference using one usable face, then tries alternate photos and seeded reserve identities. V1 selected 200 but enrolled only 146. The 696 nominal known probes included identities absent from the gallery. V2 replaced 54 selections, excluded 65 candidates and restored 200 identities. Direct manifest checks found exactly 200 gallery and 200 known probe identities, 100 unknown identities, zero gallery/known symmetric difference and zero known/unknown intersection. The test manifest has 756 known and 557 unknown probes, with 578 and 442 usable under the single-face rule. The version change also changes the known cohort, so V1 is an invalid baseline for measuring an accuracy gain.

| Saved experiment | Possible margin | Known correct / evaluated | Unknown rejected / evaluated | Unknown false IDs / evaluated |
|---|---:|---:|---:|---:|
| V1 with gallery mismatch | .087 | 382/533 | 421/442 | 21/442 |
| V1 with gallery mismatch | .050 | 387/533 | 386/442 | 56/442 |
| V1 with gallery mismatch | .150 | 363/533 | 440/442 | 2/442 |
| V2 | .087 | 559/578 | 424/442 | 18/442 |
| V2 | .050 | 567/578 | 383/442 | 59/442 |
| V2 | .150 | 528/578 | 440/442 | 2/442 |

V1 had 163 known and 115 unknown failures out of 696/557 attempted. V2 had 178 known and 115 unknown failures out of 756/557 attempted. This margin sweep counts Possible as an assignment (`score_counts`, `evaluate_open_set.py:225`). Studio scores Possible as unassigned. Changing that convention changes the metric.

**[Source/Measured]** The recognition-only comparison fixes YuNet boxes and the one-face test policy. `calibration_split` (`compare_open_set_recognizers.py:115`) excludes test identities. Independent rechecks with case-folded normalized names found zero overlap between the fixed test manifest and both the recognition-only calibration identities and the 240 selected combined-calibration identities. No inference rerun was used for this check.

- Recognition-only calibration sampled 200 known and 40 unknown identities, with 147 usable known gallery references. Each model had 445 genuine calibration scores, 141 evaluated unknown max scores and 240 failed calibration probes. `choose_threshold` at line 141 evaluates midpoint and edge thresholds, maximizing mean genuine acceptance (true-reference cosine) and unknown rejection (best gallery cosine). Ties favor the higher threshold. There is no margin. This objective can accept a genuine pair even when rank 1 is wrong.
- Combined calibration (`compare_facefind_e2e.py:174,385,694–718`) preflights 200 usable known references on both bundles, then searches unique combinations from 51 top-score and 31 top-gap quantile levels. Objective is mean correct known rank-1 acceptance and unknown rejection. Ties favor higher score then margin. The 200-way calibration evaluated 700 known and 184 unknown probes per bundle. The 50-way calibration evaluated 201 known and 184 unknown per bundle. Both saved runs recorded zero calibration failures for those probes. LFW target selection uses largest box, then nearest center, then top-left (line 56), without score-to-identity feedback. This aids coverage while leaving the intended-face correspondence assumption.
- Rank-1 checks the best identity before thresholding. FPIR counts actual unknowns assigned a gallery identity. FNIR counts known probes without a correct accepted assignment. Conditional denominators use evaluated probes or matched usable faces, depending on experiment. All attempted knowns or annotated faces belong in end-to-end denominators. An unknown processing failure fails successful-rejection scoring even if it adds no false acceptance. The historical `end_to_end_rejection_rate` in the recognizer comparison is 1−FPIR and includes failed unknown probes in the implied complement. Explicit successful rejections below resolve the ambiguity.
- `verification_metrics` (`compare_open_set_recognizers.py:158`) pools genuine own-reference and impostor gallery-pair scores, groups tied scores in descending order, integrates ROC with the trapezoid rule and interpolates the crossing of false acceptance and false rejection to estimate EER. These pairs share probes/identities and are dependent. The result is a verification comparison, separate from fixed-gallery identification or official LFW pairs.
- The combined group benchmark uses confidence-ordered greedy IoU matching (`compare_facefind_e2e.py:247,558`) and records duplicate assignments before production demotion. Studio has cardinality-first Hungarian matching (`web/evaluation-core.js:43`). False detections affect detection precision. Their accepted labels are excluded from person-level FPIR. A benchmark should also report accepted extra detections as a separate false-label burden.

| Protocol | YuNet/SFace score / margin | SCRFD/AdaFace score / margin |
|---|---|---|
| Combined LFW 200-way | .427028 / .026805 | .286670 / .062926 |
| Combined group 50-way | .385532 / .066137 | .263616 / .079397 |
| Live confirmed | .50 / .12 | .26362 / .07940 |
| Live tentative | .35 / .087 | unavailable |

### Recognition-only LFW comparison

**[Measured historical]** `recognition_comparison_sface_arcface_adaface_full_20261123_01` used 200 enrolled, 100 unknown identities, and 756 known / 557 unknown attempted per model. Conditional denominator was 578 / 442. Each model had 293 failed probes. Timing is CPU embedding on the same 1,020 processed probes. Recorded environment Python 3.11.9, OpenCV 4.12.0, ORT 1.32.0.

| Encoder | Threshold | Rank-1 cond / e2e | Correct accept cond / e2e | FPIR cond / e2e | FNIR cond / e2e | EER / AUC |
|---|---:|---|---|---|---|---|
| SFace | .423053 | .9896 / .7566 | .9654 / .7381 | .0249 / .0197 | .0346 / .2619 | .0059 / .9988 |
| ArcFace | .368590 | .9983 / .7632 | .9965 / .7619 | .0000 / .0000 | .0035 / .2381 | .0017 / .9990 |
| AdaFace | .291446 | .9983 / .7632 | .9965 / .7619 | .0226 / .0180 | .0035 / .2381 | .0017 / .9989 |

| Encoder | Correct known / evaluated | Correct unknown / evaluated / attempted | False unknown accepts / evaluated | Embed mean / median / p95 ms | Checkpoint bytes |
|---|---|---|---|---|---:|
| SFace | 558/578 | 431/442 and 431/557 | 11/442 | 23.21 / 22.48 / 31.12 | 38,696,353 |
| ArcFace | 576/578 | 442/442 and 442/557 | 0/442 | 789.18 / 789.07 / 903.43 | 260,665,334 |
| AdaFace | 576/578 | 432/442 and 432/557 | 10/442 | 55.64 / 54.77 / 65.59 | 96,105,345 |

ArcFace had the fewest observed false accepts. AdaFace tied its correct known count with lower measured embedding time. The bundled SFace remained the fastest measured recognizer in this comparison. Zero observations in 442 unknowns constrain the evidence for rare-error operating points.

### Completed combined comparison and independent Studio check

**[Measured historical]** `final_end_to_end_comparison_20261124_01` completed in 487.64 s from cache creation through report creation, excluding interpreter and adapter initialization. The previous attempt was blocked and produced no usable quality/timing result. LFW evaluated 756 known and 557 unknown for each system, with zero gallery/evaluation failures. Results use the research-calibrated 200-way rules.

| System | Rank-1 | Correct accepted known | Correct unknown rejection | FPIR | FNIR | Ambiguous probes |
|---|---:|---:|---:|---:|---:|---:|
| YuNet + SFace | .9815 | .9511 | .9785 | .0215 | .0489 | 293 |
| SCRFD + AdaFace | .9868 | .9828 | .9820 | .0180 | .0172 | 266 |

The same November 24 comparison used ten controlled LFW composites with 50 known and 50 unknown instances and a 50-way gallery. Held-out probe crops excluded enrollment crops. Ground truth used transformed Haar boxes. Synthetic scale, blur, lighting and resolution varied. No matched embedding failed. Zero incorrect known labels and zero duplicate claims were reported for both systems in this cohort, alongside the measured false accepts on unknown faces.

| Bundle | TP/FP/FN | P/R/F1 | Correct known cond / e2e | Correct unknown cond / e2e | FPIR cond / e2e | FNIR cond / e2e |
|---|---|---|---|---|---|---|
| YuNet + SFace | 91/2/9 | .9785/.9100/.9430 | .7826/.7200 (36/46, 36/50) | .9333/.8400 (42/45, 42/50) | .0667/.0600 | .2174/.2800 |
| SCRFD + AdaFace | 98/4/2 | .9608/.9800/.9703 | .9000/.9000 (45/50, 45/50) | .9583/.9200 (46/48, 46/50) | .0417/.0400 | .1000/.1000 |

| Bundle | Detection mean/median/p95 ms | Recognition mean/median/p95 ms | Image mean/median/p95 ms |
|---|---|---|---|
| YuNet + SFace | 80.08/83.15/108.73 | 48.82/42.38/77.54 | 653.31/647.72/850.22 |
| SCRFD + AdaFace | 792.63/766.20/1410.66 | 75.44/68.63/112.20 | 1678.53/1640.30/2589.33 |

**[Measured historical]** The deployed SCRFD + AdaFace Studio demo enrolled 60 identities (57 direct and three confirmations) and evaluated five separate synthetic composites with approximate annotations. At IoU .50 there were 57 TP, 0 FP and 0 FN. One known face rejected, zero wrong known assignments, zero false accepts and zero processing failures. Overall 56/57 (98.25%), known 34/35 (97.14%), unknown 22/22. Per-group overall counts were Easy 9/10, Medium 12/12, Hard 15/15, All Unknown 10/10 and All Known 10/10. Overlap with the enrolled portion of the earlier 50-way calibration was four demo gallery identities, two known probes and three unknown probes. Against the full 200+40 combined calibration pool the counts were 10/7/4. These are identity intersections, with image overlap and pretraining overlap unestablished. The report's descriptive Wilson intervals were 90.7–99.7%, 85.5–99.5% and 85.1–100%, respectively. Composites and shared identities make independent-face coverage assumptions weak.

### Failure modes of the evidence

| Finding | Consequence or next verification |
|---|---|
| Fixed benchmark cohorts use LFW portraits or projected boxes, and the real group timing fixture has no verified identities. `RESEARCH.md`, `compare_facefind_e2e.py:299,558` | Whole-pipeline quality on representative genuine group photos remains unmeasured. Evaluate real consented photos across size, pose, occlusion, illumination and gallery size with audited boxes and membership. |
| No verified official LFW-pairs result. `evaluate_lfw_pairs.py:38,78,165` reads the fold format, evaluates fixed similarity thresholds per fold and records failures. | Do not label the recognition-only EER/AUC as official LFW verification. If running the official protocol, specify fold-specific training/calibration eligibility and completion/coverage. |
| Identity separation exists for named calibration/test splits, but pretraining overlap and resized/re-encoded duplicates were not established. `scripts/evaluate.py:102` hashes exact bytes. | Check normalized identities, recording sessions, near-duplicate images and source-media ancestry before splitting. Consent and provenance require separate handling. |
| Single-face conditioning, shared-reference preflight, deterministic heuristic target selection and aggregate micro-averaging induce selection bias. | Publish attempted and usable counts per stage, both micro and identity/recording-macro with cohort composition. Preflight establishes that a gallery can be built, while also selecting easier eligible references. |
| Gallery size changes top score and margin. A 50-way calibration is used with a 60-way demo. The historical balanced objective has no fixed-FPIR operating constraint. | Recalibrate/validate by size and use deployment-specific costs. Avoid threshold selection on the test partition, including choosing a promising ablation after looking at test outcomes. |
| Samples are shared across pipelines, identities repeat, derived pair scores are correlated, and per-frame video samples will be more correlated. | Compare paired outcomes with cluster resampling by identity/photo/video as appropriate. Predeclare the primary endpoint, design for low-FPIR precision and publish confidence limits and error counts. |
| The public archive carries aggregates and code. Local runners mix portable CLIs and fixed paths, environment packages differ, and some stored manifests reference local absolute paths. | Version the resolved configuration, input hashes, graph, runtime/provider, hardware, seed and code. Validate paths in a read-only preflight and require a new output directory. Prefer reproducing aggregate scoring before full model inference. |

### Evaluation and utility entry points

Paths below are relative to the project root. The tree contains their companion tests and package files.

| Entry point | Purpose, inputs and artifacts |
|---|---|
| `scripts/evaluate.py:102,258` | Identity-organized filesystem gallery plus disjoint known/unknown folders. Checks paths and byte duplicates, seeds order, writes predictions CSV and provenance manifest using the live bundled matcher semantics. |
| `scripts/evaluate_widerface.py` / `scripts/evaluation/evaluate_widerface.py:42,241` | Legacy entry/wrapper and standalone seeded WIDER FACE box evaluator with sample limit, IoU, detector settings and optional exact-annotation count. Emits aggregate/sample manifest. |
| `scripts/evaluation/evaluate_single_face.py:18` | Convenience entry for exactly one eligible annotation, default all eligible. |
| `scripts/evaluation/diagnose_widerface_errors.py:164,426` | Seeded failure-focused selection, rerun, box/score IoU diagnostics and visuals in a new output directory. |
| `scripts/evaluation/compare_widerface_detectors.py:74,156,656` | Fixed manifest validator and shared detector runner for YuNet, SCRFD and optional RetinaFace. Uses size buckets, explicit failure categories, aggregate JSON and timing. Production currently imports its SCRFD factory. |
| `scripts/evaluation/yolov8n_face_smoke.py:70,182` / `compare_yolov8n_scrfd_widerface.py:260` | Adapter smoke and matched WIDER FACE comparison harness with timing/resource sampling when available. Preserved prefix supports the partial result. |
| `scripts/evaluation/evaluate_open_set.py:133,225,252` | Seeds gallery/reserve split, validates enrollment, evaluates legacy Possible variants, produces manifest/report using temporary output and exclusive publication. |
| `scripts/evaluation/compare_open_set_recognizers.py:141,158,199` | Fixed YuNet/LFW comparison with independent calibration, frozen thresholds, per-probe rows and verification ROC/EER. |
| `scripts/evaluation/compare_facefind_e2e.py:299,385,496,558,651` | Calibrates two gallery sizes, builds controlled composites, runs paired systems and records failures, predictions, thresholds and provenance. |
| `scripts/evaluation/evaluate_lfw_pairs.py:38,165` | Fixed-threshold fold-based output, pair scores/confusion and histogram. No verified saved completed run. |
| `scripts/evaluation/benchmark_facefind_app.py:52,178` / `verify_facefind_milestone2.py:40` | Real application timing and separate milestone workflow checks. Use local fixtures and supplied checkpoints. Some runner defaults are release-specific. |
| `scripts/evaluation/common.py:8,25,60` / `widerface_common.py:42` | Count formulas, output safeguards, exclusive manifest writes and WIDER FACE annotation inputs. |
| `scripts/test_{detector,embedder,gallery,match,similarity}.py` | Developer smoke scripts. Use the regression suite under `tests/` and `scripts/evaluation/` as the stable offline test entry point. |

**[Measured/Reported]** Local exports for the seven inspected graphs, local LFW/WIDER input directories, fixed manifests, comparison reports and aggregate benchmark inputs are present. Published aggregates reproduce displayed counts and arithmetic without executing models. Detector, recognition and combined quality runs are candidates for exact cohort replay with local inputs, intact manifests and compatible runtimes. Historical latency is a workload-specific comparison and must be measured again for a hardware claim. The 1,500-image YOLO result can be rescored from preserved prediction rows, with the abandoned full run still incomplete. A browser Studio replay needs its matching composites and truth, and the historical HTTP harness needs the declared original and prepared references. An independent public clone can only reproduce the bundled workflow immediately with its pinned dependencies and weights. A new preferred end-to-end run needs the installed optional packages, local checkpoints and distinct output storage. A full detector run takes hundreds of CPU seconds in saved evidence and the completed combined run took about eight minutes. A new representative video dataset and any training evaluation would require separate data preparation, time and resource estimates. No full benchmark or training run was performed for this audit.

## F. Technical debt and reliability risks

| Priority | Finding and reference | Implication |
|---|---|---|
| High | `face_engine/research_models.py:36–49` mutates `sys.path` and imports a production detector factory from a benchmark module. `scripts/evaluation/compare_facefind_e2e.py:75` separately wraps the SCRFD path. | Runtime behavior depends on research code layout and preprocessing can drift. Extract only a proven identical adapter boundary when there is a second supported execution path, and keep existing imports/CLIs compatible. |
| High | `app.py:65` and `api/routes.py:204,617,636` couple upload parsing, synchronous inference and state-changing operations under the POST lock. | A large local workload can delay other POSTs. Long video in this path would monopolize the worker. Measure read responsiveness and model ownership before introducing offload or a bounded local job. |
| High | `requirements.txt` pins multipart-related APIs tightly. `api/upload_route.py:40–97` uses private parser fields and FastAPI/Starlette's cached form. | Installed environment drift can change upload threading and codec behavior. Keep a package/version check alongside parser, cleanup and responsiveness tests. |
| Medium | Gallery vectors, transient review rasters and model bundles live in process caches (`app.py:20`, `configuration.py:98`). No account boundaries or durable revision IDs. | Appropriate for one workstation. Peak memory spans bundles and transitions. Persistent or multi-user use requires separate design and authorization. |
| Medium | `face_engine/pipeline.py:42–121` catches all per-face exceptions and relies on mutable timing attributes. Detector-level failure can become an HTTP error. Later stages expose one coarse sanitized per-face reason. | Preserve the API response while adding internal typed outcomes and local, non-biometric stage counters if profiling or evaluation requires them. |
| Medium | Working raster rescaling, thread/session defaults, differing filename normalization and protocol-specific pairing/acceptance semantics span server and browser. | Prefer explicit geometry, provenance and protocol version fields at the boundaries. Protect exact current decisions and export schemas with frozen fixture assertions. |
| Medium | `docs/verification/MISSING-EVIDENCE.md` records missing early chat history, historic resize counts and official-pairs evidence. | The development history cannot establish the origin of every decision. Use saved observations and Git for attribution, and retain unsupported claims as evidence gaps. |

The project's architecture decision records (`ARCHITECTURE.md`) prioritize CPU/offline operation, one authority for gallery mutations, local browser assets, independent bundled fallback, separate embedding spaces, session-scoped enrollment, exact small-gallery search, reference-only retry, human enrollment review, immutable review IDs and frozen independent evaluation. Those decisions give useful compatibility boundaries for the upgrade. `AI_COLLAB.md` and `docs/ai_chats/` record the recovered collaboration history. `docs/presentation/` packages a technical walkthrough. `docs/verification/` records the task criteria, release verification, milestones and evidence gaps.

## G. Model and dataset rights

**[Reported]** `models/face/MODEL_LICENSES.md` is the project provenance and rights register. The bundled YuNet checkpoint has an MIT notice and SFace an Apache-2.0 notice. Their byte sizes are 232,589 and 38,696,353. The optional SCRFD export is 16,923,827 bytes. SCRFD and ArcFace are InsightFace exports with MIT code terms and recorded pretrained-weight restrictions to non-commercial research absent authorization. AdaFace research/third-party export code terms do not establish checkpoint redistribution rights or WebFace4M training-data rights. RetinaFace's AMD model card declares Apache-2.0, with underlying rights not independently audited. YOLO's local ONNX metadata declares AGPL-3.0, with separate export-repository licensing unresolved. The bundled and preferred checkpoint pairs total approximately 38.93 and 113.03 decimal MB, respectively. These statements describe the repository's recorded provenance and are separate from deployment clearance.

WIDER FACE, LFW, derivative crops/composites and private photographs have separate use, publication and redistribution considerations. The current workflow assumes local use. Future image/video work requires affirmative participant authorization covering enrollment, analysis, retention, evaluation and any sharing. Record consent and dataset provenance separately from runtime exports. Use recording-local anonymous track IDs, bounded retention, and local evaluation. Unknown or non-consenting subjects must never become enrollment inputs by default. Public surveillance and cross-camera identification are outside scope.

## H. Architecture evolution and feasibility

Keep the current image routes, row/status schema, matching defaults and fallback behavior as the compatibility baseline. Make configurable CPU, detection or assignment changes opt-in until compared against that baseline. Keep the first video implementation an offline, bounded clip runner using the existing face engine. Avoid a separate service or durable gallery before an observed need.

| Extension | Feasible design and experiment |
|---|---|
| A. CPU inference | Instrument stage spans and ORT operator profiling for standalone experiments. Sweep intra-/inter-op thread limits and graph execution presets alongside OpenCV/BLAS limits, using the same cohort and capturing pool reuse by shape. Compare FP32 per-face to AdaFace bounded batch, reuse crop/blob buffers only with verified ownership, and test single-face parity and peak memory. Independently compare static INT8 candidate exports with a disjoint calibration set; check operator support, latency, scores/ranks, FNIR at fixed FPIR and threshold re-calibration. A faster kernel or smaller model does not establish faster end-to-end. [ORT threading](https://onnxruntime.ai/docs/performance/tune-performance/threading.html), [ORT quantization](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html) |
| B. Advanced detection | Treat bounded multi-scale and overlapping tiles as separate opt-in configurations. Map coordinates before merging, tie-break deterministically, and test seam behavior and nearby faces. Hold the downstream embedder constant and use both WIDER FACE size strata and intended-face retention/false-positive measurements on consented photos. Preserve the reference-only fallback as the baseline. |
| C. Video processing | First build a local OpenCV decode runner for finite clips with frame index/timestamps, orientation checks, codec/seek diagnostics, configurable detection interval and cancellation. Compare per-frame detection with sparse detection + Kalman prediction and gated Hungarian association using geometry (IoU and motion). Explicit tentative, confirmed, lost and retired states handle occlusion and reappearance. Reset all state per clip. Compare ByteTrack's secondary low-score association on the same detections with separately selected thresholds and audited licensing. Current detector adapters may filter these candidate boxes before the tracker can use them. Report FPS and end-to-end processing time, IDF1/HOTA, switches, fragments, missed frames and peak memory on the same clips. [ByteTrack paper](https://arxiv.org/abs/2110.06864) |
| D. Temporal recognition | Use frame-wise recognition as the baseline. Compare majority voting among valid observations, quality-weighted pooling of unit vectors followed by normalization, and bounded score accumulation with decay. Aggregate within one track, keep Unknown available, enforce minimum evidence and use hysteresis or explicit revocation when evidence degrades. Reset identity on track retirement and measure time to correct stable ID, switches, wrong-label duration, unknown false accepted tracks, and behavior during geometry ID switches. Calibrate on disjoint recordings. |
| E. Quality-aware recognition | Extract Laplacian variance on standardized grayscale crops, effective face size, pose proxy from five landmarks, illumination stats, detector confidence and pre-normalization output norm. Keep features optional and versioned by graph/preprocessing. A five-point pose proxy has limited geometry; validate against labeled pose. Compare feature ablations and regularized logistic calibration with size/score/margin-only baselines. Predict correctness or suitable rejection explicitly, record calibration metrics and check subgroup/condition effects. Exported norm usefulness is a hypothesis even when its value can be read. |
| F. Global assignment | Test per-image one-to-one assignment using a full face×gallery score matrix plus enough independent Unknown dummy slots. Gate invalid real edges before solving, set Unknown utility explicitly and define deterministic ties. Compare against current greedy demotion on duplicate-heavy groups and ordinary controls. Secondary edges need calibrated policy because the current top-two rule governs rank 1, and the solver could force a weak alternative otherwise. Retain an exception policy for mirrors/repeated depictions if required by the task. |
| G. Advanced evaluation | Freeze named protocols and split by identity plus recording/source media. Report raw numerators/denominators, coverage and failure rates, FNIR at target FPIR chosen on calibration, paired cluster confidence limits and risk–coverage curves. Report Brier score/reliability plots for calibrated predictions and conditional and end-to-end results. Ablate detection scales, box-quality gates, temporal fusion, assignment and optimization separately before combining. Evaluate consented genuine photos and clips with an independent test set. |
| H. PyTorch research | Start with logistic calibration or frozen-backbone baselines. Fine-tune only if errors justify it and identity-labeled data, participant authorization, training rights, compute budget and comparison design are documented. Prefer identity classification with a normalized angular-margin baseline (ArcFace-style) for a supervised embedding study; test quality-adaptive margin or supervised contrastive learning as controlled alternatives. Detection training needs boxes, five landmarks and negatives across scales, and uses class/objectness, box regression and landmark losses matched to the architecture. Compare the bundled and preferred frozen inference baselines, hold out disjoint identities and clips, check export parity and profile CPU transfer. Keep PyTorch training dependencies separate from application deployment. |

## I–K. Dependency-ordered roadmap, modules and acceptance gates

All paths below are proposals. Adoption gates require preregistered workload, quality tolerances and resource budgets where the present evidence supports no numeric target. Experiment artifacts go to new run IDs, with private inputs and vectors outside distributed artifacts. Existing image behavior remains the default.

| Phase and dependencies | Proposed files or extension points | Acceptance criteria |
|---|---|---|
| 0 · Baseline audit | `FACEFIND_PROJECT_CONTEXT.md` | Commit/status, source trace, model shapes, measured baselines, reproducibility limits, tests and decision gates documented. |
| 1 · Protocols and baseline measurement (0) | `scripts/evaluation/benchmark_facefind_app.py`, `scripts/evaluation/protocols.py`, `face_engine/timing.py`, `tests/test_evaluation_protocols.py` | Reproduce saved aggregate calculations and score explicit known, unknown, misses and errors. Measure cold/warm stage spans, publish timing residual and instrumentation overhead, capture hardware, thread/runtime settings and memory. Test fresh-output behavior and unchanged API/threshold contracts. |
| 2 · CPU optimization (1) | `face_engine/research_models.py`, `face_engine/configuration.py`, `scripts/evaluation/benchmark_cpu.py` | Existing default path remains behavior-compatible. Verify batch order, dimensions, finite norms, empty/one/many inputs and agreed tolerances. Accept a changed preset only on measured latency/memory benefit at the prespecified quality tolerance. Independent INT8 parity, re-calibration and comparison precede opt-in use. |
| 3 · Detection experiments (1, preferably 2 baseline) | `face_engine/detection_geometry.py`, `scripts/evaluation/compare_detection_strategies.py`, `tests/test_detection_geometry.py` | Geometry round-trip with scale/pad/offset/rounding and seam fixtures. No duplicate inflation beyond declared bound. Publish paired strata and review workload, p95 and memory. Promote only if small-face improvement survives control cohorts and budget checks. |
| 4 · Video decoding and tracking (1; reuse accepted 2/3 settings where helpful) | `face_engine/video.py`, `face_engine/tracking.py`, `scripts/evaluation/evaluate_tracking.py`, `tests/test_video_tracking.py` | Local consented clip only, deterministic lifecycle, bounded buffers, correct timestamps, failure/cancel cases and session isolation. Score full-frame and interval/Kalman association baselines plus ByteTrack adapter only after validating low-score input and license. Image API behavior retains regression coverage. |
| 5 · Temporal and quality-aware recognition (2, 4) | `face_engine/temporal_recognition.py`, `face_engine/face_quality.py`, `scripts/evaluation/evaluate_temporal.py` | Held-out clip evaluation covers Unknown, evidence minimum, fragmented tracks and identity switching. Publish paired frame-wise/fusion/vote/score baseline outcomes, stability, error duration, failure and calibration metrics. Quality features require prediction value beyond score-, margin- and size-only baselines. |
| 6 · Global identity assignment (1; precede any use in 5) | `face_engine/assignment.py`, `scripts/evaluation/compare_assignment.py`, `tests/test_identity_assignment.py` | Prove multiple Unknowns, rectangular/tie cases, invalid-edge rejection, wide-gallery behavior, and difference from current conflict demotion. Publish paired group outcomes and false accepts before enabling opt-in. This experiment can proceed in parallel with offline video after baseline protocol is frozen. |
| 7 · Integrated verification and optional local UI (accepted portions of 2–6) | `scripts/evaluation/evaluate_consent_cohort.py`, `docs/verification/`, optional local `api/video.py` and `web/video.js` | Consent/provenance, offline operation, cancellation, resource limits and unchanged image workflow verified. Evaluate frozen image and video variants on independent consented recordings and expose only those meeting predeclared gates. Keep video jobs and outputs separate from the gallery mutation path. |
| 8 · Optional training (1, measured failure analysis from 5/7, rights and compute approval) | `research/training/`, `scripts/evaluation/compare_trained_exports.py` | Dataset license/consent and split audited, frozen baselines retained, training and export repeatable, identity-disjoint holdout and CPU performance gates met. No runtime adoption based on training loss alone. |

## L. Tests and final baseline status

| Evidence | Observed result |
|---|---|
| **[Measured during baseline preparation]** Python 3.11.9, original local `.venv`, `python -m pytest -p no:cacheprovider -q tests scripts/evaluation -rs` | **101 passed, 5 skipped, 1 failed.** The old stack reported FastAPI 0.115.12, Starlette 0.46.2, python-multipart 0.0.20 and Pillow 10.4.0. Failure was `test_ordinary_image_spool_rollover_leaves_health_and_status_responsive` at `tests/test_image_ingestion.py:124`. Its paused rollover ran on the event loop and prevented the peer requests. Skips were two unavailable Indic shaping fixtures, two Windows directory-symlink privileges, and missing AVIF decoder. |
| **[Measured and repeated in Phase 0]** Same Python suite with repository base pins loaded from an existing isolated temporary package target | **103 passed, 4 skipped** on both runs, with an OpenTelemetry deprecation warning. The rollover test passed and AVIF ran. Skips were two shaping tests and two symlink tests. The temporary install was initiated before the Phase 0 instruction to avoid installations. Phase 0 reused that package target without installing dependencies. Neither repository environment was edited. |
| **[Measured]** Node 22.17.1, `node --experimental-default-type=module --test tests/test_desktop_frontend.mjs tests/test_evaluation_studio.mjs` | **14 passed, 0 failed, 0 skipped.** Checks cover review IDs, settings, status/exports, safe CSV, independent metrics, Hungarian matching, geometry and invalid truth handling. |
| **[Reported]** Frozen release `docs/verification/RELEASE.md` | 103 Python passes, four skips and 14 JavaScript passes. Chrome exercised Gallery, Analyze, review recovery, Studio and download paths. Base-only clean public clone fell back to YuNet + SFace and produced 13 Unknown detections, zero processing errors and a valid JPEG on its smoke fixture. Developer disconnected-network acceptance was recorded separately. |
| **[Measured historical]** `release_verification_20261124` aggregate | Preferred real HTTP verification used 52 references, 43 accepted before nine manual confirmations, two automatic multi-face selections and zero final rejections. Gallery upload 11959.048099990468 ms, first/repeat analysis 1388.199800014263 / 1463.188399997307 ms, 8 recognised, 6 unknown, zero possible/errors. The genuine image had no identity annotations. |

The Python suites use synthetic/unit fixtures, adapter checks, application state/lifecycle tests and output-safety checks. `tests/test_pipeline_startup.py` exercises both fallback and cache restoration. `test_gallery_api_lifecycle.py` covers stale review IDs, rejection, retries, manual/automatic enrollment and revision behavior. `test_image_ingestion.py` covers format, EXIF, bounds, malformed multipart cleanup and rollover. `test_local_api_boundary.py` tests local request/cache behavior. `test_pipeline_conflicts.py` and `test_research_models.py` cover demotion and matcher/adapter behavior. `test_annotations.py` covers JPEG label handling. `test_open_set_split.py`, `test_retinaface_adapter.py`, `test_widerface_detector_comparison.py` and the two evaluation utility suites cover gallery cohort construction, output publication, adapter geometry, matching, failure categories and metrics. These regressions are distinct from historical model-quality runs.

### Evidence and handoff

- `README.md` explains the task, offline installation and workflows. `ARCHITECTURE.md` records API contracts, state transitions, design decisions and the Archify artifact. `RESEARCH.md` covers detector and recognizer experiments, calibration, engineering diagnostics and validity limits.
- `docs/research/EVIDENCE.md` maps retained run IDs to supported claims. `docs/research/benchmark-aggregates.json` contains sanitized numeric aggregates, and `render_figures.py` derives the six figures. `docs/verification/` records release, milestones, assignment compliance and missing evidence.
- Phase 0 used existing sources and saved artifacts plus offline tests, ONNX metadata inspection and a bounded two-row AdaFace parity check. No new features, source edits, experiment overwrites, checkpoint changes, commits or pushes were made. Full benchmark replay, latency attribution and every roadmap item remain future work.

## Appendix. Complete tracked tree

The tree lists all `122` tracked paths at the baseline. Checkpoints are listed by filename only. `data/benchmarks/` holds local dataset inputs, and `data/private/` holds separate optional checkpoints, evaluation runs, manifests and private media. Local virtual environments, Python caches and pytest cache are generated. The checkout also contains ten ignored one-off diagnostic scripts for scale, alignment, detector/gallery/pipeline testing, extraction, inspection and group recognition. They are outside the supported application path. The two untracked archive names were `FaceFind-review.zip` and `widerface_single_face_diagnostic_seed42_01.zip`. Private file names inside local artifacts are omitted.

~~~text
FaceFind/
├── .gitattributes
├── .gitignore
├── AI_COLLAB.md
├── ARCHITECTURE.md
├── README.md
├── RESEARCH.md
├── api/
│   ├── __init__.py
│   ├── annotations.py
│   ├── images.py
│   ├── routes.py
│   └── upload_route.py
├── app.py
├── check_environment.py
├── docs/
│   ├── ai_chats/
│   │   ├── README.md
│   │   ├── chatgpt/
│   │   │   └── README.md
│   │   ├── claude/
│   │   │   └── README.md
│   │   └── codex/
│   │       ├── README.md
│   │       ├── session-2026-11-22T18-07-11.md
│   │       ├── session-2026-11-23T00-05-30.md
│   │       ├── session-2026-11-23T12-34-09.md
│   │       ├── session-2026-11-23T20-58-03.md
│   │       ├── session-2026-11-23T21-02-41.md
│   │       ├── session-2026-11-24T11-08-36.md
│   │       └── session-2026-11-24T11-17-54.md
│   ├── architecture/
│   │   ├── facefind.architecture.json
│   │   └── facefind.html
│   ├── presentation/
│   │   ├── FaceFind_Technical_Presentation.pdf
│   │   ├── FaceFind_Technical_Presentation.pptx
│   │   ├── README.md
│   │   └── build-presentation.ps1
│   ├── research/
│   │   ├── EVIDENCE.md
│   │   ├── benchmark-aggregates.json
│   │   ├── figures/
│   │   │   ├── application-timing.svg
│   │   │   ├── combined-pipelines.svg
│   │   │   ├── detectors.svg
│   │   │   ├── enrollment.svg
│   │   │   ├── recognition.svg
│   │   │   └── studio-matrix.svg
│   │   └── render_figures.py
│   ├── screenshots/
│   │   ├── README.md
│   │   ├── dashboard.png
│   │   ├── evaluation-studio.png
│   │   ├── group-photo-recognition.png
│   │   ├── offline-demo.png
│   │   ├── reference-gallery.png
│   │   └── system-settings.png
│   └── verification/
│       ├── COMPLIANCE.md
│       ├── DOCUMENTATION-CONSISTENCY.md
│       ├── MILESTONES.md
│       ├── MISSING-EVIDENCE.md
│       └── RELEASE.md
├── face_engine/
│   ├── __init__.py
│   ├── configuration.py
│   ├── detector.py
│   ├── embedder.py
│   ├── gallery.py
│   ├── match.py
│   ├── pipeline.py
│   ├── reference_selection.py
│   ├── research_models.py
│   └── similarity.py
├── models/
│   └── face/
│       ├── LICENSE-SFace.txt
│       ├── LICENSE-YuNet.txt
│       ├── MODEL_LICENSES.md
│       ├── face_detection_yunet_2023mar.onnx
│       └── face_recognition_sface_2021dec.onnx
├── requirements-local-demo.txt
├── requirements-research.txt
├── requirements.txt
├── scripts/
│   ├── download_models.py
│   ├── evaluate.py
│   ├── evaluate_widerface.py
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── benchmark_facefind_app.py
│   │   ├── common.py
│   │   ├── compare_facefind_e2e.py
│   │   ├── compare_open_set_recognizers.py
│   │   ├── compare_widerface_detectors.py
│   │   ├── compare_yolov8n_scrfd_widerface.py
│   │   ├── diagnose_widerface_errors.py
│   │   ├── evaluate_lfw_pairs.py
│   │   ├── evaluate_open_set.py
│   │   ├── evaluate_single_face.py
│   │   ├── evaluate_widerface.py
│   │   ├── test_diagnose_widerface_errors.py
│   │   ├── test_evaluation.py
│   │   ├── verify_facefind_milestone2.py
│   │   ├── widerface_common.py
│   │   └── yolov8n_face_smoke.py
│   ├── test_detector.py
│   ├── test_embedder.py
│   ├── test_gallery.py
│   ├── test_match.py
│   └── test_similarity.py
├── tests/
│   ├── test_annotations.py
│   ├── test_desktop_frontend.mjs
│   ├── test_evaluation_studio.mjs
│   ├── test_gallery_api_lifecycle.py
│   ├── test_image_ingestion.py
│   ├── test_local_api_boundary.py
│   ├── test_open_set_split.py
│   ├── test_pipeline_conflicts.py
│   ├── test_pipeline_startup.py
│   ├── test_research_models.py
│   ├── test_retinaface_adapter.py
│   └── test_widerface_detector_comparison.py
└── web/
    ├── analysis.js
    ├── api.js
    ├── app.js
    ├── dashboard.js
    ├── evaluation-core.js
    ├── evaluation-export.js
    ├── evaluation-import.js
    ├── evaluation-view.js
    ├── evaluation.js
    ├── exports.js
    ├── gallery.js
    ├── index.html
    ├── reference-review.js
    ├── settings.js
    ├── style.css
    └── ui.js
~~~
