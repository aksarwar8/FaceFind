# Phase 1 · CPU inference and profiling

## Research questions and decision

1. Where does a local image analysis request spend time, and how much of the historical 127.04 ms backend remainder can the new instrumentation explain?
2. Does grouping real aligned crops into AdaFace batches improve throughput under the application's CPU and memory constraints while preserving ranking and open-set decisions?
3. Do fixed thread budgets, parallel execution or a different graph optimization level improve the CPU trade-off?
4. Is static INT8 a technically and legally viable follow-up?

**Decision.** Keep the existing production default of one face per AdaFace inference call with automatic ORT threads, sequential execution and full graph optimization. Configurable chunking and ORT settings are available for explicit experiments. The 2-face and 4-thread candidates did not demonstrate a benefit strong enough to change defaults. Model weights, API contracts, and existing detector and matching behavior were preserved. Phase 1 includes no video or tracking work.

## Architecture and environment

The FastAPI worker owns the active detector, gallery and recognizer. The existing lock serializes POSTs. Analyze decodes an oriented raster, detects faces, aligns each on that raster, embeds, performs exact cosine search with the deployed .26362 score and .07940 top-two margin gates, demotes duplicate claims, and returns JPEG plus JSON. Local inference and gallery residency remain CPU/process-local.

| Component | Frozen baseline |
|---|---|
| Git | `d63b8999cd2497f487e527a5be7cdce5ee3652c9`. No tracked modifications at Phase 1 entry. The baseline artifact records the working tree with profiling edits and pre-existing untracked artifacts at capture time, before inference changes. |
| CPU and memory | Intel Core i5-1155G7 @ 2.50 GHz, 4 physical cores, 8 logical. 20,704,036 KiB visible (19.74 GiB), 3,176,388 KiB free (3.03 GiB) at the baseline environment sample. |
| OS and stack | Windows 11 Home Single Language, build 10.0.26300. Python 3.11.9, ORT 1.32.0, OpenCV 4.10.0, NumPy 1.26.4, InsightFace 2.1 and the project HTTP/image pins. The runner validates every direct runtime pin before proceeding. |
| Providers | SCRFD and AdaFace both reported `CPUExecutionProvider`. ORT advertised CPU and Azure providers, with the latter unused. OpenCV reported 8 threads in the API runs. |
| SCRFD-10G-KPS | 16,923,827 bytes. SHA-256 `5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91`. |
| AdaFace IR-18 (WebFace4M third-party export) | 96,105,345 bytes. SHA-256 `6b6a35772fb636cdd4fa86520c1a259d0c41472a76f70f802b351837a00d9870`. |

## Method and datasets

The [frozen protocol](phase1-protocol.md) separates numerical, decision and adoption gates. The [selection record](phase1/selections.json) freezes batch 2 and four intra-op threads for end-to-end comparison before held-out scoring. The original API baseline was saved before adding batch or ORT settings implementation.

- **API latency.** Real Uvicorn loopback HTTP. Fixed 50-reference gallery from the existing LFW-derived composite artifact. Four images pair a 250×250 calibration portrait with three existing group composites of differing resolution. They produced 2, 11, 10 and 10 detections. Each arm had one first and one warm-up request per case, then six measured repetitions per case. Two-request concurrency used three pairs of the same two group cases and a concurrent health GET. Fresh server process per configuration. The runner reports client latency through reading the entire body and excludes client JSON parsing and fixture construction.
- **Group outcome parity.** Ten existing LFW-derived composites, 50 known and 50 unknown annotated face instances. Pair confidence-ordered predictions greedily at IoU ≥.50 to the saved XYXY annotations. The API's XYWH boxes are converted before pairing. Test rows use the live deployed gate and duplicate policy. Person-level FPIR excludes accepted extra boxes. Detection counts retain both unmatched predictions and missed annotation boxes.
- **Model profiling.** First 32 cached real 112×112 aligned BGR crops from the existing calibration-only LFW gallery. The microbenchmark uses a deterministic prefix up to the submitted batch size. Cold session construction and first invocation are recorded separately from warm-ups. The throughput boundary includes blob preparation, one or more runtime calls, and output normalization. Model-only throughput uses profiled ORT invocation spans.
- **Held-out recognition.** Existing combined-run SCRFD crop cache for the fixed V2 LFW manifest, with 200 gallery identities, 756 known and 557 unknown probes. Use deterministic largest/center/top-left orientation selection origin from the saved detector data and run AdaFace encoding again on the retained aligned crop, without reusing saved vectors. Selected calibration names and test names are normalized and tested for intersection. There is no threshold re-fitting, model selection or weight change based on held-out outcomes. Detection effects are assessed separately at the live API.
- **Memory and times.** `perf_counter_ns` spans, means, median/p50, p95 and population SD. Memory is the process lifetime peak working set reported by Windows, including runtime and application allocation. It is not a per-model allocation statistic. The API uses fixed input bytes, independently hashed in each arm. Full runs occur in successive blocks on a shared workstation. Comparisons are descriptive given host drift and a four-image, repeated workload.

## 1A · Request profiling

### Frozen baseline

| Cold or first observation | Duration |
|---|---:|
| Worker ready | 920.54 ms |
| Model bundle initialization inside startup | 565.29 ms |
| Gallery upload with 50 final references | 4,109.56 ms |
| First analysis per input, in order | 132.58 / 890.42 / 757.87 / 717.26 ms |

| Warm workload | n | Mean ms | p50 ms | p95 ms | SD ms | Faces/s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Loopback client | 24 | 648.10 | 739.65 | 1,107.12 | 333.82 | 12.73 | 810.80 |
| Backend handler | 24 | 639.49 | 727.66 | 1,094.25 | 332.29 | — | — |

### What the timers cover

The raw [baseline artifact](phase1-baseline.json) includes inclusive and exclusive stage values and counts. Stage time is inclusive by default inside an operation. Exclusive time subtracts the union of direct child intervals, so inclusive nested stages should never be added together. Independent tasks can overlap under ASGI, so the sum of individual exclusive wall-clock spans across different task branches is an approximation. Request-root exclusive time is calculated from a union. The first baseline write captured all response latencies and 22 of 24 warm detailed traces. A client could finish receiving bytes while the ASGI wrapper finalized its trace. The runner now waits for its trace publication outside the client timer and fails the benchmark if it never arrives. D captured 24 of 24.

| Mean exclusive time on 22 complete warm traces | ms |
|---|---:|
| AdaFace session invocation | 331.16 |
| SCRFD session invocation | 239.37 |
| JPEG encoding / annotation drawing | 15.16 / 11.45 |
| Detector tensor preprocessing / detector resize | 8.79 / 2.47 |
| Five-point alignment including landmark transform | 7.26 |
| Image decode including Pillow resize/orient / RGB to BGR | 6.01 / 0.22 |
| Similarity calculation / ranking and gates | 3.14 / 0.26 |
| Embedding preprocessing / per-row normalization | 1.59 / 0.62 |
| Detector landmark decode / box decode / NMS | 1.28 / 0.57 / 0.52 |
| Multipart parsing / framework validation-serialization / JSON render | 0.76 / 1.25 / 0.91 |
| JPEG base64 / SHA-256 upload pass | 0.32 / 0.19 |
| Gallery retrieval / duplicate handling / response construction | 0.01 / 0.01 / 0.08 |
| ASGI request root exclusive residual | 2.32 |

The measured request lifecycle starts at ASGI, after Uvicorn reads HTTP headers. The outer loopback timer also includes client/library and transport costs. Detailed spans cover ASGI receive and send, lock wait, multipart parsing, decode/resize/orientation, detector input/CPU run/anchors and landmarks/NMS, recognizer alignment/blob/run/normalization, gallery/match and ranking/gates, duplicates, rendering, file hash, payload assembly, serialization and file closure. Some bundled logic is opaque to a single timer, including Pillow's image-format internals, and groups of Python bookkeeping remain attributed to the nearest parent.

**Historical 127.04 ms.** On this cohort the same arithmetic boundary gave **6.91 ms** mean, already much smaller than the historical measurement. Image decode/resize/orient contributed **6.01 ms**, conversion **0.22 ms**, hashing **0.19 ms**, with gallery lookup, duplicate processing and response construction also measured. The mean residual after those additional spans was **0.38 ms** on these 22 requests. Multipart and JSON are outside the historical backend boundary. This is an explanation of the current trace, with no attribution of the historical 127.04 ms to particular stages. The earlier genuine-photo run had different image bytes and other workload conditions, and the old result did not preserve the necessary spans.

**ORT operator profile.** A separate singleton CPU session collected ORT JSON tracing for a real crop. The aggregate operator event table sits in `phase1/batch-1.json`. Runtime event totals are profiling evidence for kernel attribution and were excluded from latency comparison. Profile files are local; only operator aggregates are published. [ORT profiling tools](https://onnxruntime.ai/docs/performance/tune-performance/profiling-tools.html)

## 1B · AdaFace batch discovery and implementation

`AdaFaceEmbedder.get_embeddings` accepts aligned 112×112 BGR uint8 crops, uses the same blob transform as `get_embedding`, stacks along N, and normalizes each returned row. Output shape is checked explicitly. A zero-length request returns `(0,512)` and calls no model. Dynamic-axis graphs use chunks from the verified sizes at or below the configured cap. Static singleton shapes use one call per face. During Analyze, alignments and output rows carry original detection indices through chunk processing, including alignment and embedding failure rows. An unexpected session failure is surfaced on its chunk and never silently converted to singleton inference. Model fallback, scores and JPEG/API semantics are unchanged.

Every listed size ran as exactly one model call per submitted batch in the real-crop benchmark. Corresponding normalized vectors were componentwise identical to the sequential runs on these calibration prefixes. The maximum absolute difference was zero for all six sizes, and the maximum unit-norm error over the runs was 1.20e−7 (rounded upward). The stored float32 unit-vector dot proxy was at least .99999988. Larger batches added working set with no throughput gain over the repeated singleton microbenchmark.

| Faces / call | Warm mean ms | p50 ms | p95 ms | SD ms | Encoding faces/s | ORT-only faces/s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 34.89 | 35.33 | 37.63 | 2.67 | 28.66 | 28.96 | 287.75 |
| 2 | 81.18 | 81.23 | 91.72 | 7.57 | 24.64 | 25.01 | 290.89 |
| 4 | 196.26 | 179.96 | 268.07 | 41.97 | 20.38 | 20.59 | 289.82 |
| 8 | 356.27 | 348.50 | 419.89 | 39.05 | 22.45 | 22.66 | 328.63 |
| 16 | 685.16 | 685.15 | 700.12 | 11.54 | 23.35 | 23.52 | 433.48 |
| 32 | 1,564.52 | 1,557.34 | 1,855.90 | 181.99 | 20.45 | 20.56 | 657.54 |

The matched follow-up alternated timing order for the same N crops in one process per N (one excluded warm-up per path and six paired observations). Larger batches were faster in this encoder-only comparison. Batch 2 had slightly lower p50 and lower mean throughput because its timings had a long upper tail. Neither encoder-only run established a workload-wide speedup.

| Submitted crops | Batch p50 / p95 ms | Sequential p50 / p95 ms | Batch / sequential faces/s |
|---|---|---|---|
| 1 | 38.27 / 43.32 | 37.62 / 39.16 | 26.24 / 27.58 |
| 2 | 83.12 / 154.18 | 85.82 / 90.70 | 20.49 / 23.85 |
| 4 | 191.35 / 206.41 | 232.28 / 252.47 | 21.10 / 17.98 |
| 8 | 322.47 / 336.12 | 357.91 / 375.22 | 24.69 / 22.12 |
| 16 | 633.63 / 643.43 | 696.01 / 780.79 | 25.29 / 22.40 |
| 32 | 1,306.91 / 1,353.74 | 1,461.81 / 1,647.60 | 24.42 / 21.51 |

Sizes 4 and above are useful encoder-only leads. Their API latency and throughput against the frozen end-to-end protocol remain unmeasured. Size 32 reached about 658 MiB in the independent encoder process, and the API workload had at most 11 faces per image. The prespecified production adoption gate requires end-to-end evidence, so these results keep batching opt-in.

## 1C · Runtime configuration and concurrent requests

Four physical cores set a reasonable alternate intra-op bound. Two threads provide a lower budget; parallel mode uses two intra and two inter to avoid a high simultaneous worker budget. Extended graph optimization and one OpenCV thread each change one setting relative to the two-thread sequential preset. Only AdaFace ORT options change in the API runs. SCRFD session and OpenCV policy are unchanged there. The worker reused the same AdaFace session throughout each HTTP run. Within one request, these tests do not parallelize stateful detector calls across requests.

| Singleton encoder preset | Warm mean ms | p50 ms | p95 ms | Encode faces/s |
|---|---:|---:|---:|---:|
| ORT defaults, OpenCV 8 | 49.78 | 49.29 | 60.27 | 20.09 |
| Intra 2, sequential, OpenCV 8 | 56.94 | 56.76 | 67.70 | 17.56 |
| Intra 4, sequential, OpenCV 8 | 51.19 | 51.34 | 62.92 | 19.53 |
| Intra 2/inter 2, parallel, OpenCV 8 | 64.95 | 63.88 | 80.96 | 15.40 |
| Intra 2, extended graph, OpenCV 8 | 79.47 | 78.32 | 88.20 | 12.58 |
| Intra 2, sequential, OpenCV 1 | 56.32 | 56.15 | 61.05 | 17.76 |

Each row is 20 warm repetitions with four excluded warm-ups. Median and p95 in this matrix apply to one calibration crop, and running the same default in the separate batch benchmark gave a different result. The difference argues for keeping portable defaults and disclosing host variability. [ORT thread options](https://onnxruntime.ai/docs/performance/tune-performance/threading.html)

| API arm | Concurrent pair p50 wall ms | Concurrent request p50 ms | Health p50 ms | Health status |
|---|---:|---:|---:|---|
| A | 2,077.5 | 1,662.6 | 1,311.1 | healthy on 3/3 |
| B | 2,008.2 | 1,449.9 | 919.5 | healthy on 3/3 |
| C | 2,197.8 | 1,690.0 | 1,219.6 | healthy on 3/3 |
| D | 2,637.7 | 1,733.1 | 1,350.7 | healthy on 3/3 |

All paired analyses completed successfully. A health check can still wait close to a CPU-bound Analyze request. The async route holds the serialized operation path while running native/CPU-heavy work synchronously. This phase did not change that lifecycle. The untraced A repeat gave 1,065.90 ms p50 and 1,446.41 ms p95 over 16 requests. The successive-block comparison cannot isolate profiler overhead from host drift. Nothing in the data establishes a negative tracing overhead.

## 1D · INT8 feasibility

**Blocked before derivative creation.** The local AdaFace checkpoint is opset 16, ONNX IR 8 and 96,105,345 bytes. The graph contains 20 Conv, 10 BatchNormalization, 9 PRelu, 8 Add, 5 MaxPool, one Gemm and a ReduceL2/Div normalization tail, among other shape operations. CPU capability via OpenCV includes AVX2. ORT CPU supports INT8 operators, but per-model kernel coverage and speed were not profiled. A future candidate could statically calibrate a separate QDQ graph for Conv/Gemm with representative disjoint calibration crops, leave normalization in floating point and confirm fallbacks and saturation on this CPU. The recorded AdaFace export's code license does not establish permission to create a derived checkpoint. No new checkpoint was produced and no FP32-to-INT8 size, speed or accuracy result exists. The FP32 threshold and independently calibrated INT8 threshold comparisons are both unavailable. The original export was only read. [Model rights register](../../models/face/MODEL_LICENSES.md) · [ORT quantization formats](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)

## 1E · Accuracy and optimization ablation

| Arm | AdaFace calls per 24 warm API requests¹ | Batch cap | Mean ms | p50 ms | p95 ms | Pipeline faces/s | Peak MiB | Known ID | Unknown rejection | FPIR | FNIR | EER | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A · Frozen baseline | 198 | 1 | 648.10 | 739.65 | 1,107.12 | 12.73 | 810.80 | .9815 | .9713 | .0287 | .0185 | .0132 | .9938 |
| B · Batch only | 102 | 2 | 860.42 | 956.40 | 1,445.46 | 9.59 | 831.12 | .9815 | .9713 | .0287 | .0185 | .0132 | .9938 |
| C · ORT intra-op 4 | 198 | 1 | 822.43 | 965.31 | 1,246.06 | 10.03 | 817.10 | .9815 | .9713 | .0287 | .0185 | .0132 | .9938 |
| D · Batch 2 + ORT intra-op 4 | 102 | 2 | 1,205.93 | 1,444.26 | 2,228.93 | 6.84 | 829.63 | .9815 | .9713 | .0287 | .0185 | .0132 | .9938 |
| E · INT8 only | — | — | — | — | — | — | — | — | — | — | — | — | — |
| F · Selected default (A) | 198 | 1 | 648.10 | 739.65 | 1,107.12 | 12.73 | 810.80 | .9815 | .9713 | .0287 | .0185 | .0132 | .9938 |

¹ Expected call totals from face counts and the actual chunk policy, verified against 177 calls on 22 complete A traces, 81 on 19 B, 167 on 21 C and 102 on all 24 D. F reuses A measurements. E was blocked.

All four evaluated arms produced **746/756** correct rank-1 known identities, **742/756** correct accepted known identities, **541/557** correct unknown rejections, and **16/557** false accepts. Across 1,513 aligned gallery/probe rows each variant had zero embedding-component differences versus A and minimum cosine 0.9999999999999998. The live matcher produced **zero rank-1, top-three order, score-gate, margin-gate, acceptance or assigned-identity changes** across 1,313 probes. There were 756 genuine and 261,844 impostor verification pairs. These are fixed-cohort results with recomputed recognizer decisions and an independent group-response parity check. [Recognition artifact](phase1/recognition.json) · [Machine-readable ablation](phase1/ablation.json)

The ablation separates API times from recognition-only held-out rates. The timing cohort contains four images and the accuracy cohort contains 1,313 probes scored from fixed aligned crops. EER and AUC use genuine/impostor verification pairs computed from the same crop embeddings and gallery, not one-to-many identification decisions. FNIR and FPIR use the deployed FP32 gates and attempted probe denominators. A target-FPIR operating point was not confirmed on a designated calibration/confirmation protocol with sufficient support, so none is reported.

On the ten annotated composites, response digests were identical across A/B/C/D for the ordered box, confidence, name, status and duplicate-conflict fields. Corrected group scoring produced **98 TP, 4 FP, 2 FN**, known **46/50** correct IDs, unknown **46/50** successful rejections, **2/50** unknown false accepts, and no matched processing errors. The initial A/B/C group-count fields in the raw timing files used XYWH predictions against XYXY annotation logic. Those fields are invalid. D scored after conversion, with all ten digests matching A/B/C, so the corrected scores apply to their identical outcomes. A regression test covers the conversion. The fixed research scores are not substituted for these live thresholds and conflict-resolved responses.

## Selection, tests and threats to validity

- Keep the default portable CPU configuration and session reuse. User-set batch and runtime options are validated before bundle construction. An explicit singleton path handles YuNet + SFace and static singleton AdaFace graphs. No per-request mutation of OpenCV or ORT settings is introduced.
- **119 Python tests passed, four skipped** with the same existing skip reasons (two Indic shaping and two directory-symlink capabilities). The pinned package stack emitted an OpenTelemetry deprecation warning. **All 14 JavaScript tests passed.** Focused cases cover real runtime session reuse in the HTTP harness, empty and ordered chunks, unit normalization, static fallback, exception propagation, face/error association, matching parity, configuration validation, concurrent traces and group geometry.
- Small synthetic composite groups and one repeated workstation are suitable for debugging parity and local CPU cost. They cannot establish accuracy equivalence outside these cases. Repeated probes share identities and verification pairs share their sources. No paired population confidence interval is claimed from zero differences on a fixed cohort or from latency blocks with host drift. The selected default avoided unproven accuracy or resource trade-offs.
- Remaining measured bottlenecks are SCRFD and AdaFace CPU execution, then JPEG/annotation. Peak process working set includes detector resolution sessions, temporary buffers and the runtime heap. The locked synchronous Analyze path delays health requests under concurrent CPU load. Historical residual attribution, hardware transfer, rare-FPIR accuracy and quantized variants remain open.

**Phase 1 acceptance.** Profiling, FP32 batch/runtime implementation, real-crop parity and the feasible A–D ablation are complete. The FP32 behavior gates passed on the fixed datasets. A production speedup did not meet the promotion gate, so F is A. INT8 was blocked before derivative creation. The larger batch sizes passed encoder-only tests and remain unverified at the application boundary beyond the evaluated batch-2 arm.

## Artifacts and reproduction

Use Python 3.11 with `requirements-local-demo.txt` and InsightFace 2.1 installed separately as documented in [Architecture](../../ARCHITECTURE.md#reproducibility). Keep local model/data rights and existing input folders intact. Commands below use PowerShell from the repo root and an existing pinned environment. Use fresh output paths. Files under `data/private` remain ignored.

~~~powershell
$env:FACEFIND_ADAFACE_MAX_BATCH = "1"
$env:FACEFIND_ADAFACE_ORT_INTRA = "0"
$env:FACEFIND_ADAFACE_ORT_INTER = "0"
$env:FACEFIND_ADAFACE_ORT_MODE = "sequential"
$env:FACEFIND_ADAFACE_ORT_GRAPH = "all"
python -m scripts.evaluation.benchmark_phase1_api --output phase1-local-api.json --groups
python -m scripts.evaluation.benchmark_phase1_embeddings --batch 1 --output phase1-local-crops.json
python -m scripts.evaluation.benchmark_phase1_embeddings --graph-only --output phase1-local-graph.json
python -m scripts.evaluation.evaluate_phase1_recognition --selections docs/research/phase1/selections.json --output phase1-local-recognition.json
python -m pytest -p no:cacheprovider -q tests scripts/evaluation -rs
node --experimental-default-type=module --test tests/test_desktop_frontend.mjs tests/test_evaluation_studio.mjs
~~~

For B/C/D, set `(MAX_BATCH, ORT_INTRA)` to `(2,0)`, `(1,4)` and `(2,4)`. Leave the remaining defaults as above. For the six batch sizes set the max batch to the requested value and use `--batch N`. Use the same max batch and `--paired --warmups 1 --repetitions 6` for the alternating comparison with N singleton calls. Runtime matrix presets use `--warmups 4 --repetitions 20` and the thread, graph and OpenCV settings in the table. For detailed runtime operator events use `--ort-profile-dir` with an existing private output directory. The committed pre-implementation baseline remains the reference even when a fresh baseline replay is generated with current code.

~~~powershell
python -m scripts.evaluation.summarize_phase1 --output phase1-local-summary.json
python docs/research/render_phase1.py --output-dir docs/research/phase1/figures
~~~

Plot generation uses the same separate Matplotlib 3.10.7 and NumPy 1.26.4 environment as the historical figures. Runtime dependencies did not change. The machine-readable ablation references the frozen baseline and raw experiment files. Generated plots cover [latency breakdown](phase1/figures/phase1-latency-breakdown.svg), [batch latency](phase1/figures/phase1-batch-latency.svg), [batch throughput](phase1/figures/phase1-batch-throughput.svg), [memory/throughput](phase1/figures/phase1-memory-throughput.svg), [accuracy/latency](phase1/figures/phase1-accuracy-latency.svg), and [optimization ablation](phase1/figures/phase1-ablation.svg).
