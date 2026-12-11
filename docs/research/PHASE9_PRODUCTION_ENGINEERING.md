# Phase 9 — Production engineering and reliability

## Architecture and boundaries

The image application retains one local FastAPI process, one owner of model/gallery mutations, in-memory session state and the existing browser contracts. Detector, embedder and matcher still reuse their sessions and participate in the same pipeline compatibility checks. Generic tracking, quality, suppression and PyTorch training remain separate entrypoints. Static application imports still include a legacy bridge to the SCRFD research adapter when the preferred bundle is explicitly used. A restructure would change the validated adapter path without addressing a measured bottleneck.

The architectural review found inline image execution in two async handlers, inconsistent diagnostic logging on processing errors, and a need to distinguish a healthy process from a ready inference engine. Preview and analysis delegate synchronous CPU work to one optional worker per serialized request. The original POST lock remains the engine admission boundary. The cancellation path waits for active native work before releasing upload or lock ownership. Model, enrollment and matching behavior remain the existing paths. Gallery building remains inline because its mutable review and enrollment paths need their own controlled experiment.

## API and operations

Added `/api/live` and `/api/ready` while retaining the original health/status response shapes. Analysis closes uploads through precondition failures, disconnects map to a controlled incomplete-upload response, and unexpected failures use a fixed client-facing message. Error bodies for validated inputs retain their existing behavior. The pinned Starlette parser already closes its spooled files on parse exceptions. An incomplete multipart request still uses the existing completion guard. Existing tests and new cases cover bounds, invalid media, model fallback, stale state, concurrent processing, controlled disconnect, and cancellation.

The environment parser validates execution mode, structured logging and upload budget using named options. Default execution remains inline. Request IDs are server-generated and POST timings include lock wait. Optional events contain a route template, status, category and duration rather than raw request data. Gallery identities, raw uploads, biometric vectors and individual inference results stay out of these events. The API preserves localhost Host and same-origin policy and sends no-store headers. [Configuration, diagnostics and launch instructions](../OPERATIONS.md)

## CPU concurrency evidence

Six interleaved blocks each used three normal PNG analysis requests and three health probes per mode. The fixture runs the existing NanoDet checkpoint on six frozen KITTI images inside a synthetic recognition adapter with no face input or output. A normal FaceFind API request still decodes, executes and returns its response. The ASGI benchmark includes scheduled event-loop delay in end-to-end latency and records admitted lock waiting separately. It does not include a TCP transport or validate concurrent biometric inference.

| Metric | Inline | One worker with existing lock |
| --- | ---: | ---: |
| Health p50 / p95, ms | 91.67 / 156.35 | 6.70 / 14.59 |
| Analysis p50 / p95, ms | 450.90 / 696.16 | 465.70 / 733.96 |
| POST lock wait p50 / p95, ms | 229.99 / 474.73 | 230.64 / 504.51 |
| Completed analyses/s | 4.39 | 4.29 |
| Errors / total requests | 0 / 36 | 0 / 36 |

All compared output signatures matched. Worker mode reduced health p95 by 90.7% while analysis p95 increased by 5.4% and throughput declined by 2.3%. The shared peak process working set was 156.70 MiB. The gate supports the worker as an opt-in for preview and analysis. It does not establish production throughput improvement or validate additional concurrent sessions. [Frozen protocol](phase9-protocol.md) · [Timing and decision evidence](phase9/concurrency.json)

## Defensive review and dependencies

Reviewed bounded intakes, temp file ownership, decoded raster constraints, same-origin enforcement, local asset paths, application debug settings and model provenance. The app exposes no upload-to-checkpoint path. The training tool accepts only trusted local tensor-only checkpoints. The build context excludes private data, runtime secrets, optional checkpoints and training artifacts. The container installs an application-only manifest at the same runtime versions as the historical test manifest.

The PyPI release metadata scan covered 25 direct and selected transitive pins. It found advisory records for pytest and the pinned training-only PyTorch release. These pins remain available for measured historical reproduction, with test-only and training-only scope. Both tools are excluded from the container. The scan did not cover all transitives, native libraries or the OS image, and it does not establish dependency security. [PyPI JSON metadata](https://docs.pypi.org/api/json/) · [Saved advisory inventory](phase9/dependencies.json)

## Container and regression acceptance

The initial Docker probe found no Linux daemon. Starting the installed per-user Docker Desktop recovered local execution. The pinned-base runtime image built, ran under UID 10001 with a read-only root and loopback-only port, passed its readiness health check, and returned a decoded 24 × 16 preview and HTTP 200 on the root, liveness, readiness and historical health routes. Image inspection confirmed only the two bundled weights and no private data, pytest or training package. The smoke container was stopped. This is a local deployment check. [Container evidence](phase9/container.json)

The [CI workflow](../../.github/workflows/quality.yml) adds pinned environment setup, import compilation, Python and JavaScript checks, and artifact verification. Its YAML structure and corresponding checks ran locally. The workflow was not pushed or run by a hosted runner. Optional real model tests remain available under their original asset paths.

The pinned before/after suites moved from 255 to 261 Python passes, with four existing platform skips and 14 JavaScript passes in both runs. Real generic CLI inference produced seven frames and seven calls under interval 1. The two Phase 8 ONNX smokes returned class logits and a native-raster PNG mask. All 151 historical fingerprints and 12 existing checkpoint hashes matched, together with 42 preserved runtime source files and 11 trained weights and exports. **Accepted for the implemented local reliability scope.** Public operation, broader concurrency settings and hosted CI execution remain unverified. [Regression and smoke evidence](phase9/regression.json)

## Reproduction

~~~powershell
$phase9 = 'data/benchmarks/phase9'
$assets = (Resolve-Path 'data/private/evaluation/phase4_assets').Path
python -m scripts.evaluation.phase9_bench data/benchmarks/phase7 "$assets/nanodet.onnx" "$phase9/concurrency.json"
python -m scripts.evaluation.phase9_dependencies "$phase9/dependencies.json"
docker build -t facefind-phase9:runtime .
python -m scripts.evaluation.phase9_container facefind-phase9:runtime "$phase9/container.json"
python -m video_tracking "$assets/rush.webm" --detector nanodet --checkpoint "$assets/nanodet.onnx" --classes car --max-frames 7
~~~

The [operations guide](../OPERATIONS.md) specifies installation and startup. [Model governance](MODEL_GOVERNANCE.md) records deployment and optional experiment statuses. Run the complete pinned suite with the optional asset environment documented by [Phase 4](PHASE4_ROBUST_VIDEO_ANALYTICS.md#reproduction).
