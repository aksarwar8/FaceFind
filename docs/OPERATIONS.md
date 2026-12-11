# FaceFind local operations

## Application startup

Create a Python 3.11 virtual environment and install `requirements-runtime.txt` for the bundled application. The historical `requirements.txt` includes the pinned test tool. Optional checkpoint adapters use `requirements-local-demo.txt` and the separate InsightFace installation described under [Architecture reproducibility](../ARCHITECTURE.md#reproducibility). Generic training uses [its own optional dependency manifest](../requirements-training.txt).

~~~powershell
python -m pip install -r requirements-runtime.txt
$env:FACEFIND_DEFAULT_PIPELINE = 'yunet_sface'
python -m uvicorn app:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
~~~

Use one worker and one trusted local operator. FaceFind does not load dotenv files automatically. Built-in defaults apply unless the shell environment overrides them. The credential-free [environment example](../.env.example) is a reference. Review [checkpoint provenance](../models/face/MODEL_LICENSES.md) before any optional asset installation.

| Setting | Default and effect |
| --- | --- |
| `FACEFIND_DEFAULT_PIPELINE` | `scrfd_adaface`, with bundled fallback. The bundled-only container explicitly selects `yunet_sface`. |
| `FACEFIND_MAX_UPLOAD_MIB` | 100, whole number from 1 through 512. The aggregate gallery limit remains 2 GiB. |
| `FACEFIND_CPU_EXECUTION` | `inline`. Optional `worker` offloads preview and analysis under the same POST lock. |
| `FACEFIND_REQUEST_EVENTS` | `0`. Set to `1` for sanitized JSON request events in Uvicorn logs. |
| AdaFace and SCRFD settings | The adapter reads its own validated environment settings. The defaults remain batch 1, automatic ORT threads, single pass and the existing reference retry. [CPU and detection settings](../ARCHITECTURE.md#phase-1-cpu-configuration-and-profiling) |

`/api/live` reports a responding process. `/api/ready` returns HTTP 200 when an engine bundle initialized and 503 otherwise. Readiness does not require enrollment. The compatible `/api/health` reports model startup or fallback status in its established JSON response. POSTs emit a `Server-Timing` lock-wait value and API responses include a server-generated `X-Request-ID`. High elapsed time with little lock wait can reflect decoding or inference. High lock wait indicates earlier serialized work. The value omits network time and may omit event-loop dispatch delay.

Request events include the registered route template, status, category, duration and queue wait. Disable raw Uvicorn access logging when using these events. The app holds gallery state in memory and a restart clears it. Large uploads may temporarily spool to disk. The single-worker lock covers requests through route execution. Incomplete clients can hold the lock while an upload is arriving. Process-side spooled files close on failed or interrupted parsing with the pinned multipart dependencies.

## Container

~~~powershell
docker build -t facefind-phase9:runtime .
docker run --rm --read-only --tmpfs /tmp:rw,nosuid,noexec,size=128m --cpus 2 --memory 1g -p 127.0.0.1:8000:8000 facefind-phase9:runtime
~~~

The container publishes to the host loopback address. It includes the two bundled checkpoints and uses a non-root account. Its internal listener is reachable through the loopback port mapping. Keep the mapping loopback-only. A small temporary filesystem is suitable for the smoke workload. Size temporary storage and memory for actual upload volumes. There is no gallery volume or persistence. Optional research assets use the local research environment and have separate rights. The image context excludes those modules, data and weights.

The local verification uses a separate disposable container and a temporary loopback port. [Docker port publishing](https://docs.docker.com/engine/network/port-publishing/)

~~~powershell
python -m scripts.evaluation.phase9_container facefind-phase9:runtime data/benchmarks/phase9/container.json
~~~

## Research modes and test policy

Use the frozen Phase 7 SORT settings only as an explicit car-tracking research configuration. The global CLI uses greedy at interval 1. A confidence-only Platt value may be computed from the published mapping as separate correctness metadata. Retain the original confidence for candidate filtering and tracking. [Model governance](research/MODEL_GOVERNANCE.md)

CI describes model-independent tests and public bundled checkpoints. Locally, set `FACEFIND_PHASE4_ASSETS` and `PYTHONPATH` to the Phase 4 assets and portable adapter to exercise canonical ByteTrack and recorded metric integration. Host-dependent font and symlink tests expose their skip reasons. The local test evidence and container status appear in the [Phase 9 report](research/PHASE9_PRODUCTION_ENGINEERING.md).
