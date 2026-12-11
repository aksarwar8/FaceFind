# FaceFind

**A local computer vision application and reproducible research portfolio.**

FaceFind was built for Industry.AI Task A, *Who Is in the Photo?* A trusted operator enrolls authorized reference images and analyzes a group photograph on a local CPU. The app displays accepted names and Unknown outcomes, with tentative results where the active pipeline supports them. Evaluation Studio scores a frozen response against independent truth.

Separate research programs cover generic detection, anonymous object tracking, confidence calibration, and PyTorch classification and segmentation. Their checkpoints and evaluation code stay outside the static image application.

[Quick start](#installation-and-first-run) · [Architecture](ARCHITECTURE.md) · [Consolidated report](docs/research/FINAL_RESEARCH_REPORT.md) · [Demos](docs/portfolio/DEMONSTRATIONS.md) · [Project status](docs/portfolio/PROJECT_STATUS.md)

## Selected verified results

- **Recorded generic tracking.** SORT gained 5.27 IDF1 percentage points over greedy IoU on the labeled KITTI window panel and passed the scoped gate. Greedy remains the global CLI default. [Evidence F](docs/research/phase10/evidence.json)
- **Generic segmentation training.** The compact U-Net reached .360 foreground IoU on 96 held-out COCO images. ONNX reproduced the PyTorch mask decisions on those inputs at batch sizes 1 and 4. [Evidence J](docs/research/phase10/evidence.json) · [Export evidence](docs/research/phase8/export.json)
- **Local API responsiveness.** Optional CPU offload reduced health p95 from 156.35 to 14.59 ms on a generic detector fixture. Inline remains the application default. [Evidence K](docs/research/phase10/evidence.json)

## Installation and first run

Use Python 3.11. The bundled app runs offline after installation. On Windows PowerShell:

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-runtime.txt
$env:FACEFIND_DEFAULT_PIPELINE = 'yunet_sface'
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
~~~

On macOS or Linux create the environment with `python3.11 -m venv .venv`, use `.venv/bin/python`, and set `export FACEFIND_DEFAULT_PIPELINE=yunet_sface`. The quick start and bundled container explicitly select YuNet + SFace. Without that override, the app requests SCRFD + AdaFace and falls back to YuNet + SFace if the optional bundle is unavailable. Open [the local app](http://127.0.0.1:8000/). Use Gallery to enroll authorized references and resolve review items, then use Analyze and optionally Evaluation Studio. For the optional bundle, follow the separate InsightFace `--no-deps` installation instructions. [Operations](docs/OPERATIONS.md) · [Optional model setup](ARCHITECTURE.md#reproducibility)

## Architecture and technology

FastAPI and Uvicorn serve a modular vanilla JavaScript interface. OpenCV and Pillow handle image preprocessing and annotation. The bundled CPU path uses YuNet and SFace; the optional SCRFD + AdaFace bundle uses its separately installed runtime and model assets. An in-memory gallery belongs to the active model bundle and is cleared on worker restart. Only the browser's independent evaluation workspace owns the submitted truth.

~~~mermaid
flowchart LR
    UI["Local browser"] --> API["Bounded FastAPI intake"]
    API --> Vision["Decode, detect, align, encode"]
    Vision --> Gallery["Gallery scores and fixed decision rules"]
    Gallery --> Result["Annotated image and result rows"]
    Result --> Studio["Independent Evaluation Studio"]
    Truth["Authorized ground truth"] --> Studio
~~~

[Architecture decisions](ARCHITECTURE.md#architecture-decision-records) · [Ten system and research diagrams](docs/architecture/ROADMAP_DIAGRAMS.md) · [Archived application screenshots](docs/screenshots/README.md)

## Research paths

| Capability | Entry point and evidence |
| --- | --- |
| CPU inference and multi-pass detection | [Phase 1](docs/research/PHASE1_CPU_INFERENCE.md) · [Phase 2](docs/research/PHASE2_ADVANCED_DETECTION.md) |
| Offline generic video, scheduling and temporal evaluation | [Phase 3](docs/research/PHASE3_VIDEO_TRACKING.md) · [Phase 4](docs/research/PHASE4_ROBUST_VIDEO_ANALYTICS.md) |
| Visual quality, calibration and object postprocessing | [Phase 5](docs/research/PHASE5_QUALITY_CALIBRATION.md) · [Phase 6](docs/research/PHASE6_GLOBAL_ASSIGNMENT.md) |
| External domain evaluation and repeatability | [Phase 7](docs/research/PHASE7_ADVANCED_EVALUATION.md) |
| PyTorch CNN classification and U-Net segmentation | [Phase 8](docs/research/PHASE8_PYTORCH_VISION_TRAINING.md) |
| Local runtime reliability and container | [Phase 9](docs/research/PHASE9_PRODUCTION_ENGINEERING.md) · [Operations](docs/OPERATIONS.md) |
| Final evidence and portfolio | [Research report](docs/research/FINAL_RESEARCH_REPORT.md) · [Interview guide](docs/portfolio/INTERVIEW_GUIDE.md) · [Resume wording](docs/portfolio/RESUME_BULLETS.md) |

The [local demos](docs/portfolio/DEMONSTRATIONS.md) have commands for vehicle tracking, generic ONNX inference, confidence metadata and the static application. Test and reproduce in the pinned training and optional research environments as directed by the relevant protocol.

## Verification

~~~powershell
python -m pytest -p no:cacheprovider -q tests scripts/evaluation -rs
node --experimental-default-type=module --test tests/*.mjs
python -m scripts.evaluation.verify_roadmap
~~~

For the complete optional integrations, prepare the Phase 4 assets and documented environment. The plain roadmap check verifies the published evidence packages and bundled models. Use `verify_roadmap --local` to check an exact copy of the audited local artifacts and weights, including historical file bytes and line endings. Use the Phase 8 evaluation and export steps to assess a fresh retraining. [Evidence registry](docs/research/phase10/evidence.json) · [Phase 8 reproduction](docs/research/PHASE8_PYTORCH_VISION_TRAINING.md#reproduction)

## Scope, rights and privacy

FaceFind serves one trusted local operator. Use only authorized reference and group images and handle exports according to their sensitivity. Generic track IDs reset each run. The application does not collect remote biometric data. KITTI and COCO findings apply to selected subsets. Model pretraining overlap, longer recordings, multiclass temporal stability and performance across hardware remain unresolved. The bundled model notices cover their respective upstream distributions. Consult the repository owner for application code redistribution rights. [Source and checkpoint terms](models/face/MODEL_LICENSES.md) · [Model governance](docs/research/MODEL_GOVERNANCE.md) · [Operations](docs/OPERATIONS.md)

The project used AI coding assistance. [Collaboration record](AI_COLLAB.md) · [Historical technical presentation](docs/presentation/README.md)
