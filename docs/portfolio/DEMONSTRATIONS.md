# Local demonstration workflows

Run from the repository root. Keep generated media under the ignored benchmark directories. The recorded public-data images are generic objects. The static application demonstration uses your own authorized references.

## Bundled static application

~~~powershell
python -m pip install -r requirements-runtime.txt
$env:FACEFIND_DEFAULT_PIPELINE = 'yunet_sface'
python -m uvicorn app:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
~~~

Open [the local interface](http://127.0.0.1:8000/). Select authorized images in Gallery, review any ambiguous reference, analyze an authorized group photograph, then inspect the JPEG and CSV. Supply independent ground truth to score the frozen result in Evaluation Studio. Recent local container smoke covers startup and preview. Browser workflow screenshots and sealed historical validation apply to the [archived release](../verification/RELEASE.md).

## Generic detections and anonymous tracking

Prepare the Phase 4 [NanoDet checkpoint and recorded asset](../research/PHASE4_ROBUST_VIDEO_ANALYTICS.md#reproduction). The CLI outputs a JSON summary and can write a new annotated video. Use a new output path on each repeat.

~~~powershell
$assets = (Resolve-Path 'data/private/evaluation/phase4_assets').Path
python -m video_tracking "$assets/rush.webm" --detector nanodet --checkpoint "$assets/nanodet.onnx" --classes car --max-frames 7
python -m video_tracking "$assets/rush.webm" --detector nanodet --checkpoint "$assets/nanodet.onnx" --classes car --tracker sort --high-score .35 --low-score .10 --interval 1 --max-frames 80 --annotated data/benchmarks/portfolio-sort.avi
~~~

The first command is the verified default-schedule integration smoke. The second demonstrates an explicitly selected association mode on a local clip. Use the [KITTI protocol](../research/PHASE7_ADVANCED_EVALUATION.md#reproduction) for the corresponding ecological evaluation. IDs reset per run.

## PyTorch classification and segmentation

Prepare the sample and train the local models with the [Phase 8 procedure](../research/PHASE8_PYTORCH_VISION_TRAINING.md#reproduction). The following picture is one licensed, held-out COCO sample listed in the manifest. Export and inference use generic research weights.

~~~powershell
$phase8 = 'data/benchmarks/phase8'
$img = "$phase8/images/000000463406.jpg"
python -m generic_vision.export predict "$phase8/exports/classification.onnx" $img classification
python -m generic_vision.export predict "$phase8/exports/segmentation.onnx" $img segmentation --mask "$phase8/portfolio-mask.png"
~~~

Classification emits a class name and four raw logits. Segmentation writes a binary PNG at the source raster size and prints its width and height. The Phase 8 evaluation also retains examples, truth and prediction masks, overlays and photo attribution in the local examples directory. [Verified integration outputs](../research/phase9/regression.json)

## Confidence-only calibration research

Use the optional research environment. The command applies the frozen confidence-only Platt map to an example scalar and prints separate fields. The score remains usable for the same candidate-retention policy.

~~~powershell
python -c "from visual_quality.artifacts import load_frozen; from visual_quality.calibration import calibrate; from visual_quality.models import as_logits; import numpy as np; p=load_frozen('docs/research/phase5/frozen.json'); print(dict(raw_confidence=.35, estimated_correctness=float(calibrate(p['calibration']['raw']['platt'], as_logits(np.array([.35])))[0])))"
~~~

The transformed number is a correctness estimate fitted on the Phase 5 setting. [Held-out calibration and transfer](../research/PHASE7_ADVANCED_EVALUATION.md#calibration-transfer)

## Verification and local Docker

~~~powershell
$assets = (Resolve-Path 'data/private/evaluation/phase4_assets').Path
$env:FACEFIND_PHASE4_ASSETS = $assets
$env:PYTHONPATH = Join-Path $assets 'portable'
python -m pytest -p no:cacheprovider -q tests scripts/evaluation -rs
node --experimental-default-type=module --test tests/*.mjs
python -m scripts.evaluation.verify_roadmap --local
docker build -t facefind-phase9:runtime .
docker run --rm --read-only --tmpfs /tmp:rw,nosuid,noexec,size=128m --cpus 2 --memory 1g -p 127.0.0.1:8000:8000 facefind-phase9:runtime
~~~

The complete suite requires the training and research packages. See [Operations](../OPERATIONS.md) for profile and resource details. The [evidence registry](../research/phase10/evidence.json) records specific archived verification and reproduction commands.
