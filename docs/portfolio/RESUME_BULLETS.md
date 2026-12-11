# Resume and portfolio wording

Use one set as a starting point and retain the scope of the underlying study. The numerical evidence is indexed by experiment ID in the [registry](../research/phase10/evidence.json).

## A. Sentinel Technologies — AI / Computer Vision Engineer Intern

- Built and evaluated a local Python/OpenCV vision project with offline object detection, anonymous vehicle tracking, and separate PyTorch classification and segmentation workflows.
- Trained a compact PyTorch U-Net on 384 generic COCO images and measured .360 foreground IoU on a source-disjoint 96-image test subset. Validated ONNX CPU mask parity. Evidence J and the [export artifact](../research/phase8/export.json).
- Compared greedy IoU and SORT on labeled windows from 21 KITTI recordings. SORT gained 5.27 IDF1 percentage points, with a simultaneous 95% interval of +1.38 to +10.21 points. Evidence F.

## B. Machine Learning Engineer Intern

- Implemented split manifests, seeded data loading, synchronized mask augmentation, early stopping and resumable PyTorch training for two generic vision tasks.
- Evaluated scratch, frozen and fine-tuned encoders using validation-only model selection. Reported the fine-tuned classifier's 42/96 held-out score alongside the scratch model's 49/96. Evidence I.
- Exported trained generic models to ONNX and verified batch-1 and batch-4 ranking and mask parity. [Export artifact](../research/phase8/export.json)

## C. Applied AI Engineer

- Connected local Python vision models to a browser workflow with independent ground-truth review and auditable result exports.
- Evaluated detection confidence on labeled road imagery. Confidence-only calibration reduced Brier loss from .06743 to .04841 while preserving ranking on the KITTI cohort. Evidence G.
- Built and smoke-tested a non-root, loopback-only container with explicit liveness and model readiness.

## D. ML Systems Engineer

- Designed a bounded image processing path with multipart resource limits, CPU session reuse, serialized model access and cancellation-safe optional worker execution.
- Measured inline and offloaded API scheduling on a pinned generic workload. Health p95 fell from 156.35 to 14.59 ms while analysis p95 rose from 696.16 to 733.96 ms. Evidence K.
- Automated artifact integrity checks and preserved historical results through an evidence registry and portable verification command.

## E. Research-oriented computer vision

- Designed source-disjoint protocols for generic detection, tracking, confidence calibration and PyTorch training.
- Used paired sequence bootstrapping with simultaneous intervals to quantify SORT transfer to a named KITTI subset. Evidence F.
- Published negative results for learned confidence transfer, increased score floors and validation-selected cross-task fine-tuning. Evidence G, H and I.

## Sentinel Technologies JD coverage

| Requirement supplied | Repository evidence | Coverage |
| --- | --- | --- |
| Computer vision, image processing | Decode geometry, resize, color and masks | Demonstrated |
| OpenCV and Python | Runtime pipelines, generic detector, image preprocessing and evaluation | Demonstrated |
| PyTorch or TensorFlow | PyTorch models, objectives, optimization and export | PyTorch demonstrated |
| Model training and evaluation | Frozen splits, validation selection, resumable supervised CNN and U-Net training | Demonstrated on a small cohort |
| Object detection | Historical face detection plus generic NanoDet studies | Evaluation and integration demonstrated |
| Image classification | Generic four-class CNN, confusion and transfer ablations | Demonstrated on a custom COCO subset |
| Image segmentation | Binary object masks, compact U-Net, held-out IoU/Dice | Demonstrated at a small raster |
| Object tracking and video analytics | Anonymous generic tracking, TrackEval, scheduling and motion | Demonstrated on controlled clips and one external driving domain |
| Optimization | CPU timing, batching trade-offs, ONNX CPU inference and optional offload | Local evidence |
| Real-world datasets | Licensed selected COCO and KITTI cohorts | Genuine subset evidence |

The strongest skills are controlled vision evaluation, OpenCV/Python integration and reproducible small-model training. Partial coverage includes external transfer, CPU performance across hardware and deployment to one local workstation. GPU training, TensorFlow, public deployment, complete official benchmark performance and multi-camera identity workflows are outside this portfolio. Keep the public claims at the measured scope. [Final report](../research/FINAL_RESEARCH_REPORT.md) · [Governance](../research/MODEL_GOVERNANCE.md)

**AI assistance disclosure.** FaceFind was developed with AI coding assistance. Describe the experiments and implementation decisions you can explain and demonstrate. Credit the collaboration and upstream work. [Collaboration record](../../AI_COLLAB.md)
