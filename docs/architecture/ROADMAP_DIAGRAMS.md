# FaceFind architecture walkthrough

The production application is a single local process with optional model bundles. The other diagrams show separately invoked research programs. Gallery state has no dependency on any of the generic workflows.

## 1. Static application — local runtime

~~~mermaid
flowchart LR
    Browser["Browser gallery and analysis workspaces"] --> API["Loopback FastAPI"]
    API --> Gate["Multipart bounds, oriented decode"]
    Gate --> Face["Face detector, alignment, embedding"]
    Face --> Match["Gallery score, margin and duplicate rules"]
    Match <---> Gallery["Process-local gallery by bundle"]
    Match --> Response["Annotated JPEG and result rows"]
    Response --> Studio["Browser Evaluation Studio"]
    Truth["Independent annotations"] --> Studio
~~~

## 2. CPU inference — runtime and opt-in profiling

~~~mermaid
flowchart LR
    Decode["Validated image"] --> Detect["Persistent CPU detector session"]
    Detect --> Align["Aligned face crops"]
    Align --> Encode["Persistent CPU embedder, batch cap 1"]
    Encode --> Match["Existing matcher"]
    Decode -.-> Trace["Opt-in request-stage spans"]
    Encode -.-> Trace
    Trace --> Offline["Benchmark JSON and latency figures"]
~~~

## 3. Detection strategies — optional research modes

~~~mermaid
flowchart LR
    Raster["Working raster"] --> Plan["Single, multiscale, tile or adaptive plan"]
    Plan --> SCRFD["Shared dynamic CPU graph in research modes"]
    SCRFD --> Map["Unpad and map coordinates"]
    Map --> Merge["Cross-pass overlap suppression"]
    Merge --> Heldout["Frozen detector and compatibility evaluation"]
~~~

## 4. Anonymous generic video — offline CLI

~~~mermaid
flowchart LR
    Video["Local video or observation cache"] --> Schedule["Frame reader and fixed detection interval"]
    Schedule --> Detector["NanoDet, cached or procedural detections"]
    Detector --> Associate["Greedy IoU or optional tracker"]
    Motion["Optional background similarity fit"] -.-> Associate
    Associate --> Events["Temporary track IDs and observed/predicted boxes"]
    Events --> Temporal["Optional bounded category aggregation"]
    Temporal --> Report["Local timing summary and optional annotated video"]
~~~

## 5. Visual quality — independent calibration research

~~~mermaid
flowchart LR
    Image["Generic pixels and emitted detections"] --> Features["Image, crop and detector features"]
    Truth["Independent boxes and classes"] --> Label["Correctness outcomes from IoU and class"]
    Features --> Fit["Train model, validate, fit calibration on separate fold"]
    Label --> Fit
    Fit --> Frozen["Frozen probability maps"]
    Frozen --> Eval["Brier, reliability and selective risk"]
~~~

## 6. Object postprocessing — independent geometry research

~~~mermaid
flowchart LR
    Candidates["Shared pre-NMS candidate rows"] --> Suppress["Native, hard, Soft-NMS and DIoU arms"]
    Suppress --> Operating["Confidence-ordered operating evaluation"]
    Truth["Ground-truth geometry"] --> Operating
    Candidates --> Match["Separate candidate assignment benchmarks"]
    Truth --> Match
~~~

## 7. Classification training — experimental generic model

~~~mermaid
flowchart LR
    Manifest["Frozen COCO split manifest"] --> Train["Train DataLoader and augmentation"]
    Train --> Encoder["Compact encoder, scratch or cross-task transfer"]
    Encoder --> Linear["Spatial pool and linear class head"]
    Linear --> CE["Cross-entropy and optimizer"]
    CE --> Val["Validation macro F1 selects checkpoint"]
    Val --> Test["Held-out scoring and ONNX export"]
~~~

## 8. Segmentation training — experimental generic model

~~~mermaid
flowchart LR
    Mask["Polygons to categorical masks"] --> Transform["Synchronized image-mask geometry"]
    Transform --> Down["Encoder and downsampling"]
    Down --> Up["Decoder and upsampling"]
    Down -.->|skip tensors| Up
    Up --> Loss["Foreground logits, BCE and optional Dice"]
    Loss --> Val["Validation foreground IoU selects checkpoint"]
    Val --> Test["Held-out mask metrics, examples and ONNX"]
~~~

## 9. Reliability and deployment — local production profile

~~~mermaid
flowchart LR
    Client["Trusted local browser"] --> Boundary["Origin and Host boundary"]
    Boundary --> Lock["Single POST admission lock"]
    Lock --> Inline["Inline CPU default"]
    Lock -.-> Worker["Optional worker for preview and analysis"]
    Boundary --> Health["Process liveness and model readiness"]
    Lock --> Timing["Request IDs, lock-wait timing, optional safe events"]
    Container["Loopback-published bundled container"] --> Boundary
~~~

## 10. Evaluation infrastructure — offline evidence

~~~mermaid
flowchart LR
    Rights["Source rights, hashes and frozen protocol"] --> Raw["Matched inputs and candidate cache"]
    Raw --> Score["Independent scoring and resampling"]
    Rights --> Direct["Separate direct inference timings"]
    Score --> Gate["Promotion criteria"]
    Direct --> Gate
    Gate --> Evidence["Machine-readable artifacts and checksum registers"]
    Evidence --> Registry["Consolidated claims and provenance"]
~~~

The supported boundaries exclude public deployment, remote biometric collection and identity tracking across recordings. [Architecture decisions](../../ARCHITECTURE.md#architecture-decision-records) · [Model governance](../research/MODEL_GOVERNANCE.md)
