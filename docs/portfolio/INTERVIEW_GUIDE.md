# FaceFind interview guide

## 30-second introduction

“FaceFind is a local computer vision application and evaluation project. The image app supports authorized group-photo workflows, with an independent browser tool to verify results. I also worked on generic object detection and tracking, and trained separate PyTorch classification and segmentation models. I can explain how source-disjoint evaluation, CPU measurements and promotion gates shaped which options stayed experimental.”

## 90-second technical explanation

“A browser sends bounded multipart requests to a local FastAPI process. The backend validates and orients the image, reuses a detector and embedder, and matches against the current in-memory gallery. The response contains the annotated image and structured rows. Evaluation Studio freezes that response and pairs it with separate truth.

“The generic video CLI has its own state. It schedules detections and associates boxes with anonymous IDs inside one clip. I compared association methods on procedural data and frozen KITTI windows with TrackEval and paired uncertainty. SORT passed the KITTI-specific gate and stayed opt-in globally.

“For training, I used licensed COCO polygons to build a custom source-disjoint object cohort. I trained a CNN and a compact U-Net in PyTorch, froze choices on validation, and exported both to ONNX. The fine-tuned classifier ranked highest on validation and did worse than scratch on test. That was a useful check on model selection. I also measured optional CPU offload inside the existing single-request lock and verified the bundled container locally.”

## Walkthrough and trade-offs

Follow the [architecture diagrams](../architecture/ROADMAP_DIAGRAMS.md) from local HTTP intake to app output, then trace the independent CLI, training and evaluation paths. Describe how the detector coordinate frame flows into overlays, why gallery state has one owner, and why track IDs are clip-local. Use the [benchmark registry](../research/phase10/evidence.json) when quoting numbers. The [final report](../research/FINAL_RESEARCH_REPORT.md) explains which alternatives failed, why they remain available for study, and the unresolved external-validity questions.

## Technical questions and answers

1. **How is recognition distinct from detection?** Detection finds spatial boxes. Recognition compares embeddings after alignment and can reject a candidate. A localization miss prevents recognition from being attempted.
2. **What makes the static task open set?** A photograph may contain people outside the current gallery. The score and top-two margin can result in Unknown. Closed-set Phase 8 classification always chooses one of its fixed classes.
3. **Why use two separable model bundles?** They offer different detector and embedding contracts. A pipeline switch restores state for its own embedding space. Mixing embeddings would invalidate comparisons.
4. **What does EXIF orientation affect?** It changes the coordinate frame. The app orients and bounds the analysis raster before detection, and evaluates boxes in that declared geometry.
5. **Where can OpenCV color bugs occur?** Its ordinary image representation is BGR. The static adapters and generic RGB training transform have explicit channel order. Wrong order can silently reduce accuracy.
6. **Why letterbox detections?** Aspect-preserving resize limits distortion and adds a known offset. Reverse both the scale and offset before comparing to source annotations.
7. **What is IoU?** Intersection area divided by union area for two geometry regions. The annotation protocol determines which pairs and thresholds count.
8. **Why avoid computing detection AP from arbitrary high-score survivors?** A retained score floor can remove recall coverage. FaceFind labels its operating scores and uses official subset evaluators only where configured.
9. **What did multiscale detection gain?** It recovered more small annotations on the screened holdout. Higher FP and resource costs prevented the strongest arm from replacing the single-pass default. Evidence D.
10. **What does a convolution learn?** A shared local kernel responds to visual patterns. Later layers combine spatial and channel evidence. Pooling expands coverage at the cost of detail.
11. **Why does a U-Net use skip connections?** The coarse encoder supplies context, and higher-resolution skips supply spatial detail to the decoder.
12. **What does a segmentation logit mean?** One real score per pixel for the foreground class. Sigmoid yields a probability. For a .5 probability cutoff the equivalent logit boundary is zero.
13. **Why use BCE plus Dice?** BCE measures each valid pixel independently. Soft Dice rewards overlap and counters background dominance. The report compares both objectives at a matched budget.
14. **How are unknown pixels handled?** The loss masks ignored targets, and scoring excludes them before counting. The selected COCO raster preparation itself yields binary categories.
15. **Why nearest-neighbor masks?** Interpolation across label values can invent undefined categories. RGB uses a separate image interpolation rule.
16. **What is the difference between IoU and Dice?** IoU divides true positives by the union. Dice divides twice the intersection by the sum of target and prediction areas. Both need a convention for empty support.
17. **Why is pixel accuracy weak on foreground tasks?** A background-heavy image can reward broad background predictions. The spatial prior had stronger pixel accuracy than the selected U-Net and much weaker foreground IoU.
18. **How do you know transfer actually trained?** Compare checkpoint parameter tensors with their initial values. The fine-tuned encoder changed its parameters. The frozen test also checks BatchNorm state.
19. **Why did the transfer model stay selected after losing on test?** Only validation determined selection. The test result is an independent estimate and provides evidence against expected transfer. Evidence I.
20. **What can the cohort say about class imbalance?** Classification is intentionally balanced, so weighted and macro F1 coincide. It cannot establish field prevalence. Segmentation pixels still have background imbalance.
21. **Why keep training and validation curves?** They expose optimization behavior and explain checkpoint selection. The paused NCHW pilot is labeled exploratory before final test access.
22. **What state does checkpoint resumption need?** Weights, optimizer state, schedule, epoch and fixed data/config provenance. Per-epoch seeds reconstruct sample order.
23. **What does NMS do?** It removes proposals that overlap a higher-score proposal beyond a fixed threshold. Class-aware variants restrict those comparisons by class.
24. **How does Soft-NMS differ?** It attenuates competing scores. The final output floor and ranking can still remove proposals, so compare at matched floors.
25. **Why did raising the score floor fail?** It removed false positives and many true objects. Recall fell past the prior gate in both the earlier COCO comparison and the external panel. Evidence H.
26. **What problem does Hungarian assignment solve?** It chooses a joint minimum-cost one-to-one assignment. Explicit unmatched choices prevent weak or forbidden matches.
27. **What is a Kalman filter doing in SORT?** It predicts state and uncertainty and updates that prediction with a new box observation. The model does not know the object's identity.
28. **How does FaceFind implement SORT?** A constant-velocity box state and gated global IoU association. The same detector inputs are shared by the comparison arms.
29. **How does ByteTrack differ from the local two-stage variant?** The canonical adapter is pinned upstream code. Both use low-score recovery, with different association and implementation details.
30. **What are HOTA, IDF1 and MOTA?** HOTA combines localization-aware detection and association quality, IDF1 measures identity consistency across detections, and MOTA penalizes misses, false positives and switches relative to ground truth.
31. **Why can fewer ID switches be misleading?** If a tracker outputs fewer boxes it has fewer opportunities to switch. Read switches with MOTA, IDF1 and detection support.
32. **What does camera compensation estimate?** ORB matches and RANSAC estimate a background similarity transform. Rejected fits keep the uncompensated prediction. Dominant foreground and parallax can break the assumption.
33. **What role would optical flow play?** It estimates interframe pixel motion and could provide alternate background-motion features. The measured compensation implementation uses feature correspondences instead.
34. **What did the KITTI result justify?** SORT passed the matched local quality and runtime gates on that panel and is a narrowly supported opt-in. Evidence F.
35. **Why keep the global video default?** KITTI is one road domain with short car windows. Other camera motions, densities, categories and longer scenes remain unverified.
36. **What is probability calibration?** A map relates estimated confidence to empirical correctness. A monotone map can improve probability accuracy while retaining rank.
37. **What is Brier loss?** Mean squared error between a probability and its binary label. It depends on both calibration and discrimination. Its denominator is emitted detections in this study.
38. **How is selective risk measured?** It is the incorrect fraction among retained detections. Whole score ties are kept and arms are compared at matched coverage when possible.
39. **Why can a learned reliability model fail under transfer?** Prevalence, domain and score semantics can shift. The KITTI allowlist changes class margin and the model sees a different correctness distribution.
40. **What did ONNX verification cover?** Graph validation, fixed spatial shapes, class rank and pixel parity on the 96 held-out inputs at batch sizes one and four, and measured CPU inference for the validation-selected generic models. [Export artifact](../research/phase8/export.json)
41. **Why can batching hurt latency?** An app adds packing, alignment, synchronous work and memory costs. A batch can reduce model calls while worsening complete request p95. Evidence C.
42. **What is quantization and why is it absent here?** It changes numeric precision and can alter kernel coverage and rankings. Optional biometric derivative rights remain unresolved, and the generic study measured FP32 exports.
43. **How are latency and throughput different?** Latency measures arrival-to-response per operation. Throughput is completions per time window. A queue can increase p95 even when the service completes the same total volume.
44. **How does the worker improve health responsiveness?** Native operations can release the event loop while the lock retains single ownership. Actual analysis throughput did not increase in the measured fixture. Evidence K.
45. **What happens if a worker request is canceled?** The operation drains before the caller releases the native resources and upload. This preserves shared model/session ownership.
46. **Why separate liveness and readiness?** A healthy process can still lack a model bundle. Readiness indicates an initialized engine, while enrollment remains a separate condition for analysis.
47. **What prevents leakage?** Freeze source hashes and splits, reject screened duplicate sources, tune only on development sets, and keep every corrupted variant with the original source.
48. **How should a sequence bootstrap be interpreted?** Resample complete recordings with matched arms. Within-recording temporal dependence stays intact. The interval reflects the observed sample and assumptions.
49. **How would you test reproducibility?** Verify asset and protocol digests, compare same-cache scoring, repeat inference under pinned inputs, and set a documented tolerance for floating-point differences. Keep timings separate.
50. **What does the local container establish?** The bundled model starts as a non-root process, the loopback endpoint passes readiness, and a valid preview is returned. It supplies local packaging evidence.
51. **How are licenses handled?** Verify code, weights, annotation data and photo rights separately. Keep restricted and private assets out of the distributable source and container.
52. **What is the largest limitation to raise first?** Choose one tied to the claim. External video covers one driving domain. Training uses a small custom COCO subset. Runtime timing is mostly one laptop, and public operation was outside the test.

All spoken explanations should reflect the actual contribution, the AI-assisted implementation process and the upstream tools used. [Collaboration record](../../AI_COLLAB.md)
