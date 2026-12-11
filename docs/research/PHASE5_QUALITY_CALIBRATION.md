# Phase 5 · Image quality and confidence calibration for generic detections

## Research questions

1. Which interpretable image and crop features respond to specific degradations, and how much do they change with raster scaling alone?
2. Can those features estimate whether an emitted NanoDet box is correctly localized and classified on an unseen source image?
3. Does supervised calibration improve probabilities separately from ranking, and does a learned ranking reject more errors at comparable coverage?
4. Does a small neural model improve enough over logistic regression and raw confidence to justify its runtime and deployment cost?

The predefined protocol governs dataset membership, development selection, calibration isolation, held-out metrics and promotion gates. The Phase 5 code uses the existing generic detector and has a separate entry point for optional metadata. The Phase 4 references remain canonical ByteTrack IDF1 .8943, MOTA .8777 and official HOTA .7871 on the procedural replay, plus 7.90 FPS for NanoDet + greedy on the limited recorded pilot. The video CLI remains greedy IoU at interval 1. [Frozen protocol](phase5-protocol.md) · [Phase 4](PHASE4_ROBUST_VIDEO_ANALYTICS.md)

## Image and crop features

Inputs are nonempty BGR or grayscale arrays, either uint8 divided by 255 or finite floating point in [0,1]. Color uses normalized OpenCV luminance with BGR weights (.114, .587, .299). Global and crop pixel features use the original evaluated raster. For crops, round top-left down and bottom-right up, intersect with the raster, and calculate statistics in that integer region. An entirely outside crop has zero dimensions and zero pixel features. A one-pixel or constant patch gives zero edge and contrast measures. Invalid shape, dtype, range or nonfinite values raise a validation error. Image and crop features share the following definitions. Bars denote pixel means and population standard deviations use the full raster or crop.

| Feature | Definition |
| --- | --- |
| Variance of Laplacian | Population variance of the four-neighbor Laplacian with OpenCV reflected borders. |
| Gradient magnitude | Mean of sqrt(Gx² + Gy²), where Gx and Gy are reflected-border 3×3 Sobel derivatives divided by eight. |
| Tenengrad | Mean of Gx² + Gy², retaining energy independently of edge orientation. |
| Gradient anisotropy | sqrt((mean Gx² − mean Gy²)² + 4(mean GxGy)²) / mean(Gx² + Gy²), set to zero when energy ≤1e−12. A directional texture also raises this statistic. |
| Exposure and global contrast | Mean luminance, luminance population SD, fraction ≤.05 and fraction ≥.95. The SD serves as global RMS contrast. The upper fraction indicates near-white luminance clipping. |
| Percentile contrast | Linear-interpolated P90 luminance minus P10. |
| Local contrast | Mean 7×7 reflected-border local RMS contrast, sqrt(max(0, local mean(Y²) − local mean(Y)²)). |
| Noise proxy | 1.4826 × median absolute deviation of the luminance residual Y − median3×3(Y). Texture and quantization influence this residual. |
| JPEG block proxy | Mean absolute adjacent difference across eight-pixel grid boundaries minus mean across other boundaries, averaged across usable axes. The crop origin can shift the original JPEG grid. |
| Geometry | Raster width and height, integer crop width and height, continuous in-raster XYXY area divided by raster area, and a flag for an edge at or beyond the image boundary. NanoDet boxes are already clipped, so this flag measures contact with the image boundary. |
| Detector output | Raw maximum allowed class score and difference between the two highest allowed class scores. Use zero margin when fewer than two scores are available. The study adapter always emits six scores. |

Native resize audit resamples each test original to .25×, .50×, 1× and 1.50×. Controlled resolution instead decimates and interpolates back to the original footprint. Motion and defocus sensitivity are measured through controlled motion and Gaussian families. Anisotropy and derivative energies are proxies tied to scene texture. No general blur threshold or blind motion-versus-defocus classifier is selected.

## COCO sources and synthetic interventions

Use object annotations from COCO 2017 validation, licensed CC BY 4.0 by the COCO Consortium. Image usage is specific to each source. The manifest records Flickr origin, source URL, license ID and URL, dimensions and local SHA-256. Selection allows ID 4, Attribution (91 sources), and ID 5, Attribution-ShareAlike (53 sources). Both permit adaptation subject to their terms. Original JPEG bytes remain in the ignored dataset directory. The deliverable contains provenance and numeric observations, and the plots contain aggregate values. Images with an annotated person or crowd in the allowed object classes were excluded as specified in the protocol. The cohort was screened through annotation metadata. [COCO terms](https://cocodataset.org/dataset/termsofuse.htm) · [Source manifest](phase5/manifest.json) · [Frozen NanoDet export](https://huggingface.co/opencv/object_detection_nanodet/tree/5bfd47077350a726ad440dd7bd1e1e35e8ebcfb2)

The fixed source seed is 5050. The planned 40-per-class quota and transport-heavy allowlist were revised after the license and person-annotation census found only six eligible bicycle sources. The final quota is 24 source images per anchor across dog, cat, car, clock, bottle and keyboard, allocated rarest dog first to reserve enough eligible sources. This revision preceded any development or test detector output. The final split is **54 train, 24 development, 30 calibration and 36 test**. A source appears once in the manifest, though it may contain multiple allowlisted categories. Byte hashes do not cross splits. No source pairs fell within Hamming distance six on the 63-bit low-frequency pHash audit. Near-duplicate checks are approximate.

| Intervention | Levels 1 / 2 / 3 | Method |
| --- | --- | --- |
| Gaussian blur | .8 / 2 / 5 px | Isotropic Gaussian SD, mild to broad blur. |
| Motion blur | 5 / 13 / 25 px | Rasterized normalized line, seeded direction uniform on [0, π). Motion is held out from every fitting stage. |
| Reduced resolution | .65 / .35 / .15× | Area downsample followed by bilinear upsample to the original footprint. |
| Underexposure | .75 / .50 / .25× | Multiply raster values, round and clip. |
| Overexposure | 1.25 / 1.65 / 2.25× | Multiply and clip highlights to 255. |
| Reduced contrast | .80 / .55 / .30× | Scale intensity differences about 127.5. |
| Gaussian noise | 5 / 15 / 35 | Independent per-channel Gaussian SD in 8-bit levels, followed by rounding and clipping. |
| JPEG compression | 65 / 30 / 10 | Decode an additional lossy JPEG encode. |
| Partial occlusion | .20 / .45 / .70 of each dimension | Place one seeded gray rectangle, approximately 4%, 20% or 49% image-area coverage. Object overlap depends on its position. |

Each transformation changes one factor relative to the original. Severity steps were chosen to span mild, moderate and strong visual effects, with family-specific units. Source ID, family and level hash to a 64-bit RNG seed. All levels retain the same source boxes and classes, so occlusion evaluates detection of annotated objects under obscuration, including objects that may become wholly hidden. The 108 fitting-side sources each contribute 17 variants including their original, for 1,836 observations. The 36 final sources each contribute 28 variants including their original, for 1,008 observations. The original photographs provide genuine-image evidence under their native capture conditions. The remaining 972 held-out observations measure synthetic interventions on those same photographs. An independently annotated genuine-degradation cohort was unavailable. [Variant records](phase5/variants.jsonl)

## Detector and correctness labels

Run the Phase 4 OpenCV Zoo NanoDet-Plus 416 FP32 model on CPU at score floor .10, class-agnostic NMS IoU .60 and capacity 128. Reuse the adapter's letterbox and all postprocessing. Each detection gets its maximum allowed class, with adapter class order breaking ties. For each raster, visit emitted detections from highest to lowest score. Pair each with its best unmatched same-class annotation at IoU ≥.50, breaking IoU ties by annotation ID and score ties by emission order. IoU is intersection area divided by union area for XYXY boxes. One-to-one matches are correct emissions, unpaired emissions are incorrect, and unused annotations are missed objects. Precision is correct divided by emitted. Recall is correct divided by annotated. A second class-agnostic pass measures top-class accuracy among localized pairs. Mean matched IoU and mean best IoU over all emissions have different denominators. The latter assigns zero if there is no truth. A per-detection correctness model cannot estimate reliability for an object that the detector never emitted. An abstention policy can reduce accepted errors and cannot recover missed ground truth.

| Held-out evidence | Images | Correct / emitted | Missed / ground truth | Precision | Recall | Mean matched IoU | Localized class accuracy | Mean confidence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Genuine COCO originals | 36 | 51 / 553 | 21 / 72 | .0922 | .7083 | .7969 | 51 / 53 | .1918 |
| Synthetic interventions | 972 | 1,194 / 13,884 | 750 / 1,944 | .0860 | .6142 | .7733 | 1,188 / 1,284 | .1874 |
| Combined | 1,008 | 1,245 / 14,437 | 771 / 2,016 | .0862 | .6176 | .7742 | 1,239 / 1,337 | .1876 |

The 502 original and 12,690 synthetically transformed incorrect emissions include proposals on irrelevant objects, duplicate detections, and boxes that fail class or IoU eligibility. Precision is sensitive to the intentionally low score floor and the six-class projection. Mean best IoU over all emissions is .1842 on originals and .1838 under interventions. At level 3 across corruption families recall drops to .4923 and precision to .0748, while conditional localized class accuracy drops to .8806. The matching denominators therefore expose changes in classification, localization and missed objects that detection confidence alone can hide.

| Intervention | Median corresponding global feature, original → level 3 | Recall level 1 | Recall level 2 | Recall level 3 |
| --- | --- | ---: | ---: | ---: |
| Gaussian blur | Laplacian variance .022761 → .000015 | .7083 | .6250 | .3333 |
| Motion blur | Gradient anisotropy .2008 → .6311 | .6806 | .5278 | .2639 |
| Reduced resolution | Tenengrad .003849 → .000300 | .7083 | .6806 | .4861 |
| Underexposure | Dark fraction .0378 → .2183 | .7222 | .7083 | .6667 |
| Overexposure | Bright fraction .0212 → .4762 | .6944 | .6806 | .5972 |
| Reduced contrast | P90−P10 .7071 → .2117 | .7083 | .7083 | .6806 |
| Gaussian noise | Noise proxy .00648 → .07462 | .7222 | .6528 | .5694 |
| JPEG compression | Block proxy .00066 → .02513 | .7083 | .7222 | .6528 |
| Partial occlusion | Local contrast .0566 → .0288 | .6944 | .5000 | .1806 |

The original recall reference is .7083. Recall under occlusion and strong blur fell most sharply. Some mild conditions recovered a single additional object at the chosen detector operating point. Median Laplacian variance on the same originals was .03627 at .25×, .02874 at .50×, .02276 at native size and .00327 at 1.50×. Small-raster reduction can raise pixel-scale edge energy and interpolation can markedly lower it. The values support resolution-aware measurement and caution against a universal threshold. [Quality versus severity](phase5/figures/quality-severity.svg) · [Detector versus severity](phase5/figures/detector-severity.svg) · [Full detector metrics](phase5/summary.json)

## Logistic regression and PyTorch MLP

Training minimizes mean binary cross-entropy with observed class frequencies. This retains the conditional probability target under the training mixture. No resampling or class weights are applied. Exact class counts, observed prevalence, the PR baseline and class-sensitive endpoints make the imbalance explicit. Each model feature is standardized with training-only mean and population SD, using scale one when SD ≤1e−12. A logistic feature coefficient measures the log-odds change for one training SD, conditional on the other predictors. Collinearity limits causal interpretation. The intercept is free. Logistic L-BFGS minimizes mean softplus(z) − yz plus λ||w||²/2 over slopes only. Development NLL selects λ from .001, .01, .1. The deterministic confidence-free quality rule averages training-only empirical percentile ranks, using favorable directions for crop Tenengrad, crop percentile contrast, and relative box area and reverse directions for dark fraction, bright fraction, and crop noise. Empirical ranks use midpoint ranks on the 101-point training quantile lookup.

Each PyTorch candidate is input → 8 or 16 units → ReLU → one logit. The combined input has 32 scalars and the width-8 and width-16 networks have 273 and 545 parameters respectively. Train full CPU precision with BCEWithLogitsLoss, Adam learning rate .005 and weight decay .001, batch size 128, PyTorch initialization seed 5052 and shuffle seed 5053. Run at most 100 epochs with early stopping after 12 without development BCE improvement of at least 1e−6. Record full-epoch train and development BCE and restore the best weights. Compare width by best development BCE. Test evaluation uses deterministic NumPy forward evaluation of the exported linear layers for both model families, which keeps PyTorch optional at inference. Only independently learned weights and numeric parameters are saved in versioned JSON. The trusted local loader validates numeric shapes, finiteness and calibrator constraints without pickle or arbitrary code execution. [Training curves](phase5/figures/training-loss.svg) · [Frozen parameters and loss histories](phase5/frozen.json)

| Split | Evaluated rasters | Emissions | Correct | Incorrect |
| --- | ---: | ---: | ---: | ---: |
| Train | 918 | 15,777 | 1,193 | 14,584 |
| Development | 408 | 5,763 | 499 | 5,264 |
| Calibration | 510 | 7,339 | 676 | 6,663 |
| Test | 1,008 | 14,437 | 1,245 | 13,192 |

The fitted base rate is 7.56% in training and 8.62% on test. Development NLL was .25138 for raw confidence, .68174 for the deterministic rule, .17635 for combined logistic and .18540 for combined MLP. Combined logistic selected λ=.01. Its largest standardized coefficients were detector confidence +.980, class margin +.332, image height −.299, global Laplacian variance −.214, global noise proxy +.199 and crop percentile contrast +.164. The negative blur-energy coefficient and positive noise coefficient can reflect correlated scene, resolution and detector effects and do not establish the benefit of adding noise. The combined MLP selected width 16 and epoch 2, with .15224 training BCE and .18540 development BCE. The brief optimum is consistent with overfitting risk. Its held-out AUC and Brier both trailed combined logistic.

## Probability calibration and feature ablation

The calibration split is independent of model training, development selection and held-out inference. Platt fits a logistic slope and intercept on the input logit, with .001 L2 on the slope. Detector probabilities are clipped to [1e−7, 1−1e−7] when converting to logits. Temperature scaling applies z/T to compatible logistic and MLP logits and minimizes calibration NLL over log T ∈ [−4,4]. Isotonic pools adjacent monotonic violations over distinct calibration logits and interpolates the resulting monotonic values. It runs only at ≥1,000 calibration emissions, ≥100 per outcome and ≥30 represented calibration sources.

Brier is mean squared probability error and NLL is binary cross-entropy. Expected calibration error is the sample-count-weighted mean absolute difference between predicted probability and empirical accuracy across ten equal-width bins [0,.1), …, [.9,1]. MCE is the maximum gap over occupied bins and is sensitive to small bins. Plot points use within-bin means, with counts in the result artifact. ROC-AUC uses the trapezoidal integral of rank ROC. Average precision is the step-integrated precision–recall AUC. Identical scores enter ranking curves as blocks. Discrimination is score ordering, and calibration concerns numerical probabilities. A model can rank well and give poor probability estimates. [ROC](phase5/figures/roc.svg) · [Precision–recall](phase5/figures/pr.svg) · [Reliability diagrams](phase5/figures/reliability.svg) · [Ablations](phase5/figures/feature-ablation.svg)

| Arm | Accuracy at .5 | ROC-AUC | PR-AUC (AP) | Brier | NLL | ECE | MCE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw detector confidence | .9476 | .9197 | .7294 | .05745 | .24331 | .12601 | .31644 |
| Deterministic quality rule | .5356 | .5946 | .1101 | .24847 | .68993 | .40771 | .55502 |
| Confidence logistic | .9480 | .9197 | .7294 | .04120 | .15538 | .01036 | .13034 |
| Quality logistic | .9138 | .6286 | .1177 | .07859 | .28948 | .01598 | .30398 |
| Combined logistic | .9485 | .9072 | .7220 | .04115 | .15743 | .01332 | .19437 |
| Combined MLP | .9454 | .8873 | .6780 | .04457 | .17115 | .00712 | .10661 |
| Raw confidence + Platt | .9488 | .9197 | .7294 | .04062 | .15241 | .00669 | .12121 |
| Raw confidence + isotonic | .9492 | .9190 | .7031 | .04081 | .15633 | .00751 | .13217 |
| Combined logistic + Platt | .9491 | .9072 | .7220 | .04092 | .15593 | .00664 | .13602 |
| Combined logistic + isotonic | .9487 | .9063 | .7027 | .04111 | .15686 | .00757 | .15635 |
| Combined logistic + temperature | .9485 | .9072 | .7220 | .04121 | .15682 | .00885 | .21538 |
| Combined MLP + Platt | .9449 | .8873 | .6780 | .04469 | .17152 | .00844 | .14167 |
| Combined MLP + isotonic | .9443 | .8857 | .6556 | .04502 | .17124 | .01099 | .13371 |
| Combined MLP + temperature | .9454 | .8873 | .6780 | .04456 | .17116 | .00641 | .08557 |

Calibration support met the predeclared isotonic minimum. As expected, positive Platt slopes and positive temperatures retained the original rankings. Isotonic introduced ties that reduced average precision. Raw + Platt is the strongest simple calibration comparator by NLL and preserves ranking. Confidence-only MLP had the lowest observed Brier of the measured arms (.04057), a difference of .00005 from raw + Platt without improved ordering. Accuracy should be read against .9138 from predicting every emission incorrect at this floor. A small ECE for such a model can coexist with weak ranking and weak Brier improvement.

| Feature group | Logistic ROC / AP | Logistic Brier | MLP ROC / AP | MLP Brier |
| --- | ---: | ---: | ---: | ---: |
| Detector confidence only | .9197 / .7294 | .04120 | .9197 / .7294 | .04057 |
| Blur and sharpness | .5487 / .1004 | .07883 | .5140 / .0953 | .07927 |
| Exposure and contrast | .5722 / .1004 | .07998 | .5585 / .1026 | .08051 |
| Resolution and geometry | .6334 / .1208 | .07863 | .6408 / .1291 | .07919 |
| All image and crop quality | .6286 / .1177 | .07859 | .6023 / .1245 | .08039 |
| Confidence, margin and all quality | .9072 / .7220 | .04115 | .8873 / .6780 | .04457 |

The low image-only ROC and AP show a gap between recognizing image defects and predicting detection correctness. Logistic used the additional features more effectively than the combined MLP, while both lost discrimination relative to confidence alone. Isotonic and temperature illustrate a calibration trade-off, and they leave the high-coverage rejection decision effectively unchanged when ordering is retained.

## Selective prediction

Coverage is accepted emissions divided by all emissions. Selective risk is incorrect among accepted, accepted accuracy is one minus risk, and rejection rate is one minus coverage. Choose the first whole equal-score block reaching or exceeding each target. Store actual coverage, acceptance threshold, correct emissions rejected and incorrect emissions retained. Curves describe ranking on this cohort. Existing detector outputs are returned in their original order, with optional sidecar quality metadata and estimated correctness. [Risk–coverage curves](phase5/figures/risk-coverage.svg)

| Target | Actual coverage, all three | Raw risk / accuracy | Logistic + Platt risk / accuracy | MLP risk / accuracy |
| --- | ---: | ---: | ---: | ---: |
| 100% | 100.000% | .91376 / .08624 | .91376 / .08624 | .91376 / .08624 |
| 95% | 95.006% | .90959 / .09041 | .90945 / .09055 | .90938 / .09062 |
| 90% | 90.005% | .90473 / .09527 | .90488 / .09512 | .90519 / .09481 |
| 80% | 80.003% | .89342 / .10658 | .89446 / .10554 | .89524 / .10476 |
| 70% | 70.001% | .87908 / .12092 | .88066 / .11934 | .88205 / .11795 |

At 90.005% coverage, raw confidence rejects 7 correct detections and retains 11,756 incorrect ones. The logistic candidate rejects 9 correct and retains 11,758 incorrect. MLP rejects 13 correct and retains 11,762 incorrect. The paired 95% interval for logistic risk improvement at the 90% target is [−.00086, .00046]. Rejection rates are the complement of the actual coverages shown. The large error burden at all five operating points reflects the permissive detector floor and the observed correctness prevalence.

## Robustness, computational overhead and disposition

Repeat held-out metrics by native original versus synthetic intervention, withheld motion, severity and emitted class. Category slices follow the predicted class, while detector-by-category recall follows ground truth. Cluster source bootstrap uses 1,000 paired resamples with replacement across source IDs, retaining every selected source's variants and emissions together. Intervals are percentile intervals conditional on the fitted models and this selected cohort. Test distributions are enriched for images with target objects and share several transformed copies of each scene. Frequencies across those copies should not be interpreted as independent examples or as field prevalence.

| Slice | Emissions | Raw ROC / Brier | Combined logistic + Platt ROC / Brier | Combined MLP ROC / Brier |
| --- | ---: | ---: | ---: | ---: |
| Genuine originals | 553 | .9477 / .0560 | .9359 / .0382 | .9050 / .0417 |
| Synthetic variants | 13,884 | .9185 / .0575 | .9060 / .0410 | .8866 / .0447 |
| Withheld motion blur | 1,083 | .8866 / .0690 | .8811 / .0578 | .8710 / .0577 |
| Severity 1 | 4,908 | .9353 / .0577 | .9216 / .0401 | .8999 / .0438 |
| Severity 2 | 4,712 | .9239 / .0583 | .9070 / .0419 | .8934 / .0452 |
| Withheld severity 3 | 4,264 | .8879 / .0564 | .8828 / .0411 | .8621 / .0451 |

On predicted classes the candidate lost the most AUC for bottles (.8320 → .7818 on 4,555 emissions). Keyboard improved slightly (.9523 → .9573 on 2,303). Detector recall was lowest for annotated cars (.4464), followed by dogs (.5357), and highest for clocks (.7946). All six categories were represented during fitting, so transfer to unseen categories remains unmeasured. The paired all-source Brier improvement for the logistic candidate was .01653, 95% interval [.01248, .02053]. The AUC delta was −.01255, interval [−.03103, .00237]. On originals alone the Brier interval stayed positive [.01303, .02337], while the AUC interval covered zero [−.03153, .00296]. The all-source ECE interval for the logistic candidate was [.00577, .02357]. Sparse calibration bins and a cohort of 36 test sources limit precision despite the number of transformed emissions.

| CPU operation | p50 ms | p95 ms | Scope |
| --- | ---: | ---: | --- |
| NanoDet | 93.25 | 210.62 | Per image. Preprocess, forward and decode. |
| Feature extraction | 41.44 | 94.04 | Per image. Global and all emitted-crop features. |
| Confidence + Platt | .0064 | .0066 | Per detection. Logit and Platt on a prepared row. |
| Combined logistic + Platt | .0152 | .0162 | Per detection. Standardize, predict and apply Platt. |
| Combined MLP + Platt | .0433 | .0751 | Per detection. NumPy forward and Platt. |

Measure detector and extraction on 1,008 held-out rasters after one initial warm-up, and model prediction on 250 single preassembled rows per arm. Run on Windows, Intel Core i5-1155G7, Python 3.11, OpenCV 4.10.0.84 and NumPy 1.26.4, with one OpenCV thread and one PyTorch intra-op thread for fitting. Sampling includes workstation load and excludes file I/O and transform creation from latency spans. Train, select and calibrate all arms in 29.38 s wall time, including the optional PyTorch import. The JSON serving payloads for combined logistic + Platt, combined MLP + Platt and raw + Platt occupy 2,771, 13,377 and 132 bytes respectively. The larger frozen research bundle includes 12 model-selection grids, training histories and isotonic support points.

In three alternating fresh-process repeats, the benchmark exercises 36 originals and their strong Gaussian-noise variants. The detector-only maximum peak working set is 149.74 MiB and detector plus features and exported MLP + Platt is 160.73 MiB. The additional peak is 10.99 MiB. The process-wide numbers include interpreter and library imports, and the comparison uses the heavier fitted forward path. [Training timing](phase5/training.json) · [Peak working set](phase5/memory.json)

Keep raw detector confidence and unchanged generic outputs for the existing pipelines. Combined logistic is the predeclared learned candidate and beats the combined MLP. Its calibration lift over raw passes the Brier and ECE gates, but it loses held-out AUC, misses the matched-coverage risk requirement and exceeds the feature latency budget. Score-only Platt gives comparable or better calibration without image features, but this study has no independent annotated genuine-degradation cohort to support promotion. The optional research implementation and frozen evaluation are complete. Promotion remains withheld. [Gate-by-gate decision](phase5/promotion.json) · [Accuracy versus computation](phase5/figures/accuracy-computation.svg)

## Threats to validity

The study covers one model, one operational detection floor, class-agnostic NMS and six allowed classes. Restricting the allowlist changes the score margin and can surface weak secondary category scores. COCO boxes can be noisy or incomplete, small objects have sensitive IoU, and correct labels depend on the .50 threshold, confidence-ordered matching and annotation completeness. The anchor-stratified cohort excludes negative-only images and is small within class, severity and calibration bins. Most training labels correspond to errors, and class mix and error rates may change by domain. Crops are selected from detector output, which itself changes with corruption. Detector training overlap and undocumented near duplicates cannot be fully excluded. Synthetic operations are single-factor approximations and have no temporal component. The source bootstrap gives descriptive uncertainty under the sampled conditions. Independent annotated genuine degradation and hardware transfer remain open.

## Reproduction

Use a fresh directory from the repository root, with Python 3.11, the existing project pins, InsightFace 2.1 and the existing Phase 4 optional assets for its regression checks. PyTorch and Matplotlib are research-only. The annotation archive can be downloaded securely from the COCO S3 endpoint. The NanoDet checkpoint is the pinned Phase 4 file. [Phase 4 setup](PHASE4_ROBUST_VIDEO_ANALYTICS.md#reproduction)

~~~powershell
$py = '.\.venv\Scripts\python.exe'
$root = 'data/benchmarks/phase5_repro'
$assets = (Resolve-Path 'data/private/evaluation/phase4_assets').Path
$model = Join-Path $assets 'nanodet.onnx'
& $py -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install matplotlib==3.10.9
New-Item -ItemType Directory $root | Out-Null
curl.exe -fsSL 'https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip' -o "$root/annotations.zip"
& $py -m scripts.evaluation.phase5_data prepare --root $root
& $py -m scripts.evaluation.phase5_data development --root $root --checkpoint $model
& $py -m scripts.evaluation.phase5_study fit --root $root --frozen "$root/frozen.json" --output "$root/training.json"
& $py -m scripts.evaluation.phase5_data test --root $root --checkpoint $model --freeze "$root/frozen.json"
& $py -m scripts.evaluation.phase5_study score --root $root --frozen "$root/frozen.json" --output "$root/results.json"
& $py -m scripts.evaluation.phase5_memory --root $root --checkpoint $model --frozen "$root/frozen.json" --output "$root/memory.json"
& $py -m scripts.evaluation.phase5_study fit --root $root --frozen "$root/repeat-frozen.json" --output "$root/repeat-training.json"
& $py -m scripts.evaluation.phase5_study score --root $root --frozen "$root/repeat-frozen.json" --output "$root/repeat-results.json"
& $py -m scripts.evaluation.phase5_publish --root $root --destination "$root/published" --repeat-frozen "$root/repeat-frozen.json" --repeat-results "$root/repeat-results.json"
& $py docs/research/render_phase5.py --source "$root/published" --destination "$root/published/figures"
$env:FACEFIND_PHASE4_ASSETS = $assets
$env:PYTHONPATH = (Join-Path $assets 'portable')
& $py -m pytest -p no:cacheprovider -q tests scripts/evaluation -rs
node --experimental-default-type=module --test tests/test_desktop_frontend.mjs tests/test_evaluation_studio.mjs
~~~

For opt-in inference, load the local `frozen.json` with `visual_quality.artifacts.load_frozen`. Run NanoDet through its normal adapter and pass the raster and original detection list to `visual_quality.inference.annotate`. Optionally pass a named fitted model and its calibration mapping from the same artifact. Returned metadata is index-aligned with the supplied detections and contains quality features, with probability estimates when a model is supplied. Rank or reject only in a downstream research analysis.

Independent refitting from the frozen observation cache reproduced the complete fitted JSON byte for byte. Held-out rescoring reproduced the report digest after excluding newly measured prediction timing. A fresh detector replay of 79 observations across one source from each split reproduced transformed hashes, emitted detections and labels. One crop gradient statistic differed by 7.45e−9 across runs. The full held-out metric curves and numbers are available as compressed JSON. [Reproduction checksums](phase5/reproduction.json) · [Observation replay](phase5/observation-replay.json) · [Readable summary](phase5/summary.json) · [Full results](phase5/results.json.gz)

The complete pinned Python suite, including the optional Phase 4 regression asset, passed **215 tests with the four existing skips**. The skips are two Indic shaping fixture cases and two Windows directory-symlink privilege cases. All **14 JavaScript tests** passed. The added Phase 5 tests cover feature calculations and edge cases, deterministic corruption, source isolation, matching, calibration and selective metrics, standardization, model fitting and serialization, and static API and video CLI separation.

