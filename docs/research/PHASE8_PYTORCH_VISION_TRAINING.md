# Phase 8 — PyTorch generic classification and segmentation

This study trains two generic vision heads on a common source-disjoint cohort. It measures improvements over simple color and spatial baselines and examines within-cohort encoder transfer between tasks. The models run in a standalone research package.

## Data and rights

COCO 2017 instance polygons supply both pixel supervision and image-level categories. The local annotation archive covers both public partitions. An annotation-only check found the official validation partition too sparse at the study's license and label filter. The three partitions are therefore custom partitions of COCO train2017. The cohort excludes annotated people, multiple target classes, crowd-format target masks and target area below 4%. Other objects can appear in the background. Foreground is the exact COCO raster union of valid polygons for all instances of the assigned category. All test images are target-present.

| Partition | Car | Train | Cat | Dog | Sources |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 96 | 96 | 96 | 96 | 384 |
| Validation | 20 | 20 | 20 | 20 | 80 |
| Test | 24 | 24 | 24 | 24 | 96 |

COCO annotations are CC BY 4.0. Images carry separate CC BY 2.0 or CC BY-SA 2.0 notices and Flickr provenance. The manifest records source URLs, license IDs, annotation IDs and raster hashes. Source SHA-256 and pHash across all splits screen exact and near duplicates, including mirrored copies. The screen cannot establish independent scene or photographer provenance. The local trained weights and examples stay under the ignored benchmark directory. Examples have per-image provenance sidecars and must carry applicable attribution if shared. The study uses no third-party pretrained weights. [COCO terms](https://cocodataset.org/dataset/termsofuse.htm) · [TorchVision pretrained weight terms](https://docs.pytorch.org/vision/stable/models.html) · [Frozen protocol](phase8-protocol.md)

Oxford-IIIT Pet was a viable classification and segmentation alternative. Its publisher provides breed labels and trimaps under CC BY-SA 4.0, with original image copyrights retained by their owners. It requires roughly 800 MB of downloads and covers pets only. COCO provided existing local labels, individual source acquisition and both vehicle and animal categories. [Oxford-IIIT Pet dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/)

The selected originals total 91,110,351 bytes and derived PNG masks total 1,328,335 bytes. The cohort includes 334 attribution and 226 attribution-share-alike images. No selected pair triggered the declared duplicate screen. The existing annotation archive is a separate prerequisite and is not included in those storage figures.

## Architecture and objectives

~~~mermaid
flowchart LR
    Source["RGB 64 × 64"] --> E1["Two 3 × 3 convs, 8 channels"]
    E1 --> E2["Max pool then two convs, 16 channels"]
    E2 --> E3["Max pool then two convs, 32 channels"]
    E3 --> H["2 × 2 average pool, four class logits"]
    E3 --> D2["Nearest upsample, concatenate, two convs"]
    E2 --> D2
    D2 --> D1["Nearest upsample, concatenate, two convs"]
    E1 --> D1
    D1 --> M["One foreground logit per pixel"]
~~~

Each convolution block uses BatchNorm and ReLU. The deepest encoder feature has a theoretical 32-pixel receptive field before classifier pooling or decoder expansion. The compact U-Net uses skip tensors from both higher resolutions. The alternate 80-pixel arm keeps the same parameter layout. Validation and test use a deterministic resize and RGB scale to [−1, 1]. Training uses synchronized flips and padded crops. Brightness and contrast affect the image only. Masks use nearest-neighbor resizing.

Cross-entropy is the mean of logsumexp of the class logits minus the target logit. Balanced splits use equal example weights. Per-pixel BCE is softplus(z) minus z times y over valid pixels. Dice adds one minus (2 Σpy + 1)/(Σp + Σy + 1) per image, where p is sigmoid of the model logit. The combined objective adds mean BCE and mean soft Dice loss at equal weight. Ignored pixels contribute to neither component. A logit at least zero corresponds to a probability at least .5.

AdamW uses .002 learning rate, .0001 weight decay, batch 16 and cosine annealing over 14 epochs maximum. Early stopping allows six non-improving epochs. Seed 8081 controls initialization, shuffling and augmentation. Validation macro F1 selects the classifiers and pooled foreground IoU selects the segmentation arms. Ties retain the earlier epoch. Transfer reuses a generic encoder trained on the same train sources under different supervision. Frozen encoder parameters and BatchNorm state stay fixed. Fine-tuning updates the encoder. The added pretraining budget is part of these transfer comparisons.

An incomplete NCHW pilot and a CPU-only training-step probe preceded the comparison. The comparable arms ran with the channels-last memory format and three PyTorch CPU threads. No result from the pilot entered held-out scoring.

Classification uses a pooled confusion matrix with truth in rows. Segmentation reports pooled pixel confusion, per-class IoU, supported-class mean IoU, foreground Dice, precision and recall, pixel accuracy, and image-mean foreground and boundary-band IoU. Boundary bands use a 3×3 morphological gradient at evaluation resolution. Undefined divisions are null.

The majority baseline breaks ties by class order. The classical classifier uses a 16-bin histogram per RGB channel and the nearest train-class mean in squared Euclidean distance. The segmentation controls label every pixel foreground or threshold the train-average mask at .5. These controls are particularly informative on a target-present cohort, because an all-foreground mask earns credit proportional to the object area.

## Held-out results

| Classifier | Best val macro F1 | Epoch | Test accuracy | Test macro and weighted F1 |
| --- | ---: | ---: | ---: | ---: |
| Majority | — | — | .2500 | .1000 |
| Histogram centroid | — | — | .3854 | .3412 |
| Scratch CNN | .5272 | 7 | .5104 | .4901 |
| Scratch CNN without augmentation | .5124 | 13 | .5104 | .4977 |
| Frozen segmentation encoder | .4837 | 9 | .3646 | .3548 |
| Fine-tuned segmentation encoder, selected | .5342 | 7 | .4375 | .4125 |

The validation-selected fine-tuned arm updated all 18,296 encoder parameter values and scored 42/96 on test. Scratch reached 49/96. The fine-tuned accuracy delta was −7.29 points, with a paired class-stratified 95% bootstrap interval of [−17.71, +3.13] points. It recognized only 3/24 dogs, with dog precision .300. The per-class confusion matrix and all outputs are retained. The fixed encoder preserved its parameter tensors and the unit test verifies that BatchNorm buffers stay fixed. Classifiers have 18,812 total parameters, of which the frozen arm updates only 516. The validation-selected model remains the exported model.

| Segmenter | Best val foreground IoU | Epoch | Test foreground IoU | Test foreground Dice | Test mIoU |
| --- | ---: | ---: | ---: | ---: | ---: |
| All foreground | — | — | .2155 | .3545 | .1077 |
| Train spatial prior | — | — | .1086 | .1960 | .4472 |
| U-Net BCE | .2103 | 9 | .2458 | .3946 | .5095 |
| U-Net BCE+Dice | .3236 | 10 | .3616 | .5311 | .5579 |
| U-Net BCE+Dice without augmentation, selected | .3458 | 9 | .3598 | .5292 | .5587 |
| U-Net BCE+Dice at 80 pixels | .3180 | 10 | .3349 | .5018 | .5402 |
| Classifier encoder transfer | .3164 | 8 | .3353 | .5022 | .5387 |

The selected U-Net has 29,921 parameters. It achieved .5045 foreground precision, .5565 recall, .7867 pixel accuracy and .1107 image-mean boundary-band IoU. The spatial prior had higher pixel accuracy (.7912) and much lower foreground overlap (.1086). The no-augmentation versus augmented BCE+Dice foreground IoU change was −.0017, with a paired class-stratified interval of [−.0253, +.0212] over 2,000 draws. Pretraining and higher resolution did not win the validation gate. The retained overlays show a train at .7784 foreground IoU and a missed cat with an empty predicted mask. The evidence establishes functional training and CPU export on this small, target-present cohort. Broader domain, native-resolution detail, multi-label classification and open-world empty-mask behavior remain unverified. [Held-out metrics and per-image diagnostics](phase8/heldout.json) · [Classifier curves](phase8/classification-curves.svg) · [Segmentation curves](phase8/segmentation-curves.svg)

## ONNX and CPU verification

Both opset 17 graphs passed the ONNX checker. On all 96 inputs, dynamic batches of 1 and 4 preserved classification ranking and binary mask decisions exactly. Maximum absolute logit error was 1.19 × 10⁻⁶ for classification and 8.94 × 10⁻⁶ for segmentation.

| Selected model | PyTorch bytes | ONNX bytes | ONNX cold ms | PyTorch p50 / p95 ms | ONNX p50 / p95 ms | ONNX images/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fine-tuned CNN | 87,725 | 78,164 | 164.94 | 15.62 / 189.42 | 1.70 / 7.02 | 350.8 |
| U-Net without augmentation | 138,653 | 127,422 | 44.45 | 15.87 / 28.34 | 2.80 / 5.14 | 319.9 |

The timings are model-only passes over prepared evaluation tensors on a Windows Intel i5-1155G7 with three CPU threads. Cold PyTorch load was 63.73 ms and 68.80 ms respectively. Both runtimes and models shared the process peak of 314.16 MiB. Sequential backend measurements on a shared host are descriptive. Quantization was outside the comparison. [Export results and hashes](phase8/export.json)

**Acceptance.** The scoped CPU training study passed. Both independent tasks, nine controlled runs, resumption, held-out evaluation, output examples and ONNX parity were verified. The complete suite passed 255 Python tests and 14 JavaScript tests with four existing platform skips. GPU training and external pretrained-weight comparisons were outside the measured scope. [Regressions](phase8/regression.json) · [Artifact checksums](phase8/checksums.json)

## Reproduction

Run in Python 3.11. A CUDA run requires an independently verified compatible PyTorch build and deterministic cuBLAS workspace.

~~~powershell
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-training.txt
$phase8 = 'data/benchmarks/phase8'
python -m generic_vision.data data/benchmarks/phase5/annotations.zip $phase8
python -m generic_vision.train $phase8 "$phase8/runs"
python -m generic_vision.evaluate $phase8 "$phase8/runs" "$phase8/heldout.json" --examples "$phase8/examples"
python -m generic_vision.export export $phase8 "$phase8/runs" "$phase8/exports"
~~~

On a clean setup, acquire the annotation ZIP from the COCO project using its [Phase 5 acquisition command](PHASE5_QUALITY_CALIBRATION.md#reproduction). The Phase 8 preparer checks its SHA-256. The training entrypoint restores optimizer, schedule, weights and epoch history with `--resume`. For GPU reproduction set `$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'` before running the training command with `--device cuda`. Evaluation and export require a frozen validation selection. The example directory contains masks and overlays for the lowest and highest test foreground IoU of the selected segmentation model.
