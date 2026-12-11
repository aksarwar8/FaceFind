# FaceFind roadmap execution

Status is **complete for the verified local Phase 8–10 scope**.

## Baseline

Started from `d63b8999cd2497f487e527a5be7cdce5ee3652c9` with a working tree containing Phase 1–7 work and user files. No applicable `AGENTS.md` was found. The [baseline inventory](roadmap-baseline.json) records Git status, prior evidence, runtime source and model hashes, pinned software, and hardware. The CPU has four physical cores and eight logical processors with about 19.75 GiB RAM. The installed PyTorch build has no CUDA support. Historical acceptance was 247 Python passes, four platform-dependent skips and 14 JavaScript passes.

## Phase 8

- Completed annotation-only feasibility review. COCO train2017 has eligible generic car, train, cat and dog polygons under the selected image licenses. Its labels are already local. The validation partition was too sparse for a balanced independent study.
- Completed frozen acquisition of 560 licensed COCO training-partition sources. Each class contributes 96 train, 20 validation and 24 test sources.
- Running the CPU training suite. Independent scoring and ONNX benchmarking require the validation-selection freeze first.
- Focused Phase 8 tests passed (seven cases). A short CPU layout probe found channels-last materially reduced convolution step time. The incomplete NCHW pilot stays in `data/benchmarks/phase8/exploratory-nchw`. The frozen comparison restarted from epoch one with the same seeds, sources and maximum budgets and a common channels-last layout. No final test data informed the change.
- The two primary segmentation loss runs completed all 14 epochs. Best validation foreground IoU was .2103 for BCE (epoch 9) and .3236 for BCE plus Dice (epoch 10). Their histories and checkpoint hashes are in `data/benchmarks/phase8/runs/*/training.json`. Resolution, augmentation and cross-task arms are in progress.
- Segmentation augmentation and resolution comparisons finished. The 64-pixel no-augmentation BCE+Dice variant reached .3458 validation foreground IoU (epoch 9) and the 80-pixel arm reached .3180 (epoch 10). Scratch/frozen/fine-tuned classifiers and classifier-to-segmentation transfer are the remaining optimization runs.
- The scratch, no-augmentation and frozen classification arms finished. Best validation macro F1 was .5272, .5124 and .4837 respectively. Full encoder fine-tuning and classifier-to-U-Net transfer are still running.
- All nine controlled runs completed and validation selection is frozen. The selected classifier is `cnn_finetune` at epoch 7 (.5342 macro F1), with all 18,296 encoder parameter values changed. The selected segmenter is `unet_noaug` at epoch 9 (.3458 foreground IoU). Final test scoring, model export and complete regressions are running.
- **Accepted for the scoped CPU research study.** Test results, both ONNX exports, visual examples and eight release artifact hashes verified. Regression suite passed 255 Python and 14 JavaScript tests, with four existing skips. External pretrained architectures and GPU training were outside the measured scope. [Phase 8 report](PHASE8_PYTORCH_VISION_TRAINING.md)
- Third-party ImageNet pretrained weights are excluded from this study. Transfer uses a locally trained generic encoder and avoids assuming a framework code license covers its weights.
- Reproduction starts with `python -m generic_vision.data data/benchmarks/phase5/annotations.zip data/benchmarks/phase8`.

## Phase 9

- Identified inline preview and analysis CPU work. Added optional guarded offload, readiness/liveness, sanitized diagnostics and incomplete-client handling. Verified current Starlette already closes failed multipart spools.
- The six paired blocks reproduced generic results exactly. Worker health p95 fell from 156.35 to 14.59 ms, while analysis p95 rose from 696.16 to 733.96 ms. Keep worker optional.
- Started the installed Docker Desktop daemon. The restricted runtime image built and its loopback-only, non-root readiness/preview smoke passed. PyPI scan flagged test- and training-only dependencies, excluded from the container.
- **Accepted for the local scope.** 261 Python and 14 JavaScript tests passed with four existing skips. Generic video and Phase 8 inference smokes passed. Historical and model hashes matched. Hosted CI remains unexecuted. [Phase 9 report](PHASE9_PRODUCTION_ENGINEERING.md)

## Phase 10

- Consolidated twelve evidence entries with exact artifact values, cohort sizes, metric definitions, configurations and commands. Published the final report, overview figure, ten architecture diagrams, rewritten README, demonstrations, interview guide and role-specific resume guidance.
- Repeated the full pinned suite, final SORT demo and local Docker smoke including decoding the returned preview. Verified 151 historical evidence files, 12 existing model assets, all nine trained checkpoints and both exports, final documentation and Git whitespace.
- **Accepted for the verified portfolio scope.** Hosted CI, public deployment, GPU training, broader tracking generalization and unresolved weight rights stay outside the accepted claims. No commits or pushes were made.
- Reproduce the final synthesis into a fresh directory with `python -m scripts.evaluation.consolidate_roadmap data/benchmarks/phase10/portfolio-reproduction`. Run `python -m scripts.evaluation.verify_roadmap --local` to verify the release artifacts. [Final verification](../portfolio/FINAL_VERIFICATION.json) · [Project status](../portfolio/PROJECT_STATUS.md)
