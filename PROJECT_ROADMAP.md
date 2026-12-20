# Project Roadmap

The requested performance figures (competition-style Dice, positive-mask
Dice, classification F1, recall, and false-alarm rate) are experimental
targets, not current results. Preserve the held-out test split until model
selection and thresholds are frozen.

Current aspirational targets: competition-style Dice ≥85%, positive-mask Dice
≥80%, defect-classification macro F1 ≥85%, defect recall ≥90%, and false-alarm
rate on normal images ≤5%. Do not claim them without measured validation/test
evidence.

As of 2026-12-20, Phases 1 and 2 have passed their current acceptance checks.
Phase 3 and the Phase 3.2 optimizer-aware GPU optimization implementation have
passed software/mock verification. The follow-up data-pipeline work adds a
measured profiler, versioned resumable train/validation tile cache,
ground-truth-verified empty-tile sampling, validation cadence controls, and
read-only thermal telemetry. No Phase 3.2 GPU profile, cache build,
optimization benchmark, or full model training has been run; real operation
remains an explicit user-run command.

## Phase 1 — Dataset and evaluation audit

Acceptance:
- Verify image count/readability, annotation coverage, RLE validity, mask
  alignment, class support/areas, overlaps, exact duplicates, and near-duplicate
  split candidates.
- Quarantine malformed annotations; do not convert them into normal examples.
- Use reproducible image-level splits stratified by the complete multi-label
  signature; keep every tile of an image in its split.
- Keep new labels neutral (`class_1`–`class_4`) until their source mapping is
  verified.
- Preserve the original five-class masks and legacy training behavior.
- Recalculate rare-class tile sampling from observed support.

## Phase 2 — Common model framework

Acceptance:
- Provide M01 U-Net++ / ResNet-34, M02 U-Net / EfficientNet-B0, M03 FPN /
  EfficientNet-B0, and M04 DeepLabV3+ / lightweight pretrained encoder.
- Use four independent logits, BCE-with-logits + Dice, AdamW, AMP, gradient
  accumulation, configurable activation checkpointing, learning-rate
  scheduling, and early stopping.
- Save model-specific configs, history, best/last checkpoints, and resumable
  optimizer/scheduler/scaler/RNG state.
- Run real-data CUDA forward/backward smoke tests on the RTX 3050; record
  peak memory, parameter counts, step timing, and compute-based duration
  estimates before any full experiment.
- Establish explicit metric definitions and a full-image overlap evaluator.

## Phase 3 — Central experiment management console

Implementation is complete. `console.py` supports interactive and direct
commands, independent per-model configurations, deterministic nested
image-level train/validation subsets, rectangular tile shapes, preliminary or
matching-measurement estimates, explicit forward/backward benchmark profiles,
optimizer-aware per-model GPU optimization, sequential persistent queues,
pause/resume/recovery, extension/fine-tuning, validation-only evaluation, and
simulated comparison/report generation.

Verification used compilation, CLI dry runs, and CPU/mock tests. No Phase 3
training, optimizer update, backward pass, GPU benchmark, pretrained-weight
download, or test-set evaluation was initiated. All real operations remain
user-triggered through explicit PowerShell commands in `TRAINING_GUIDE.md`.
The original dataset split files and legacy five-class pipeline were
preserved. The Phase 3.2 `optimize` command is user-triggered: it benchmarks
temporary in-memory models with real optimizer steps, accounts for optimizer
state and end-to-end loader throughput, and saves only recommendations and
JSON/CSV comparison reports. It preserves AMP, compares gradient
checkpointing, channels-last, cuDNN benchmarking and DataLoader settings, and
rejects profiles that fail or do not retain the requested VRAM headroom.
`train --optimized` applies each model's recommendation, while explicit CLI
values override it. No GPU optimization benchmark, optimizer update, backward
pass, model training, download, or test-set evaluation was run as part of this
implementation.
The profile/cache workflow separates data wait from fixed-GPU compute, caches
only train/validation tiles, enforces exact source-mask pixel conservation,
and resamples only ground-truth-empty training tiles. Periodic validation can
use a deterministic subset, while the best checkpoint is evaluated on the
full selected validation split. Thermal/clock sampling is read-only.

Acceptance covered by the available checks:
- All four models resolve; custom epochs, percentages, queue settings, and
  rectangular tile configuration parse and validate.
- Image subsets are reproducible, nested, and stratified by the existing
  multi-label signature; test IDs remain excluded.
- Mock queue tests cover persistence, stale-job interruption, resume, and
  preserving a completed experiment when another job fails.
- Rectangular tiling/reconstruction and simulated comparison-budget warnings
  have regression tests.

## Later phases

4. Run controlled baseline and single-factor experiments; retain per-class
   results and reasons for each decision.
5. Expand evaluation with boundary metrics, qualitative error analysis, and
   measured end-to-end inference latency.
6. Compare class-specific ensembles only after individual models are
   validated.
7. Investigate DAMF-Net-inspired components through isolated ablations.
8. Integrate deployment features only after a model is validated.

Do not begin expensive full training until the user has reviewed the proposed
configuration, current free VRAM, and runtime estimates. See
`TRAINING_GUIDE.md`; opening the console itself does not execute training.
