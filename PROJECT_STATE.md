# Project State

Last updated: 2026-12-20

## Current milestone

Phases 1 and 2 are complete. The original five-class U-Net++ baseline and its
historical experiment results remain intact. New experiments use neutral
`class_1`–`class_4` identifiers; class-name mappings remain unverified.

## Dataset audit

- 12,568 raw images; all readable at 256 × 1600. All 6,666 usable annotated
  image IDs are present, with zero duplicate image/class rows.
- 5,902 images have no annotation rows and are retained as normal examples.
- One odd-token RLE (`ba0c890a2.jpg`, class 3, 6,727 tokens) is quarantined.
- No exact duplicate files or overlapping class masks.
- 211 perceptual-hash candidates were compared pixelwise; 44 high-confidence
  near-duplicate groups were identified. No confirmed group crosses a split
  after repair.
- 64 cross-split perceptual-hash candidates remain below the strict pixel
  similarity confirmation threshold; they are candidates, not confirmed
  duplicate leaks.
- Six near-duplicate groups had conflicting class-presence signatures. All 12
  images are quarantined pending annotation review; source images/masks remain
  untouched.
- Final split counts: train 9,669; validation 1,443; test 1,443 (12,555 total).
  Every image's tiles remain in one split.
- Final training support and sampling boosts: class_1 690 positive images /
  3,008,564 pixels / 2.4x; class_2 189 / 639,851 / 4.6x; class_3 3,960 /
  100,526,460 / 1.0x; class_4 617 / 21,516,105 / 2.5x.
- Final audit status is `PASSED_WITH_ISSUES`: the known malformed CSV/RLE and
  quarantined conflicting-label groups are reported. There are zero
  unquarantined annotation conflicts and zero high-confidence split leaks.

Reports: `data/processed/audit_report.json`,
`data/processed/multilabel_stats.json`, and
`data/processed/quarantined_images.csv`.

## Model framework and RTX 3050 smoke profile

All four registered models passed a real-data CUDA forward/backward smoke
test with ImageNet encoder weights, AMP, activation checkpointing, and an
effective batch size of 16. BatchNorm counters did not update again during
checkpoint recomputation. No full training was started.

| ID | Parameters | Batch × accumulation | Peak allocated / reserved VRAM | Train / val step median | Estimated GPU hours per epoch | Estimated hours: earliest stop / 40 epochs |
|---|---:|---:|---:|---:|---:|---:|
| M01 U-Net++ / ResNet-34 | 26.19M | 2 × 8 | 0.593 / 0.625 GiB | 0.187 / 0.018 s | 1.78 | 20.8 / 121.0 |
| M02 U-Net / EfficientNet-B0 | 6.25M | 4 × 4 | 0.491 / 0.523 GiB | 0.295 / 0.025 s | 1.40 | 16.4 / 95.4 |
| M03 FPN / EfficientNet-B0 | 5.76M | 4 × 4 | 0.496 / 0.512 GiB | 0.221 / 0.023 s | 1.05 | 12.3 / 71.6 |
| M04 DeepLabV3+ / ResNet-18 | 12.33M | 4 × 4 | 0.344 / 0.367 GiB | 0.128 / 0.015 s | 0.61 | 7.2 / 41.6 |

These are compute-based estimates from repeated real-batch steps, including
tile-level validation and a 1.3x–1.7x overhead allowance. Data-loading
overhead and final full-image evaluation are not directly benchmarked; actual
full-run time may be higher. Detailed measurements:
`outputs/multilabel/smoke_test_report.json`.

## Implemented

- Raw dataset audit, RLE validation, duplicate detection, duplicate-label
  quarantine, duplicate-aware splits, and parallel legacy/four-channel masks.
- Four-model registry, normalized multi-label datasets, BCE + Dice loss,
  explicit metric definitions, per-model configs, resumable atomic checkpoints,
  scheduler/early stopping, and full-image overlap evaluator.
- Project knowledge base and architecture references in `PROJECT_STATE.md`,
  `PROJECT_ROADMAP.md`, and `DECISIONS.md`.
- Phase 3 experiment console with per-experiment CLI/YAML configuration,
  deterministic nested image-level subsets, rectangular tile handling,
  estimates, explicit GPU benchmark commands, a persistent sequential queue,
  checkpoint continuation modes, validation-only evaluation, and simulated
  comparisons/reports.
- Focused mocked tests cover configuration validation, stratified subset
  reproducibility, rectangular tiling/reconstruction, queue interruption and
  failure recovery, and comparison-budget warnings.

## Phase 3 execution boundary

The console and software checks have been implemented. Dry-run and mocked
verification passed; no new model training, pilot training, GPU benchmark,
optimizer update, backward pass, pretrained-weight download, or test-set
evaluation was performed for Phase 3. Opening `python console.py` is
non-executing; every real operation requires the user to run its explicit
command. See `TRAINING_GUIDE.md` for Windows PowerShell instructions.

Dataset percentages select original image IDs from the existing train or
validation split, preserve those split boundaries, and use one deterministic
nested signature-stratified ordering. The held-out test split is not selected
by training or console evaluation.

## Phase 3 corrective maintenance

- Pretrained-weight preflight now checks the Torch checkpoint cache and
  Hugging Face model snapshots, including `smp-hub` repository directories,
  non-empty `.safetensors`/PyTorch files, and snapshot symlinks to cached
  blobs. It only inspects local paths; it does not download weights.
- Windows process monitoring now queries process exit status with
  `OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION)` and
  `GetExitCodeProcess`, then closes the handle. It never signals or terminates
  the process and treats access/query errors conservatively as alive.
- Read-only local checks confirmed cached ImageNet weights and offline
  preflight success for M01–M04. Regression tests cover snapshot formats,
  symlinks, missing-cache refusal, active locks, queue recovery, and live
  pause/resume behavior.
- No training, GPU benchmarking, optimizer updates, backward passes, or
  downloads were performed during this maintenance pass.

## Phase 3.2 GPU throughput optimization

- Implemented explicit `profile`, `build-cache`, and `optimize` commands with
  CUDA-free dry runs. The profiler measures real DataLoader throughput and
  wait, fixed-GPU-batch throughput, H2D/forward/backward/optimizer time, and
  time-sampled GPU utilization; each model receives a GPU-bound/data-bound
  verdict.
- The resumable uint8 tile cache is fingerprinted by tile shape, non-overlap
  stride, CLAHE, split/source metadata, and cache version. It contains train
  and validation tiles only. New training grids use non-overlapping positions
  with padded right/bottom edges; this avoids the old manifest's flush-edge
  overlap and makes per-channel tile pixel totals equal the source masks.
  Cache version 2 invalidates incompatible older tile layouts.
- Training proves full-mask-to-tile pixel conservation before starting a
  model, retains every defective tile, and samples a fresh deterministic
  fraction of ground-truth-empty tiles each epoch. Validation and test tiles
  are not subsampled. Epoch history records defect/empty counts. During the
  explicit optimizer profile, this same sampling policy is used; full-data
  duration uses measured full-split tile counts.
- The per-model staged GPU sweep covers micro-batches 2, 4, 8, 12, 16, 24,
  32, then 48 through 512 as memory permits. It compares checkpointing,
  channels-last, cuDNN benchmarking, worker counts 2/4/6, pinned memory,
  persistent workers, and prefetching. Optimizer-aware profiles include AMP,
  effective-batch-aware accumulation, gradient clipping, optimizer updates
  and state memory, two sustained throughput windows, validation throughput,
  GPU utilization, and peak allocated/reserved VRAM. Default free-VRAM
  headroom is 10%; OOM/unsafe profiles are reported and larger candidates for
  that checkpointing mode are skipped.
- Recommendations are saved separately under
  `outputs/optimization/recommendations/`; timestamped JSON and CSV
  comparisons are written to `outputs/optimization/reports/`. Reports compare
  baseline/optimized throughput, speedup, memory, data/GPU-bound verdicts,
  and revised full-data duration. Effective-batch changes and measured empty
  tile fractions are recorded. Recommendations remain opt-in with
  `train --optimized`.
- `train --optimized` and `estimate --optimized` resolve each model's
  recommendation, with explicit CLI values taking precedence. Existing
  training configurations do not change unless the user runs optimization
  and then explicitly opts in.
- Training supports `--val-every`, `--train-val-percent`, and
  `--freeze-encoder-epochs`; after completion, the best checkpoint receives
  full tile-level evaluation over the selected validation split. Live status
  labels tile-validation separately. Training/profile/optimization telemetry
  saves utilization, temperature, SM clock, power state, and throttle data to
  `hardware_stats.json` and warns on thermal/power throttling.
- No artificial per-process VRAM cap was found or introduced. The existing
  `minimum_free_gib` setting is a disk-space check. Optimization builds
  disposable models without pretrained weights, saves no model checkpoints,
  and reads train/validation data only.

### Phase 3.2 handoff and audit record

Files created:
- `src/experiment_console/profiling.py` — measures loader and fixed-GPU
  throughput and classifies the bottleneck.
- `src/experiment_console/tile_cache.py` — fingerprints, estimates, resumes,
  and publishes the offline tile cache.
- `src/experiment_console/empty_tiles.py` — verifies mask conservation and
  selects deterministic per-epoch empty-tile subsets.
- `src/experiment_console/telemetry.py` — records sampled GPU and thermal
  statistics without changing device state.

Files modified:
- `console.py` — adds profile/cache/optimization commands and efficiency flags.
- `src/experiment_console/config.py` — validates empty sampling and validation
  cadence/subset settings.
- `src/experiment_console/selection.py` — generates non-overlapping padded
  training grids instead of flush-edge overlapping rows.
- `src/experiment_console/optimization.py` — tunes optimizer-aware settings,
  samples actual epoch tile subsets, and reports duration/headroom.
- `src/experiment_console/estimates.py` — reports conservative tile estimates
  and uses full-split empty-tile counts when available from a matching profile.
- `src/experiment_console/runner.py` — displays training tile estimates and
  sampling assumptions without lengthy dry-run mask scans.
- `src/experiment_console/state.py` — uses non-destructive Windows process
  liveness checks for queue and pause/resume recovery.
- `src/multilabel_dataset.py` — lazily reads compatible memory-mapped tiles.
- `train_multilabel.py` — adds conservation preflight, safe sampling, validation
  cadence, encoder freezing, and live telemetry.
- `tests/test_experiment_console.py` — covers cache, conservation, grid,
  telemetry, recovery, configuration, and dry-run regressions.
- `PROJECT_STATE.md` — records implementation, verification, limitations, and
  the ordered manual PowerShell commands.
- `PROJECT_ROADMAP.md` — records the new acceptance scope and manual-only GPU
  operation boundary.
- `DECISIONS.md` — explains the non-overlapping grid, sampling, and tuning
  choices.
- `README.md` — summarizes the profiler, cache, sampling, and opt-in tuning.
- `TRAINING_GUIDE.md` — gives the beginner-friendly profile/cache/optimize/
  pilot sequence and manual training controls.

Software verification:
- `python -m unittest discover -s tests -v` — 43 passed, 0 failed.
- `python -m py_compile console.py train_multilabel.py src\experiment_console\optimization.py src\experiment_console\profiling.py src\experiment_console\tile_cache.py src\experiment_console\empty_tiles.py src\experiment_console\estimates.py src\experiment_console\telemetry.py src\experiment_console\config.py src\experiment_console\selection.py src\experiment_console\runner.py src\multilabel_dataset.py` — passed.
- CUDA-free dry runs passed for `profile`, `build-cache`, `optimize --model`,
  `optimize --all`, optimized single-model training, and optimized all-model
  training (6/6 passed). `python -m pytest -q` was unavailable because pytest
  is not installed; the complete unittest suite ran successfully instead.
  No real GPU operation was launched.

Decisions:
- Training-grid pixel conservation takes precedence over the historical
  overlapping flush-edge tile positions; training grids are generated in
  memory, source splits/manifests are not edited, and full images are padded
  only at the far edges.
- GPU tuning preserves the original effective batch where feasible, measures
  end-to-end throughput, and targets 10% free-VRAM headroom by default.
- Dry-run duration uses a conservative all-selected-tile basis unless a
  matching optimizer report provides full-split sampled-tile counts; exact
  ground-truth empty/defect counts are verified immediately before training.

Known limitations/unverified:
- GPU profiling, optimization, actual cache construction, thermal behavior,
  and training have not been executed here. The runtime classifier and tuning
  recommendations require your measured RTX 3050 runs.
- The cache may require tens of GiB; its dry-run estimate and available disk
  space must be reviewed before building it. Existing caches/checkpoints and
  records are retained.
- GPU-side random augmentation is not implemented; existing CPU-side
  augmentation is preserved to avoid unvalidated changes to segmentation
  behavior.

Manual PowerShell execution order (review each dry run before its matching
real operation):
```powershell
Set-Location "F:\steel surface defect"
python console.py profile --model M04 --dry-run
python console.py profile --model M04
python console.py build-cache --tile 256x256 --dry-run
python console.py build-cache --tile 256x256
python console.py optimize --model M04 --dry-run
python console.py optimize --model M04
python console.py train --model M04 --epochs 2 --train-percent 5 --val-percent 10 --pilot --optimized --dry-run
python console.py train --model M04 --epochs 2 --train-percent 5 --val-percent 10 --pilot --optimized
```

## Next action

When ready, manually run the optimizer-aware profile, inspect the generated
recommendations and duration report, and dry-run the intended pilot with
`--optimized` before explicitly starting it. Prior GPU smoke-test
measurements remain in `outputs/multilabel/smoke_test_report.json`; they are
not full-training results. All Phase 3 operations are documented in
`TRAINING_GUIDE.md`.
