# Technical Decisions

## Dataset and labels

- Preserve the historical five-class mask and `train.py` pipeline unchanged
  as the baseline.
- Generate a parallel four-channel binary PNG for new multi-label experiments;
  each channel represents one neutral dataset ID (`class_1`–`class_4`).
- Treat invalid RLE annotations as quarantined records, never as valid
  all-background samples.
- Split by original image and the complete label-presence signature before
  tiling. This prevents tile-level leakage.
- Treat perceptual-hash matches as candidates, then confirm near-identical
  images by pixelwise grayscale mean absolute error before enforcing group-level
  split isolation. This avoids treating broadly similar steel textures as
  duplicates.
- Exclude all members of a verified duplicate group from splits if their
  class-presence signatures conflict; preserve the raw images/masks and record
  them for annotation review rather than silently choosing one label.
- Apply square-root inverse positive-image-frequency sampling boosts based on
  observed class support. Keep the configured values in experiment metadata
  and revisit them only from training data/validation evidence.

## Models and training

- M01 reuses the repository's U-Net++ / ResNet-34 implementation to preserve
  historical comparability.
- M02, M03, and M04 use the maintained `segmentation-models-pytorch`
  implementations of U-Net, FPN, and DeepLabV3+ respectively.
- Use four raw logits and independent sigmoid probabilities; do not use
  softmax because defect channels are independent labels.
- Normalize replicated grayscale inputs with the standard ImageNet channel
  mean/std in the new pretrained-encoder pipeline. This setting is stored in
  each config and mirrored by the full-image evaluator; the legacy baseline's
  input preprocessing remains untouched.
- Keep the initial loss and optimizer common (BCE-with-logits + soft Dice,
  AdamW) so architecture comparisons remain interpretable.
- Use AMP, gradient accumulation, and optional activation checkpointing to
  fit a useful effective batch on the 4-GiB RTX 3050.
- Save full epoch-boundary resume state and reject mismatched resume configs
  rather than silently changing the experiment.
- Do not launch full training until the measured smoke-test report and
  runtime estimates are reviewed.

## Phase 3 experiment management

- Keep all training behind an explicit user command. Opening the interactive
  console and every `--dry-run` path must avoid training, GPU benchmarking,
  checkpoint creation, and optimizer work.
- Resolve each queued model independently from its registered recipe plus its
  own overrides; persist the resolved configuration, selection manifest,
  queue state, logs, metrics, and checkpoints per experiment.
- Select percentages at the original image level from the existing train or
  validation split before tile selection. Use deterministic nested prefixes
  stratified by the full label-presence signature, so different models using
  the same seed and budget receive paired image IDs. Never modify the source
  splits or select test IDs.
- Keep validation at 100% by default. Label tile-level training validation
  separately from optional full-image validation inference; the console
  evaluation command accepts validation data only.
- Support rectangular tile dimensions consistently through crop, training,
  reconstruction, and inference; require tile dimensions to be positive
  multiples of 32 for the registered encoders.
- Treat estimates derived from the prior smoke report as preliminary.
  Prefer a matching user-run end-to-end benchmark when present; include
  validation work and conservative overhead in the estimate.
- Benchmark only after an explicit user command. Benchmark profiles perform
  forward/backward measurements without optimizer updates and select
  throughput recommendations only among runs retaining safe VRAM headroom.
- Keep queue execution sequential and lock-protected. Mark stale active jobs
  interrupted, never silently restart them, and preserve completed experiment
  artifacts when another job fails.
- Distinguish resume (same config and optimizer/scheduler/scaler/RNG state),
  extend (additional epochs with an explicit scheduler policy), and fine-tune
  (linked child using model weights with modified settings).
- Preserve simulated results separately from scientific run records and
  reserve the held-out test split until final model selection is frozen.

## Phase 3.2 throughput optimization

- Keep throughput optimization behind an explicit `python console.py optimize`
  command. Its dry-run path is planning-only; a real run performs backward
  passes and optimizer updates on disposable, randomly initialized in-memory
  models. It saves recommendations and benchmark reports, never model
  checkpoints or scientific experiment records, and it does not download
  pretrained weights or use the test split.
- Use optimizer-aware end-to-end throughput, validation throughput, optimizer
  state bytes, allocated/reserved VRAM, GPU utilization, and loader wait time
  to select the fastest *measured stable* profile for each architecture.
  Selection is a staged coordinate sweep, not an exhaustive Cartesian search
  or a guarantee of a global optimum.
- Retain the recipe's AMP setting. Compare physical batch sizes
  2/4/8/12/16/24/32 and progressively larger candidates, checkpointing,
  channels-last, cuDNN benchmarking, workers, pinning, persistence, and
  prefetching. Preserve effective batch size where possible; record and warn
  when the selected physical/effective batch changes optimization behavior.
- Reject OOM or unsafe-headroom profiles and stop testing larger sizes for
  that checkpointing mode. Target 10% total VRAM free by default, configurable
  by the user. Do not set a per-process GPU memory fraction: sequential jobs should use the GPU's
  available memory subject to measured safety headroom. The trainer's
  `minimum_free_gib` setting is a disk-space check, not a GPU restriction.
- Save recommendations separately per model and only apply them after an
  explicit `train --optimized` request. Explicit CLI values override their
  corresponding recommendation fields. Estimates may use optimizer-aware
  measurements only when the recommendation matches the resolved model
  settings and tile shape.

## Phase 3.2 data-pipeline profiling and safe tile sampling

- Separate CPU input cost from device compute by timing actual DataLoader
  batches and replaying one fixed batch already resident on the GPU. Sample
  utilization during the full profile; classify the bottleneck from measured
  loader wait, GPU compute, and sustained utilization rather than a single
  `nvidia-smi` snapshot.
- Cache deterministic train/validation image and mask tiles as uint8
  memmaps. Key the cache by data/split fingerprints, tile shape, non-overlap
  stride, CLAHE settings, and an explicit cache version; keep resumable build
  state separate until atomic publication. Never include test data.
- Generate training tiles from an edge-padded, non-overlapping grid rather
  than the old flush-edge positions that could overlap. This is necessary for
  the invariant that the sum of each ground-truth mask channel over tiles
  exactly equals the corresponding full-image pixel count. Do not edit the
  historical split or tile records; bump the cache version when layout
  semantics change.
- Classify an empty tile only from its four ground-truth mask channels. Keep
  every tile containing a defect pixel and sample a deterministic fresh
  fraction of empty tiles each epoch, without replacement. Validation/test
  remain complete. Hard-negative weights can affect empty-tile selection
  only; mask conservation is checked before a training model is constructed.
- Use a 10% free-VRAM target for the user-triggered optimizer-aware profile.
  Start at the requested micro-batch sequence and try larger batches only
  while profiles remain safe. Preserve the registered effective batch size
  when possible, use accumulation 1 when a physical batch can preserve it,
  and record any physical/effective-batch behavior change.
- Keep registered augmentation unchanged and CPU-side for now; moving random
  transforms to CUDA or changing their strength needs a separate quality
  validation. Validation cadence/subset controls may reduce intermediate
  work, but the best checkpoint receives final full selected-validation
  tile evaluation.
- Log GPU utilization, temperature, SM clock, power state, and available
  throttling indicators to per-run `hardware_stats.json`; warn when thermal
  or power-brake throttling is observed. Telemetry is read-only and must not
  alter clock or power settings.
- If an exact training tile estimate would require scanning every mask,
  report the conservative selected-tile estimate instead of making a dry run
  unexpectedly expensive. A matching optimizer report may scale the estimate
  using its verified full-split empty/defect counts; actual training always
  performs the complete ground-truth preflight.

## Evaluation protocol

- Report competition-style per-image/per-class Dice (empty/empty = 1),
  positive-mask Dice (only ground-truth-positive image/class pairs), and
  pooled pixel Dice separately.
- Report segmentation precision/recall/IoU and image-level class precision,
  recall, F1, false alarms on normal images, and missed positive image/class
  pairs separately.
- Evaluate complete images with overlapping tile inference. Keep validation
  for iteration and reserve test data until the model/configuration is frozen.

## References for implemented architectures

- Zhou et al., [U-Net++ (2018)](https://arxiv.org/abs/1807.10165).
- Ronneberger et al., [U-Net (2015)](https://arxiv.org/abs/1505.04597).
- Tan and Le, [EfficientNet (2019)](https://arxiv.org/abs/1905.11946).
- Lin et al., [Feature Pyramid Networks (2017)](https://arxiv.org/abs/1612.03144).
- Chen et al., [DeepLabV3+ (2018)](https://arxiv.org/abs/1802.02611).
