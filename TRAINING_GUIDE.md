# Training Guide — Windows PowerShell

This guide covers the Phase 3 four-channel experiment console. It does not
start jobs automatically: opening the menu is safe, while commands without
`--dry-run` explicitly perform the requested training, benchmark, or
validation inference. The console evaluation command only uses validation;
the held-out test split remains reserved.

## 1. Open the console

```powershell
Set-Location "F:\steel surface defect"
python console.py
```

The menu reports current hardware information. Choose **17** to exit. You can
also run direct commands from PowerShell without opening the menu:

```powershell
python console.py --help
python console.py models
python console.py stats
python console.py hardware
```

`stats` requires the existing prepared split manifest. It does not change the
dataset or its splits.

## 2. Configure and estimate experiments

Start with `--dry-run` to see the fully resolved model configuration, selected
image and tile counts, class support, VRAM estimate, and runtime estimate.
Dry runs do not create an experiment record or start training.

```powershell
python console.py train --model M04 --epochs 10 --train-percent 40 --dry-run
python console.py estimate --model M01 --epochs 10 --train-percent 50
```

Available model IDs:

| ID | Architecture | Encoder |
|---|---|---|
| M01 | U-Net++ | ResNet-34 |
| M02 | U-Net | EfficientNet-B0 |
| M03 | FPN | EfficientNet-B0 |
| M04 | DeepLabV3+ | ResNet-18 |

Set any positive epoch count and a training/validation percentage greater
than zero and up to 100. Validation defaults to 100%. Dataset percentages
select original image IDs within the existing split, before tile selection.
Selection is deterministic for a seed and nested across percentages; the same
seed/percentage pairs can be used to compare different architectures on the
same images. Test images are never selected. A warning is shown when a subset
has very few positives for a class.

Examples of other supported parameters:

```powershell
python console.py train --model M03 --epochs 15 --train-percent 60 --batch-size 8 --lr 0.0003 --workers 2 --dry-run
python console.py train --model M04 --epochs 10 --train-percent 40 --optimizer SGD --loss focal_tversky --grad-accumulation-steps 2 --dry-run
python console.py train --model M04 --epochs 10 --train-percent 40 --tile-shape 256x512 --no-amp --no-gradient-checkpointing --dry-run
python console.py train --model M04 --epochs 10 --train-percent 40 --freeze-encoder-epochs 2 --patience 5 --augmentation weak --no-rare-sampling --no-clahe --dry-run
```

Square tiles can be entered as `256` or `256x256`. Rectangular tiles such as
`256x512` and `256x800` are supported throughout dataset loading, training,
stitching, and inference. Tile dimensions must be positive multiples of 32.
Unsupported dimensions are rejected with an explanation.

To save a resolved configuration for reuse:

```powershell
python console.py configs save --model M04 --name deeplab_trial --epochs 10 --train-percent 40
python console.py configs list
python console.py configs show experiments\configurations\deeplab_trial.yaml
```

If ImageNet encoder weights are not already cached, the console refuses to
download them unless the explicit `--allow-weight-download` option is
provided. The queue sample defaults to no download.

## 3. Run GPU benchmarks (manual)

Benchmark dry run prints the planned variants and does no CUDA profiling:

```powershell
python console.py benchmark --model M04 --dry-run
python console.py benchmark --all --dry-run
```

To explicitly run benchmarks on the GPU, omit `--dry-run`:

```powershell
python console.py benchmark --model M04
python console.py benchmark --all
```

The default sweep tests batch sizes 2, 4, 8, 12, and 16; worker counts 0, 2,
and 4; checkpointing, AMP, channels-last, pinned-memory, and persistent-worker
variants. Use `--batch-sizes` and `--workers` to narrow the sweep, and
`--max-batches` to set the measured batch count. The profile performs model
forward/backward measurements only; it does not call `optimizer.step` or
update model weights. Results are saved under `outputs\benchmarks\`; the
console recommends the highest sustained end-to-end throughput that retains
at least 15% VRAM headroom. Actual benchmark commands are GPU operations and
must be run by you.

## 4. Start pilot training (manual)

First inspect the configuration without executing it:

```powershell
python console.py train --model M04 --epochs 2 --train-percent 5 --val-percent 10 --pilot --dry-run
```

When satisfied, explicitly run the pilot by removing `--dry-run`:

```powershell
python console.py train --model M04 --epochs 2 --train-percent 5 --val-percent 10 --pilot
```

The console displays a rare-class warning if the selected validation subset
contains too few positives for a reliable estimate. Pilot scores are for
pipeline checks, not a controlled model comparison.

## 5. Start one-model or full training (manual)

Review the resolved plan first:

```powershell
python console.py train --model M04 --epochs 20 --train-percent 100 --val-percent 100 --batch-size 4 --grad-accumulation-steps 4 --dry-run
```

Explicitly run the reviewed experiment:

```powershell
python console.py train --model M04 --epochs 20 --train-percent 100 --val-percent 100 --batch-size 4 --grad-accumulation-steps 4
```

For a sequential run of all four models using the same requested budget:

```powershell
python console.py train --all --epochs 10 --train-percent 40 --dry-run
python console.py train --all --epochs 10 --train-percent 40
```

Each model gets its registered batch defaults unless overridden. One queued
GPU job runs at a time. The prior smoke report shows M04 as the fastest
preliminary profile, but full-run duration and throughput have not been
measured. Use the console estimate and treat it as preliminary until a
matching user-run benchmark exists.

## 6. Run independent per-model settings in a queue

The sample queue preserves different settings for each model:

```powershell
python console.py queue --config experiments\queues\initial_model_comparison.yaml --dry-run
```

To explicitly save and execute that sequential queue, omit `--dry-run`:

```powershell
python console.py queue --config experiments\queues\initial_model_comparison.yaml
```

Copy the YAML file to create your own queue. Each item may set its own model,
epochs, percentages, batch size, accumulation, learning rate, optimizer, loss,
tile shape, and other supported options. Comparison reports warn when data or
validation budgets differ; the sample queue is intentionally not an
architecture-only controlled comparison.

## 7. Monitor, pause, cancel, and resume

Use the experiment ID printed by the console. Pilot outputs are isolated under
`outputs\pilot_runs\<model>\...`; other runs use
`outputs\experiments\<model>\...`. Both contain live status, history, logs,
checkpoints, and the resolved configuration.

```powershell
python console.py watch --experiment EXP_YYYYMMDD_HHMMSS_M04_trial_1234
python console.py pause --experiment EXP_YYYYMMDD_HHMMSS_M04_trial_1234
python console.py resume --experiment EXP_YYYYMMDD_HHMMSS_M04_trial_1234 --dry-run
python console.py resume --experiment EXP_YYYYMMDD_HHMMSS_M04_trial_1234
```

Pause takes effect at an epoch checkpoint boundary. Resume restores the same
configuration and the saved model, optimizer, scheduler, AMP scaler, and RNG
states. If a paused process is still alive, `resume` releases its pause
control. For a terminated or interrupted process, it launches from `last.pth`.
If you open the interactive console and it detects interrupted/stale jobs, it
prints recovery instructions; stale jobs are not restarted automatically.

To request cancellation at the next safe checkpoint:

```powershell
python console.py cancel --experiment EXP_YYYYMMDD_HHMMSS_M04_trial_1234
python console.py queue --status
python console.py recover
```

The trainer saves at epoch boundaries. Avoid forcibly terminating Python
unless necessary; if the system shuts down unexpectedly, inspect the queue and
experiment status, then use the explicit resume command.

## 8. Extend or fine-tune a checkpoint

Extend a completed experiment for more epochs using the same data and
hyperparameters. Scheduler continuation is an explicit choice:

```powershell
python console.py extend --experiment EXP_YYYYMMDD_HHMMSS_M04_trial_1234 --additional-epochs 5 --scheduler-policy restart --dry-run
python console.py extend --experiment EXP_YYYYMMDD_HHMMSS_M04_trial_1234 --additional-epochs 5 --scheduler-policy restart
```

Use `--scheduler-policy continue` instead of `restart` to restore the saved
scheduler state. Extension creates a linked child experiment and preserves the
parent.

Fine-tune from a parent checkpoint with changed data or hyperparameters:

```powershell
python console.py finetune --from EXP_YYYYMMDD_HHMMSS_M04_trial_1234 --epochs 10 --train-percent 75 --lr 0.0001 --dry-run
python console.py finetune --from EXP_YYYYMMDD_HHMMSS_M04_trial_1234 --epochs 10 --train-percent 75 --lr 0.0001
```

Fine-tuning creates a linked child and loads model weights only; it does not
reuse the parent's optimizer/scheduler state. The original experiment remains
unchanged.

## 9. Evaluate and compare experiments

Evaluation runs full-image inference on validation data only. It is not
included in dry-run scientific results and requires a user command:

```powershell
python console.py evaluate --experiment EXP_YYYYMMDD_HHMMSS_M04_trial_1234 --dry-run
python console.py evaluate --experiment EXP_YYYYMMDD_HHMMSS_M04_trial_1234
```

Optional probability maps are float16 and may require substantial disk space.
Ask the console to report an estimate before enabling them:

```powershell
python console.py estimate --model M04 --epochs 10 --train-percent 40 --probability-storage-images 1443
python console.py evaluate --experiment EXP_YYYYMMDD_HHMMSS_M04_trial_1234 --save-probabilities
```

Compare at least two recorded experiments or generate a CSV/JSON/PNG report:

```powershell
python console.py compare --experiments EXP_001 EXP_002
python console.py report --experiments EXP_001 EXP_002
python console.py history
```

Reports distinguish tile-level validation from full-image validation and flag
different training/validation budgets or image subsets. The test split is not
available through these console evaluation commands.

## 10. Profile, cache, optimize, then pilot (manual)

Run these explicit commands in this order after reviewing each dry run. The
profile and optimization commands perform temporary GPU forward/backward work
and optimizer updates; the cache build reads only train/validation images and
masks. None starts automatically when the console is opened.

```powershell
Set-Location "F:\steel surface defect"

# Step 1: inspect the profiler plan, then explicitly measure the RTX 3050.
python console.py profile --model M04 --dry-run
python console.py profile --model M04

# Step 2: inspect disk requirements before building the train/validation cache.
python console.py build-cache --tile 256x256 --dry-run
python console.py build-cache --tile 256x256

# Step 3: review candidate settings, then explicitly run optimizer-aware tuning.
python console.py optimize --model M04 --dry-run
python console.py optimize --model M04

# Step 4: resolve the pilot, then start it only when you choose.
python console.py train --model M04 --epochs 2 --train-percent 5 --val-percent 10 --pilot --optimized --dry-run
python console.py train --model M04 --epochs 2 --train-percent 5 --val-percent 10 --pilot --optimized
```

The profiler compares real DataLoader batches against one fixed batch already
resident on the GPU. It reports loader wait, H2D, forward, backward, optimizer
time, samples/second, sampled GPU utilization, and a data-bound/GPU-bound
verdict. The `optimize` command does temporary optimizer updates on disposable
models, saves no checkpoints, and never opens the test split.

The cache plan prints an exact storage estimate and free disk space. Do not
start the build unless the required space is available. Cache contents are
uint8 train/validation image and mask tiles; cache construction is resumable.
Training tile grids are non-overlapping and pad only at the right/bottom edge
so mask pixel totals are conserved. This does not edit existing split or
historical tile files. If a valid cache is present, training and the profiler
use it; otherwise they use the original image/mask loader.

Before any real training, a ground-truth preflight proves each defect
channel's pixel count is conserved from full masks to tiles. Every tile with
at least one defect pixel is retained. The default `--empty-fraction 0.15`
samples a fresh deterministic 15% of empty train tiles each epoch; set 0 to
omit empty tiles or 1 to retain all. Validation and test are not subsampled.
Training logs defect tiles, empty tiles sampled, and empty tiles available
per epoch. Dry-run duration remains conservative unless a matching optimizer
report provides full-split sampled-tile counts.

To reduce repeated validation cost, validate every N epochs on a nested
validation subset, then run final full tile-level validation on the best
checkpoint. Encoder freezing is independently configurable:

```powershell
python console.py train --model M04 --epochs 10 --train-percent 40 --val-every 2 --train-val-percent 25 --freeze-encoder-epochs 2 --dry-run
```

For cache shape choices, use `--tile 256x256`, `--tile 256x512`, or
`--tile 256x800`; each shape has a distinct cache key and disk estimate.

Read-only `hardware_stats.json` telemetry samples GPU utilization,
temperature, SM clock, power state, and supported throttle reasons while
profiling, optimizing, and training. Connect AC power, select the Windows
High Performance power plan, and close other GPU applications. No clock or
power setting is changed automatically.

## 11. Adaptive GPU throughput optimization (manual)

Optimization is a user-triggered GPU benchmark, not an automatic part of
training. First inspect the planned profile matrix without loading data or
starting CUDA work:

```powershell
python console.py optimize --model M04 --dry-run
python console.py optimize --all --dry-run
```

After reviewing the candidate batch sizes and your current free VRAM, run an
optimization explicitly:

```powershell
python console.py optimize --model M04
python console.py optimize --all
```

By default, each model is measured sequentially with batch sizes 2, 4, 8, 12,
16, 24, 32, then 48 through 512 only while profiles remain safe. The default
10% VRAM headroom is a target, not a memory cap. For each profile it measures
real DataLoader throughput, mixed-precision forward/backward work, gradient
accumulation, gradient clipping, actual optimizer updates/state, and
validation throughput. It compares activation checkpointing, channels-last,
cuDNN benchmarking, worker counts 2/4/6, pinned memory, persistent workers,
and prefetch factors 1/2/4. Optimized candidates enable AMP, channels-last,
and cuDNN benchmarking; gradient accumulation is reduced to 1 when a larger
physical batch preserves the registered effective batch size. A profile is
recommended only if it completes with the requested headroom. Larger batches
stop being attempted for that checkpointing mode after an OOM or unsafe-memory
result; the other mode is profiled independently. Use `--max-batch-size` to
choose a lower upper candidate limit.

Optimization updates only temporary in-memory models initialized without
pretrained weights. It creates no model checkpoint, does not update a
scientific experiment record, and never reads the test split. Unlike the
forward/backward-only `benchmark` command, `optimize` performs optimizer steps
so peak optimizer-state VRAM and end-to-end throughput are measured. Run it
only when you explicitly choose to perform those GPU operations.

Optional controls include maximum batch size, profile length, dataset sample,
empty-tile fraction, worker candidates, and headroom:

```powershell
python console.py optimize --model M04 --max-batch-size 32 --max-batches 12 --train-percent 10 --val-percent 10 --empty-fraction 0.15 --headroom 0.10
```

The default 5% train / 10% validation subset is used to measure throughput;
the report estimates full-split duration from the actual full train/validation
tile counts, with a 1.3x checkpoint/evaluation overhead allowance. Use a
larger representative subset if desired. Candidate comparisons preserve the
registered effective batch size where possible. If that cannot be done for a
physical batch, the report and saved recommendation record the changed
effective batch and warn that optimization behavior may differ. The optimizer
profile applies the same verified defect/empty-tile sampling policy as
training when measuring throughput.

The latest per-model settings are saved separately under
`outputs\optimization\recommendations\`; timestamped JSON and CSV comparisons
are saved under `outputs\optimization\reports\`. Inspect the recommendation
and dry-run the training plan before applying it:

```powershell
python console.py train --model M04 --epochs 10 --train-percent 40 --optimized --dry-run
python console.py train --model M04 --epochs 10 --train-percent 40 --optimized
python console.py train --all --epochs 5 --train-percent 25 --optimized --dry-run
python console.py train --all --epochs 5 --train-percent 25 --optimized
```

`--optimized` loads each model's own measured settings. Any explicitly
specified training options override only those recommendation values; for
example, `--optimized --batch-size 4` keeps the recommendation's other
settings. All four models need a saved recommendation before
`python console.py train --all --optimized` can resolve. A matching
recommendation also improves the
duration estimate. If the recommendation is missing or does not match the
resolved profile, the console explains the missing file or uses the existing
preliminary estimate.

No artificial per-process GPU memory fraction is set. The trainer's
`minimum_free_gib` setting is a disk-space safeguard, not a VRAM cap.

## 12. CUDA memory troubleshooting

The RTX 3050 Laptop has 4 GiB VRAM, and other applications can reduce the
amount currently free. Close GPU-heavy applications and inspect the free VRAM
shown by `python console.py hardware`. Start from a dry run and benchmark only
after reviewing the sweep.

If CUDA reports out-of-memory, reduce the physical batch size while preserving
an effective batch near 16 where practical:

```powershell
python console.py train --model M04 --epochs 2 --train-percent 5 --val-percent 10 --batch-size 2 --grad-accumulation-steps 8 --dry-run
```

If needed, also use the smallest supported tile shape and reduce DataLoader
workers:

```powershell
python console.py train --model M04 --epochs 2 --train-percent 5 --val-percent 10 --batch-size 2 --grad-accumulation-steps 8 --tile-shape 256x256 --workers 0 --dry-run
```

Keep AMP and gradient checkpointing enabled initially. If an actual explicitly
started run fails, retain its log and `last.pth`, inspect the queue state, and
resume only after checking the failure cause and free disk/VRAM. Do not delete
existing checkpoints or experiment records to troubleshoot.

## 13. Recommended first configurations

1. If desired, run the optimizer-aware profile explicitly and inspect the
   saved M04 recommendation; otherwise retain the registered configuration.
2. Use the M04 two-epoch, 5% train / 10% validation pilot to verify the local
   environment and artifacts.
3. If the pilot is stable, use M04 with 40% training data, 100% validation,
   batch size 4, accumulation 4, AMP, and checkpointing as a first research
   run. Reduce physical batch size to 2 with accumulation 8 if memory is
   constrained.
4. Before comparing architectures, use identical train/validation percentages,
   seed, tile dimensions, and validation image IDs; the console reports
   mismatches.
5. Review the resolved estimates and run any desired benchmark yourself
   before scheduling long experiments.
