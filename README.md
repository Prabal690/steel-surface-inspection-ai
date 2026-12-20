# Steel Surface Defect Detection — Jindal Stainless SPARK 2026

Pixel-level, multi-class segmentation of steel-strip surface defects with a
U-Net++ (ImageNet ResNet-34 encoder, Exp 2 champion: validated Mean Defect
Dice **0.5286**). One image → defect **location + type + confidence**.

| Mask value | Class       | Colour |
|-----------:|-------------|--------|
| 0          | background  | black  |
| 1          | scratch     | red    |
| 2          | scale       | green  |
| 3          | roll mark   | blue   |
| 4          | edge crack  | yellow |

The names and colours above are inherited from the historical five-class
project and have not been independently verified against the expanded
annotation source. New multi-label outputs and reports therefore use only
neutral `class_1`–`class_4` identifiers.

## Folder layout

```
config.yaml            default experiment config (Exp 2 recipe)
prepare_data.py        step 1: RLE -> 5-class masks, splits, 256px tile manifest
train.py               step 2: training (AdamW, AMP, rare-aware sampling)
validate.py            step 3: locked full-image evaluation (per-class Dice/IoU + boundary F1)
calibrate_thresholds.py per-class threshold calibration on validation (no retraining)
conformal_calibrate.py  Conformal Risk Control: per-class thresholds with E[FDR/FNR] <= alpha guarantee
check_data.py          pre-training audit: alignment, missing masks, split leakage
export_onnx.py         export a checkpoint to ONNX for edge deployment (--verify)
predict.py             CLI inference -> mask / overlay / detections.json (+ uncertainty)
app.py                 Streamlit app: upload -> segment -> class, map, confidence, severity
requirements.txt
experiments/           recorded experiment results from the SPARK deck
src/
  constants.py         class ids, colours, rare-class boosts
  rle.py               Severstal RLE decode/encode (column-major)
  tiling.py            256x256 tiling + overlap-inference blending
  transforms.py        CLAHE + albumentations augmentation
  dataset.py           tile dataset + rare-defect sampling weights
  loss.py              Dice / Focal / Tversky / combined loss
  metrics.py           per-class Dice/IoU, Mean Defect Dice
  postprocess.py       connected components -> defect evidence records
  visualize.py         colour masks, overlays, annotated detections, QC plots
  inference.py         SteelSegmenter (overlap sliding-window inference)
  models/unetpp.py     U-Net++ with scratch or ResNet-34 encoder
  utils.py             seeding, device, checkpoint save/load (config inside)
data/raw/images/       <-- put your steel-strip images here
data/raw/train.csv     <-- put your annotations here (see below)
data/processed/        generated masks/, splits.csv, tiles.csv, stats.json
checkpoints/           copy a frozen best.pth here for deployment
outputs/<exp-name>/    best.pth, last.pth, history.json, qc/
outputs/predictions/   CLI prediction results
outputs/validation/    locked-evaluation reports
```

## Setup

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```
The CUDA wheel command is the tested Windows/Python 3.11 build for this RTX
3050 and includes its CUDA runtime. If you use another Python version or this
build is no longer available, use the [official PyTorch selector](https://pytorch.org/get-started/locally/).
Verify CUDA is visible before training:

```powershell
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
```

The original five-class profile uses batch size 16, mixed precision, cached
preprocessing, and decoder activation checkpointing; a real-data batch used
about 2.0 GiB peak VRAM here. When other applications reduce available VRAM,
use `--batch-size 8 --grad-accumulation-steps 2`. Lower `data.tile_size` only
after regenerating tiles with `python prepare_data.py --tile-size N` and
matching training/inference settings.

## Four-channel multi-label framework (M01–M04)

The original `train.py` and five-class U-Net++ pipeline remain the historical
baseline. The new pipeline writes an independent binary target for each
neutral dataset ID (`class_1` through `class_4`) alongside the legacy masks.
It does not assume the metallurgical meaning of those IDs. Invalid RLEs are
quarantined instead of being silently interpreted as defect-free examples.
The repaired split audit includes 12,555 images; 13 malformed/conflicting
images are quarantined. No confirmed near-duplicate group crosses a split.
There are 64 remaining cross-split perceptual-hash candidates that did not
pass the strict pixel-similarity confirmation threshold, so they are not
counted as confirmed duplicate leaks. See `data/processed/audit_report.json`.

| ID | Architecture | Encoder |
|---|---|---|
| M01 | U-Net++ (preserved project implementation) | ResNet-34 |
| M02 | U-Net (segmentation-models-pytorch) | EfficientNet-B0 |
| M03 | Feature Pyramid Network (segmentation-models-pytorch) | EfficientNet-B0 |
| M04 | DeepLabV3+ (segmentation-models-pytorch) | ResNet-18 |

Each model produces four independent logits, trained with BCE-with-logits +
soft Dice, AdamW, CUDA AMP, gradient accumulation, optional activation
checkpointing, cosine learning-rate scheduling, and early stopping. The model
configs use batch 2 / accumulation 8 for M01 and batch 4 / accumulation 4 for
M02–M04 (effective batch size 16), with ImageNet normalization matched between
training and full-image inference. These are starting configurations, not
claims that full training has been completed.

Real-data CUDA smoke profile on the RTX 3050 (no full training run):

| Model | Parameters | Batch × accumulation | Peak allocated VRAM | Train step | Estimated hours/epoch | Estimated total (early stop / 40 epochs) |
|---|---:|---:|---:|---:|---:|---:|
| M01 U-Net++ / ResNet-34 | 26.19M | 2 × 8 | 0.593 GiB | 0.187 s | 1.78 | 20.8 / 121.0 |
| M02 U-Net / EfficientNet-B0 | 6.25M | 4 × 4 | 0.491 GiB | 0.295 s | 1.40 | 16.4 / 95.4 |
| M03 FPN / EfficientNet-B0 | 5.76M | 4 × 4 | 0.496 GiB | 0.221 s | 1.05 | 12.3 / 71.6 |
| M04 DeepLabV3+ / ResNet-18 | 12.33M | 4 × 4 | 0.344 GiB | 0.128 s | 0.61 | 7.2 / 41.6 |

Durations are compute-based estimates from repeated real-batch train/validation
steps, with a 1.3x–1.7x overhead allowance; they are not measured full-run
times. They include tile-level validation, not final full-image evaluation.
Full allocated/reserved memory, validation-step timings, and exact estimates
are recorded in `outputs/multilabel/smoke_test_report.json`.

```powershell
# Regenerate legacy and independent masks/splits/tiles after data changes
python prepare_data.py

# Audit raw files/annotations and image-level split isolation
python audit_dataset.py --expected-images 12568

# Co-locate verified duplicates; conflicting-label duplicate groups are quarantined
python repair_duplicate_splits.py --groups data/processed/near_duplicate_groups.csv
python audit_dataset.py --expected-images 12568

python check_data.py

# Profile focused real-data CUDA steps for all four models before full runs
python smoke_test_multilabel.py --repeats 3

# Start or resume one selected model only after reviewing its configuration
python train_multilabel.py --config experiments/configs/M01_unetpp_resnet34.yaml
python train_multilabel.py --config experiments/configs/M01_unetpp_resnet34.yaml `
  --resume outputs/multilabel/m01/last.pth

# Evaluate full validation images with overlap blending and independent sigmoid
python evaluate_multilabel.py --checkpoint outputs/multilabel/m01/best.pth --split val
```

The audit report is written to `data/processed/audit_report.json`; smoke-test
measurements and compute-only runtime estimates are written to
`outputs/multilabel/smoke_test_report.json`. Full-image metrics distinguish
competition-style per-image/per-class Dice (empty/empty = 1), positive-mask
Dice, and pooled pixel Dice; image-level classification and false-alarm/miss
rates are reported separately. Do not evaluate the held-out test split until
model selection and thresholds are frozen.
Training early stopping uses mean per-class pooled Dice on the tile validation
set (classes absent from both target and prediction are excluded); it is a
training proxy, not a substitute for the full-image validation report.

## Phase 3 experiment console

Run the new four-channel experiments through the central console. Starting
`python console.py` opens the interactive menu and never starts training by
itself. The console reports the actual system/GPU information, resolves each
model's own settings, displays the selected image/tile counts and estimates,
and keeps test data reserved. Read [TRAINING_GUIDE.md](./TRAINING_GUIDE.md)
before launching any actual GPU work.

```powershell
# Resolve settings only; no training or GPU benchmark is run
python console.py train --model M04 --epochs 2 --train-percent 5 --val-percent 10 --pilot --dry-run

# Explicitly run the sample sequential queue after reviewing all four plans
python console.py queue --config experiments/queues/initial_model_comparison.yaml

# Explicitly run a GPU benchmark after reviewing its planned profiles
python console.py benchmark --model M04
```

For per-model optimizer-aware throughput tuning, first inspect the profile plan.
The dry run performs no CUDA work; running `optimize` explicitly executes
temporary backward/optimizer steps to measure stable end-to-end throughput,
optimizer-state VRAM, and loader settings:

```powershell
python console.py optimize --model M04 --dry-run
python console.py optimize --all --dry-run
python console.py optimize --model M04
python console.py optimize --all
python console.py train --model M04 --epochs 10 --train-percent 40 --optimized --dry-run
```

Use `python console.py profile --model M04` to measure DataLoader versus
fixed-GPU throughput and sample utilization over time. The resumable
`python console.py build-cache --tile 256x256` command precomputes uint8
train/validation tiles only; run its dry run first because the cache may
require substantial disk space. Training verifies exact per-class
ground-truth mask pixel conservation before the model starts, keeps every
defect tile, and deterministically samples the configured fraction of empty
tiles each epoch. Validation and test are never subsampled.

Each model receives its own recommendation under
`outputs/optimization/recommendations/`; JSON/CSV comparisons are timestamped
under `outputs/optimization/reports/`. `train --optimized` uses measured
settings only after the user runs optimization, and explicit CLI options take
precedence. Profiles preserve AMP, target the original effective batch where
possible, compare checkpointing, channels-last, cuDNN and DataLoader factors,
and keep 10% VRAM headroom by default. Batch sizes that fail or exceed safe
headroom are skipped. The recommendation records effective-batch changes and
does not save model checkpoints. Training supports periodic validation and a
deterministic validation subset, then runs full selected-validation tile
evaluation on the best checkpoint. Per-run hardware telemetry records GPU
utilization, temperature, SM clock, power state, and supported throttling
indicators. See [TRAINING_GUIDE.md](./TRAINING_GUIDE.md) for ordered manual
commands and safeguards.

Train and validation percentages select nested, deterministic subsets of the
existing image-level splits before tile selection. A seed and percentage
shared across models produce the same image IDs. Rectangular tiles can be
specified with `--tile-shape 256x512` or `--tile-shape 256x800`; both
dimensions must be multiples of 32. The console supports independent settings
for queued models, checkpoint resume, linked extension/fine-tuning, pause and
recovery, and validation-only evaluation. No real Phase 3 training or
benchmark is included in the software-verification results.
No Phase 3.2 throughput optimization has been run; optimization and training
remain explicit user-run commands.

## Dataset format expected

Severstal-style layout (adjust `--img-dir` / `--csv` flags if yours differs):

```
data/raw/images/<image_id>.jpg
data/raw/train.csv      ImageId_ClassId, EncodedPixels   (one row per class present)
```

Also accepted by `prepare_data.py`: `ImageId + ClassId + EncodedPixels`, or
wide `Class_1..Class_4` columns. Images with no annotation rows are kept as
normal (defect-free) examples. Annotation rows for images not present in the
image directory are skipped with a warning, so they cannot create tiles that
fail later during training.

## Run order

```powershell
# 1) Decode RLE -> masks, stratified split (~77/11.5/11.5), tile manifest
python prepare_data.py

# 1b) Check the expanded dataset before any multi-label training
python audit_dataset.py --expected-images 12568
# Required if the audit reports any high-confidence duplicate groups
python repair_duplicate_splits.py --groups data/processed/near_duplicate_groups.csv
python audit_dataset.py --expected-images 12568
python check_data.py

# 2) Train (defaults = Exp 2 champion recipe). Quick smoke run: --epochs 2
python train.py --exp-name exp2_resnet34_unetpp

# 2b) Optional audits / single-factor upgrades (see experiments/README.md)
python check_data.py
python train.py --exp-name exp2_aspp --aspp            # multi-scale bottleneck A/B
python train.py --exp-name exp2_deepsup --deep-supervision

# 3) Locked evaluation on the validation split (full images, overlap inference)
python validate.py --checkpoint outputs/exp2_resnet34_unetpp/best.pth --split val

# 3b) Calibrate per-class thresholds on validation, then re-evaluate with them
python calibrate_thresholds.py --checkpoint outputs/exp2_resnet34_unetpp/best.pth
python validate.py --checkpoint outputs/exp2_resnet34_unetpp/best.pth --split val `
    --thresholds outputs/calibration/thresholds.json --tta

# 3c) Conformal Risk Control: thresholds with a statistical risk guarantee
#     fnr alpha=0.15 -> expected missed defect share <= 15% on unseen data
python conformal_calibrate.py --checkpoint outputs/exp2_resnet34_unetpp/best.pth --risk fnr --alpha 0.15
python validate.py --checkpoint outputs/exp2_resnet34_unetpp/best.pth --split val `
    --crc-thresholds outputs/conformal/thresholds_crc.json
# Every detection also carries structured attributes (shape, direction,
# position, scale, polarity, saliency) + a template description sentence.

# 4a) CLI inference on one image / a folder
python predict.py --checkpoint outputs/exp2_resnet34_unetpp/best.pth --input data/raw/images/xxx.jpg

# 4b) Web app
streamlit run app.py
```

## Key design points (from the deck)

- **Pixel-level segmentation**, not defect/no-defect classification or boxes.
- **256×256 tiles + CLAHE + augmentation**, AdamW, mixed precision (AMP).
- **Rare-defect-aware sampling**: tiles containing rare classes (roll mark,
  edge crack) are oversampled; validation is ~97.8% background pixels, so
  plain sampling would drown rare classes. Losses: Focal + Tversky + Dice.
- **Overlap inference** (stride 192) blends predictions across tile borders.
- **Per-class Dice/IoU always reported** — Exp 5 scored 0.3204 overall while
  edge-crack (class 4) Dice was 0.0000; a single aggregate hides that.
- **Freeze + audit**: the training config (incl. CLAHE on/off, encoder, tile
  size) is stored *inside* each checkpoint, and inference reads it from
  there. Never change preprocessing at inference without retraining.
- **Controlled experiments**: change one factor at a time from the Exp 2
  champion (multi-scale only / boundary only / new loss only), measure on
  validation, retain or reject. See `experiments/experiments.json`.

## Roadmap (deck)

1. Audit preprocessing/checkpoint consistency + independently verify scores.
2. Improve rare classes (sampling, thresholds, loss) on validation only.
3. Freeze model + threshold; one unbiased evaluation on the 998-image test set.
4. Pilot with human inspectors: latency, misses, drift, human-review outcomes.
5. Scale: fine-tune per grade/lighting/camera, integrate with plant systems.

## Notes / known TODOs for the owner

- Two different headline numbers appear in the deck for the champion
  (0.5286 tile-val Dice vs 57.5% in the model-comparison chart) — audit which
  evaluation produced each before quoting externally.
- `validate.py --split test` should be run once, after freezing.
- Swap in multi-scale / boundary-aware variants as single-factor experiments
  from Exp 2; keep each change behind a config flag so it can be A/B'd.
