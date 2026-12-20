# Experiments: what was added, how to A/B it, and what's next

Rule from the deck: **change ONE major factor from the Exp 2 champion →
measure on validation → retain or reject.** Every flag below is off by
default, so the champion recipe is unchanged unless you opt in.

## Implemented upgrades (all single-factor testable)

| Upgrade | How to enable | Expected effect | Cost |
|---|---|---|---|
| Flip-TTA at inference | `inference.tta: true` in config, or `predict.py --tta` | Usually +0.5–2 pts Dice, no retraining | ~2× latency |
| Per-class threshold calibration | `python calibrate_thresholds.py --checkpoint <best.pth>` then `--thresholds outputs/calibration/thresholds.json` in predict/validate/app | Fixes rare-class recall/precision trade-off per class | One val pass |
| ASPP multi-scale bottleneck | `train.py --aspp` (or `model.use_aspp: true`) | Helps size-varying defects (hairline scratch vs broad scale) | Small param/latency ↑ |
| Deep supervision | `train.py --deep-supervision` | Better gradient flow to deep nested nodes | Training only |
| Morphological closing | `inference.morphology: true` / `predict.py --morphology` | Bridges 1px gaps in thin scratches | May merge close components |
| Boundary F1 reporting | automatic in `validate.py` (`--no-boundary-f1` to skip) | Separates "right region, sloppy edge" from true misses | Small eval time |
| Uncertainty map | `predict.py --save-uncertainty`; in every result/report | Highlights pixels for human review (human-in-the-loop) | None (from prob map) |
| Severity grading | automatic per detection (minor/moderate/severe by area %) | Operator/PLC-friendly triage | None |
| Data audit | `python check_data.py` | Catches missing/misaligned masks, split leakage before training | Seconds–minutes |
| ONNX export | `python export_onnx.py --checkpoint <best.pth> --verify` | Edge deployment path (onnxruntime/TensorRT) | None |
| Conformal Risk Control thresholds | `python conformal_calibrate.py --risk fnr --alpha 0.15` (or `--risk fdr`), then `--crc-thresholds` in predict/validate | Statistically controlled expected FNR/FDR ≤ α instead of Dice-max threshold (Shen & Liu 2504.17721) | One calibration pass; needs disjoint calibration split |
| Structured attributes + descriptions | automatic per detection (`src/attributes.py`): shape, direction, position, scale, polarity, saliency + T4 template sentence (SteelDefectX 2603.21824) | Operator-readable defect reports without any LLM | None (from mask+image) |

Suggested A/B order from Exp 2 (one at a time, validation only):
1. Calibrate thresholds (free, no retrain) → 2. Flip-TTA (free) →
3. `--deep-supervision` → 4. `--aspp` → 5. morphology.
Keep a row per experiment in `experiments.json` with per-class Dice, not
just the mean (Exp 5 lesson).

## Four-channel framework (Phase 2)

The historical five-class result remains unchanged. M01–M04 use neutral
`class_1`–`class_4` channels, independent sigmoid logits, and a common
BCE-with-logits + soft Dice loss. Model definitions and their GPU-safe
starting configurations are in `experiments/configs/`. Run
`python smoke_test_multilabel.py --repeats 3` before any full experiment;
the smoke report records peak allocated/reserved VRAM, parameter count, real
batch timings, and a compute-based epoch-duration estimate. Do not treat
these preliminary estimates as measured full-training times.

The architecture implementations follow established methods, using the
maintained `segmentation-models-pytorch` library where appropriate:

- U-Net++: Zhou et al., [Nested U-Net (2018)](https://arxiv.org/abs/1807.10165).
- U-Net: Ronneberger et al., [U-Net (2015)](https://arxiv.org/abs/1505.04597).
- EfficientNet-B0 encoder: Tan and Le, [EfficientNet (2019)](https://arxiv.org/abs/1905.11946).
- FPN: Lin et al., [Feature Pyramid Networks (2017)](https://arxiv.org/abs/1612.03144).
- DeepLabV3+: Chen et al., [Encoder-Decoder with Atrous Separable Convolution (2018)](https://arxiv.org/abs/1802.02611).

## Ideas not yet implemented (prioritised)

**High value / medium effort**
1. **EMA of weights** during training (Polyak averaging) — often +Dice and
   smoother checkpoints; evaluate EMA vs raw on validation, save the winner.
2. **Defect copy-paste augmentation** — cut defect regions from tiles that
   have them and paste onto normal tiles (mask-aware). Directly attacks
   rare-class scarcity (edge cracks) beyond oversampling.
3. **Lovász-Softmax / boundary loss** — Lovász optimises IoU directly;
   a boundary-weighted loss targets the edge quality that boundary-F1 now
   measures. (Deck's planned "boundary ONLY" experiment.)
4. **Stronger/backbone swap as a single factor** — ResNet-50, EfficientNet-B0
   or ConvNeXt-Tiny (via `timm`) as the U-Net++ encoder, ImageNet weights.
   Keep decoder/loss/data identical to isolate the effect.

**Medium value / medium effort**
5. **Self-training / pseudo-labelling** — predict on unlabelled plant images,
   keep high-confidence regions (low uncertainty), retrain. The uncertainty
   map already produced by inference is the selection signal.
6. **Active learning loop** — route high-uncertainty pilot images to
   inspectors for annotation; each round targets exactly the failure modes.
7. **Domain adaptation per grade/lighting** — fine-tune only BN layers (or
   last decoder stage) per steel grade; monitor input intensity/texture
   drift vs training stats before trusting predictions.
8. **Multi-scale TTA** — predict at 0.85×/1.0×/1.15× tile scales in addition
   to flips; helps very large/small defects. Costs latency linearly.

**Deployment**
9. **ONNX → TensorRT FP16** on the edge GPU, with a latency budget test
   (`validate.py` already reports mean ms/image — set your plant's limit).
10. **Drift & quality monitoring** — dashboard of mean uncertainty, defect
    rate by class, and input-image stats vs the validation baseline; alert
    when they drift (new grade, lighting change, camera fouling).
11. **PLC/operator integration** — severity + class + bbox from
    `detections.json` map directly onto alert rules; start assistive
    (human confirms), automate only after pilot evidence (deck roadmap).
