"""Step 2 - train U-Net++ (AdamW + mixed precision + rare-aware sampling).

    python prepare_data.py                       # once, creates masks/tiles
    python train.py                              # Exp 2 champion recipe
    python train.py --exp-name exp5_test --loss focal_tversky --encoder scratch
    python train.py --epochs 5 --batch-size 4    # quick smoke run

Outputs in outputs/<exp-name>/ : best.pth, last.pth, history.json, qc/*.png
The full config is saved inside each checkpoint (freeze + audit step).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from src.config import PROJECT_ROOT, load_config, resolve_path
from src.dataset import SteelTileDataset, compute_tile_weights
from src.loss import build_loss
from src.metrics import MetricsAccumulator
from src.models import build_model
from src.utils import get_device, save_checkpoint, set_seed
from src.visualize import save_qc_figure


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None,
              grad_clip: float = 1.0, amp: bool = True,
              grad_accumulation_steps: int = 1, channels_last: bool = False):
    training = optimizer is not None
    model.train(training)
    metrics = MetricsAccumulator()
    total_loss = torch.zeros((), device=device)
    confusion = torch.zeros((metrics.num_classes, metrics.num_classes),
                            dtype=torch.int64, device=device)
    seen = 0
    accumulation_steps = max(1, int(grad_accumulation_steps))
    num_batches = len(loader)
    if training:
        optimizer.zero_grad(set_to_none=True)
    for batch_idx, (images, masks) in enumerate(
            tqdm(loader, leave=False, disable=not training)):
        if channels_last:
            images = images.to(device, non_blocking=True,
                               memory_format=torch.channels_last)
        else:
            images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        with torch.set_grad_enabled(training):
            with torch.autocast(device_type="cuda", enabled=amp and device == "cuda"):
                logits = model(images)
                if isinstance(logits, tuple):
                    # Deep supervision: main head + discounted auxiliary heads.
                    main_logits, aux_logits = logits
                    loss = criterion(main_logits, masks) + 0.3 * sum(
                        criterion(aux, masks) for aux in aux_logits)
                    logits = main_logits
                else:
                    loss = criterion(logits, masks)
            if training:
                group_start = (batch_idx // accumulation_steps) * accumulation_steps
                group_size = min(accumulation_steps, num_batches - group_start)
                scaled_loss = loss / group_size
                if scaler is not None:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                should_step = ((batch_idx + 1) % accumulation_steps == 0
                               or batch_idx + 1 == num_batches)
                if should_step:
                    if scaler is not None:
                        scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    if scaler is not None:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

        predictions = logits.argmax(dim=1)
        encoded = (masks * metrics.num_classes + predictions).reshape(-1)
        confusion += torch.bincount(
            encoded, minlength=metrics.num_classes ** 2
        ).reshape(metrics.num_classes, metrics.num_classes)
        total_loss += loss.detach() * len(images)
        seen += len(images)
    metrics.confusion += confusion.cpu().numpy()
    return float((total_loss / max(seen, 1)).item()), metrics.compute()


def save_sample_qc(model, val_dataset, out_dir: Path, device, max_images: int = 6):
    """Prediction overlays on the first val tiles (visual QC in the deck)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    with torch.no_grad():
        for i in range(min(max_images, len(val_dataset))):
            image_t, mask_t = val_dataset[i]
            logits = model(image_t.unsqueeze(0).to(device))
            if isinstance(logits, tuple):
                logits = logits[0]
            pred = logits.argmax(dim=1)[0].cpu().numpy().astype("uint8")
            image = (image_t.numpy().transpose(1, 2, 0)[:, :, 0] * 255).astype("uint8")
            save_qc_figure(image, mask_t.numpy().astype("uint8"), pred,
                           out_dir / f"qc_tile_{i:02d}.png", title=f"val tile {i}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--exp-name", default="exp2_resnet34_unetpp")
    parser.add_argument("--encoder", choices=["resnet34", "scratch"], default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accumulation-steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--loss", choices=["dice_ce", "focal_tversky", "combined"], default=None)
    parser.add_argument("--tile-size", type=int, default=None)
    parser.add_argument("--aspp", action="store_true",
                        help="enable multi-scale ASPP bottleneck (single-factor experiment)")
    parser.add_argument("--deep-supervision", action="store_true",
                        help="enable deep supervision auxiliary heads")
    parser.add_argument("--no-clahe", action="store_true", help="disable CLAHE preprocessing")
    parser.add_argument("--no-rare-sampling", action="store_true")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--resume", default=None, help="checkpoint to resume weights/optimizer from")
    parser.add_argument("--qc-every", type=int, default=5)
    args = parser.parse_args()

    config = load_config(args.config)
    data_cfg, model_cfg = config.setdefault("data", {}), config.setdefault("model", {})
    train_cfg = config.setdefault("training", {})
    if args.aspp: model_cfg["use_aspp"] = True
    if args.deep_supervision: model_cfg["deep_supervision"] = True
    if args.encoder: model_cfg["encoder"] = args.encoder
    if args.tile_size is not None: data_cfg["tile_size"] = args.tile_size
    if args.no_clahe: data_cfg["use_clahe"] = False
    if args.no_rare_sampling: train_cfg["rare_sampling"] = False
    epochs = args.epochs if args.epochs is not None else train_cfg.get("epochs", 40)
    batch_size = args.batch_size if args.batch_size is not None else train_cfg.get("batch_size", 1)
    accumulation_steps = (args.grad_accumulation_steps if args.grad_accumulation_steps is not None
                          else train_cfg.get("gradient_accumulation_steps", 1))
    lr = args.lr if args.lr is not None else train_cfg.get("lr", 3e-4)
    loss_mode = args.loss or train_cfg.get("loss", "combined")
    workers = args.workers if args.workers is not None else data_cfg.get("num_workers", 4)
    tile_size = data_cfg.get("tile_size", 256)
    use_clahe = data_cfg.get("use_clahe", True)
    if epochs < 1 or batch_size < 1 or accumulation_steps < 1 or workers < 0 or lr <= 0:
        raise ValueError("epochs, batch size, accumulation steps, and learning rate must be positive; "
                         "workers cannot be negative.")
    set_seed(args.seed if args.seed is not None else train_cfg.get("seed", 42))
    device = get_device()
    channels_last = bool(train_cfg.get("channels_last", True)) and device == "cuda"
    if device == "cuda":
        properties = torch.cuda.get_device_properties(0)
        print(f"GPU: {properties.name} ({properties.total_memory / 1024 ** 3:.1f} GiB)")
        torch.backends.cudnn.benchmark = bool(train_cfg.get("cudnn_benchmark", True))
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        print("WARNING: CUDA is unavailable; training will use CPU. Install a CUDA-enabled "
              "PyTorch build and verify `torch.cuda.is_available()` before training.")
    print(f"Device: {device} | encoder={model_cfg.get('encoder')} | loss={loss_mode} "
          f"| clahe={use_clahe} | rare_sampling={train_cfg.get('rare_sampling', True)} "
          f"| batch={batch_size} x accumulation={accumulation_steps}")

    tiles_csv = resolve_path(data_cfg.get("tiles_csv", "data/processed/tiles.csv"))
    if not tiles_csv.exists():
        raise FileNotFoundError(f"{tiles_csv} not found. Run `python prepare_data.py` first.")
    img_dir = resolve_path(data_cfg.get("img_dir", "data/raw/images"))
    mask_dir = resolve_path(data_cfg.get("mask_dir", "data/processed/masks"))

    train_ds = SteelTileDataset(tiles_csv, img_dir, mask_dir, split="train",
                                tile_size=tile_size, use_clahe=use_clahe, augment=True)
    val_ds = SteelTileDataset(tiles_csv, img_dir, mask_dir, split="val",
                              tile_size=tile_size, use_clahe=use_clahe, augment=False)
    print(f"Train tiles: {len(train_ds)} | Val tiles: {len(val_ds)}")

    sampler = None
    if train_cfg.get("rare_sampling", True):
        weights = compute_tile_weights(
            tiles_csv, mask_dir, split="train", tile_size=tile_size,
            rare_boost={int(k): float(v) for k, v in config.get("rare_class_boost", {}).items()})
        sampler = WeightedRandomSampler(weights, num_samples=len(train_ds), replacement=True)
        print("Rare-defect-aware sampling enabled.")
    loader_options = {
        "num_workers": workers,
        "pin_memory": device == "cuda",
        "persistent_workers": workers > 0,
    }
    if workers > 0:
        loader_options["prefetch_factor"] = 2
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler,
                              shuffle=sampler is None, drop_last=False, **loader_options)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, **loader_options)

    model = build_model(encoder=model_cfg.get("encoder", "resnet34"),
                        encoder_weights=model_cfg.get("encoder_weights", "imagenet"),
                        in_channels=model_cfg.get("in_channels", 3),
                        num_classes=model_cfg.get("num_classes", 5),
                        deep_supervision=model_cfg.get("deep_supervision", False),
                        use_aspp=model_cfg.get("use_aspp", False),
                        gradient_checkpointing=model_cfg.get("gradient_checkpointing", False)).to(device)
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    criterion = build_loss(loss_mode, train_cfg.get("class_weights")).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                  weight_decay=train_cfg.get("weight_decay", 1e-4),
                                  foreach=False)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    amp_enabled = bool(train_cfg.get("amp", True)) and device == "cuda"
    scaler = torch.amp.GradScaler("cuda") if amp_enabled else None

    start_epoch, best_dice = 0, -1.0
    if args.resume:
        from src.utils import load_checkpoint
        ckpt = load_checkpoint(args.resume)
        model.load_state_dict(ckpt["model_state"])
        if "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = int(ckpt.get("epoch", 0))
        print(f"Resumed from {args.resume} at epoch {start_epoch}")

    exp_dir = PROJECT_ROOT / "outputs" / args.exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    history = []

    for epoch in range(start_epoch, epochs):
        train_loss, train_metrics = run_epoch(
            model, train_loader, criterion, device, optimizer, scaler,
            grad_clip=train_cfg.get("grad_clip", 1.0), amp=amp_enabled,
            grad_accumulation_steps=accumulation_steps, channels_last=channels_last)
        val_loss, val_metrics = run_epoch(
            model, val_loader, criterion, device, amp=amp_enabled,
            channels_last=channels_last)
        scheduler.step()

        record = {
            "epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss,
            "train_mean_defect_dice": train_metrics["mean_defect_dice"],
            "val_mean_defect_dice": val_metrics["mean_defect_dice"],
            "val_mean_defect_iou": val_metrics["mean_defect_iou"],
            "val_per_class": val_metrics["per_class"],
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(record)
        print(f"Epoch {epoch + 1}/{epochs} train_loss={train_loss:.4f} "
              f"val_loss={val_loss:.4f} val_mean_defect_dice={val_metrics['mean_defect_dice']:.4f} "
              f"per-class=" + ", ".join(
                  f"{k}:{v['dice']:.3f}" for k, v in val_metrics["per_class"].items() if k != "background"))

        save_checkpoint(exp_dir / "last.pth", model, optimizer, epoch=epoch + 1,
                        metrics=record, config=config)
        (exp_dir / "history.json").write_text(json.dumps(history, indent=2))
        if val_metrics["mean_defect_dice"] > best_dice:
            best_dice = val_metrics["mean_defect_dice"]
            save_checkpoint(exp_dir / "best.pth", model, optimizer, epoch=epoch + 1,
                            metrics=record, config=config)
            print(f"  -> new best ({best_dice:.4f}) saved to best.pth")
        if args.qc_every and (epoch + 1) % args.qc_every == 0:
            try:
                save_sample_qc(model, val_ds, exp_dir / "qc", device)
            except Exception as exc:  # QC plots must never kill a training run
                print(f"  WARNING: QC figure saving failed: {exc}")

    print(f"Done. Best val Mean Defect Dice: {best_dice:.4f} | checkpoints in {exp_dir}")


if __name__ == "__main__":
    main()
