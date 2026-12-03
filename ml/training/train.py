"""Resumable AMP training loop for Siamese U-Net change detection."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from ml.evaluation.metrics import EvaluationMetrics, find_best_threshold
from ml.models.siamese_unet import SiameseUNet, SiameseUNetConfig
from ml.training.checkpointing import (
    get_git_commit_hash,
    load_last_checkpoint,
    restore_rng_states,
    save_best_checkpoint,
    save_last_checkpoint,
)
from ml.training.config import TrainConfig, load_train_config
from ml.training.dataset import TiledChangeDataset
from ml.training.losses import BCEDiceLoss

logger = logging.getLogger(__name__)


def set_reproducibility(seed: int, *, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch RNGs and configure deterministic flags."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def build_model_from_config(cfg: TrainConfig) -> SiameseUNet:
    """Instantiate SiameseUNet from TrainConfig."""
    arch = SiameseUNetConfig(
        encoder_name=cfg.model.encoder_name,
        in_channels=cfg.model.in_channels,
        pretrained=cfg.model.pretrained,
        freeze_encoder_stages=cfg.model.freeze_encoder_stages,
    )
    return SiameseUNet(arch)


def _train_one_epoch(
    model: SiameseUNet,
    loader: DataLoader[Any],
    criterion: BCEDiceLoss,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    *,
    use_amp: bool,
) -> float:
    """Run one training epoch and return mean loss."""
    model.train()
    total_loss = 0.0
    num_batches = 0

    for img_a, img_b, target, valid_mask in loader:
        img_a = img_a.to(device, non_blocking=True)
        img_b = img_b.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        valid_mask = valid_mask.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(img_a, img_b)
            loss = criterion(logits, target, valid_mask=valid_mask)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += float(loss.item())
        num_batches += 1

    return total_loss / max(1, num_batches)


@torch.no_grad()
def _validate_one_epoch(
    model: SiameseUNet,
    loader: DataLoader[Any],
    criterion: BCEDiceLoss,
    device: torch.device,
    *,
    use_amp: bool,
) -> tuple[float, EvaluationMetrics]:
    """Run validation epoch and select best probability threshold on val predictions."""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    all_probs: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    all_masks: list[np.ndarray] = []

    for img_a, img_b, target, valid_mask in loader:
        img_a = img_a.to(device, non_blocking=True)
        img_b = img_b.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        valid_mask = valid_mask.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(img_a, img_b)
            loss = criterion(logits, target, valid_mask=valid_mask)

        probs = torch.sigmoid(logits).squeeze(1).cpu().numpy()
        targets_np = target.squeeze(1).cpu().numpy()
        masks_np = valid_mask.cpu().numpy()

        all_probs.append(probs)
        all_targets.append(targets_np)
        all_masks.append(masks_np)
        total_loss += float(loss.item())
        num_batches += 1

    probs_cat = np.concatenate(all_probs, axis=0)
    targets_cat = np.concatenate(all_targets, axis=0)
    masks_cat = np.concatenate(all_masks, axis=0)
    metrics = find_best_threshold(probs_cat, targets_cat, valid_mask=masks_cat)
    return total_loss / max(1, num_batches), metrics


def _write_metrics_row(csv_path: Path, row: dict[str, Any], *, append: bool) -> None:
    """Write or append an epoch row to metrics.csv."""
    fieldnames = [
        "epoch",
        "train_loss",
        "val_loss",
        "val_precision",
        "val_recall",
        "val_f1",
        "val_iou",
        "val_threshold",
        "epoch_time_s",
        "peak_gpu_mb",
    ]
    file_exists = csv_path.is_file()
    mode = "a" if append and file_exists else "w"
    with csv_path.open(mode, newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if mode == "w":
            writer.writeheader()
        writer.writerow(row)


def run_training(
    cfg: TrainConfig,
    output_dir: Path,
    *,
    resume: bool = False,
) -> Path:
    """Execute resumable training and return path to best.pt."""
    set_reproducibility(cfg.seed, deterministic=cfg.deterministic)
    output_dir.mkdir(parents=True, exist_ok=True)
    git_commit = get_git_commit_hash()

    config_snapshot_path = output_dir / "config.yaml"
    config_dict = cfg.to_dict()
    config_snapshot_path.write_text(yaml.safe_dump(config_dict, sort_keys=False), encoding="utf-8")

    (output_dir / "run_meta.json").write_text(
        json.dumps(
            {
                "git_commit": git_commit,
                "seed": cfg.seed,
                "torch_version": torch.__version__,
                "cuda_available": torch.cuda.is_available(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = cfg.use_amp and device.type == "cuda"

    manifest_path = Path(cfg.manifest_path)
    train_ds = TiledChangeDataset(
        manifest_path,
        split="train",
        augmentations=cfg.augmentations,
        seed=cfg.seed,
    )
    val_ds = TiledChangeDataset(
        manifest_path,
        split="val",
        augmentations=None,
        seed=cfg.seed,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = build_model_from_config(cfg).to(device)
    criterion = BCEDiceLoss(
        bce_weight=cfg.bce_weight,
        dice_weight=cfg.dice_weight,
        pos_weight=cfg.pos_weight,
    ).to(device)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, cfg.epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    last_ckpt = output_dir / "last.pt"
    best_ckpt = output_dir / "best.pt"
    metrics_csv = output_dir / "metrics.csv"

    start_epoch = 1
    best_val_f1 = -1.0
    best_threshold = 0.5
    epochs_without_improvement = 0

    if resume:
        if not last_ckpt.is_file():
            raise FileNotFoundError(f"--resume requested, but checkpoint not found at {last_ckpt}.")
        state = load_last_checkpoint(last_ckpt, map_location=device)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        if state.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(state["scheduler_state_dict"])
        if state.get("scaler_state_dict") is not None:
            scaler.load_state_dict(state["scaler_state_dict"])
        restore_rng_states(state.get("rng_states", {}))
        start_epoch = int(state["epoch"]) + 1
        best_val_f1 = float(state["best_val_f1"])
        best_threshold = float(state["best_threshold"])
        epochs_without_improvement = int(state.get("epochs_without_improvement", 0))
        logger.info("Resumed training from epoch %d (best_val_f1=%.4f)", start_epoch, best_val_f1)

    for epoch in range(start_epoch, cfg.epochs + 1):
        epoch_start = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        try:
            train_loss = _train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                scaler,
                device,
                use_amp=amp_enabled,
            )
            val_loss, val_metrics = _validate_one_epoch(
                model,
                val_loader,
                criterion,
                device,
                use_amp=amp_enabled,
            )
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                logger.error(
                    "CUDA OutOfMemoryError at epoch %d with batch_size=%d. "
                    "Reduce batch_size (e.g., from %d to %d) in your YAML config and re-run "
                    "with --resume.",
                    epoch,
                    cfg.batch_size,
                    cfg.batch_size,
                    max(1, cfg.batch_size // 2),
                )
            raise

        scheduler.step()
        epoch_time_s = time.perf_counter() - epoch_start
        peak_gpu_mb = (
            torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
            if device.type == "cuda"
            else 0.0
        )

        if val_metrics.f1 > best_val_f1:
            best_val_f1 = val_metrics.f1
            best_threshold = val_metrics.threshold
            epochs_without_improvement = 0
            save_best_checkpoint(
                best_ckpt,
                model=model,
                epoch=epoch,
                best_val_f1=best_val_f1,
                best_threshold=best_threshold,
                config_dict=config_dict,
                git_commit=git_commit,
            )
        else:
            epochs_without_improvement += 1

        save_last_checkpoint(
            last_ckpt,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch,
            best_val_f1=best_val_f1,
            best_threshold=best_threshold,
            epochs_without_improvement=epochs_without_improvement,
            config_dict=config_dict,
            git_commit=git_commit,
        )

        _write_metrics_row(
            metrics_csv,
            {
                "epoch": epoch,
                "train_loss": f"{train_loss:.6f}",
                "val_loss": f"{val_loss:.6f}",
                "val_precision": f"{val_metrics.precision:.6f}",
                "val_recall": f"{val_metrics.recall:.6f}",
                "val_f1": f"{val_metrics.f1:.6f}",
                "val_iou": f"{val_metrics.iou:.6f}",
                "val_threshold": f"{val_metrics.threshold:.2f}",
                "epoch_time_s": f"{epoch_time_s:.2f}",
                "peak_gpu_mb": f"{peak_gpu_mb:.1f}",
            },
            append=resume or epoch > start_epoch,
        )

        logger.info(
            "Epoch %d/%d | train_loss=%.4f val_loss=%.4f val_f1=%.4f val_iou=%.4f "
            "thr=%.2f time=%.2fs peak_gpu=%.1fMB",
            epoch,
            cfg.epochs,
            train_loss,
            val_loss,
            val_metrics.f1,
            val_metrics.iou,
            val_metrics.threshold,
            epoch_time_s,
            peak_gpu_mb,
        )

        if epochs_without_improvement >= cfg.patience:
            logger.info(
                "Early stopping triggered after %d epochs without improvement.", cfg.patience
            )
            break

    return best_ckpt


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Train Siamese U-Net change detection model.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML training config.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for last.pt, best.pt, metrics.csv, and config.yaml.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from <output-dir>/last.pt.",
    )
    args = parser.parse_args()

    cfg = load_train_config(args.config)
    best_path = run_training(cfg, args.output_dir, resume=args.resume)
    print(f"Training complete. Best checkpoint: {best_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
