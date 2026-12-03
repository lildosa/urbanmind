"""Evaluate a trained checkpoint on val/test tiles and write metrics.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from ml.evaluation.metrics import (
    compute_confusion_matrix,
    find_best_threshold,
    metrics_from_confusion_matrix,
    sha256_file,
)
from ml.models.siamese_unet import SiameseUNet, SiameseUNetConfig
from ml.preprocessing.manifests import SplitName
from ml.training.config import TrainConfig, load_train_config
from ml.training.dataset import TiledChangeDataset


@torch.no_grad()
def evaluate_checkpoint(
    cfg: TrainConfig,
    checkpoint_path: Path,
    *,
    split: SplitName = "test",
    sweep_threshold: bool = False,
) -> dict[str, Any]:
    """Evaluate checkpoint on the specified split and return metrics dictionary."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    arch = SiameseUNetConfig(
        encoder_name=cfg.model.encoder_name,
        in_channels=cfg.model.in_channels,
        pretrained=False,
        freeze_encoder_stages=cfg.model.freeze_encoder_stages,
    )
    model = SiameseUNet(arch).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    ds = TiledChangeDataset(Path(cfg.manifest_path), split=split, augmentations=None, seed=cfg.seed)
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)

    all_probs: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    all_masks: list[np.ndarray] = []

    for img_a, img_b, target, valid_mask in loader:
        img_a = img_a.to(device)
        img_b = img_b.to(device)
        logits = model(img_a, img_b)
        probs = torch.sigmoid(logits).squeeze(1).cpu().numpy()
        all_probs.append(probs)
        all_targets.append(target.squeeze(1).numpy())
        all_masks.append(valid_mask.numpy())

    probs_cat = np.concatenate(all_probs, axis=0)
    targets_cat = np.concatenate(all_targets, axis=0)
    masks_cat = np.concatenate(all_masks, axis=0)

    if sweep_threshold and split == "val":
        metrics = find_best_threshold(probs_cat, targets_cat, valid_mask=masks_cat)
    else:
        threshold = float(ckpt.get("best_threshold", 0.5))
        cm = compute_confusion_matrix(
            probs_cat,
            targets_cat,
            threshold=threshold,
            valid_mask=masks_cat,
        )
        metrics = metrics_from_confusion_matrix(cm, threshold=threshold)

    return {
        "model_name": cfg.model.name,
        "dataset": cfg.model.dataset,
        "split": split,
        "seed": cfg.seed,
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "epoch": int(ckpt.get("epoch", 0)),
        "bands": list(cfg.model.bands),
        "resolution_range_m": list(cfg.model.resolution_range_m),
        **metrics.to_dict(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Siamese U-Net checkpoint.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--sweep-threshold",
        action="store_true",
        help="Only valid on --split val; sweep threshold instead of using checkpoint threshold.",
    )
    args = parser.parse_args()

    if args.sweep_threshold and args.split != "val":
        parser.error("--sweep-threshold may only be used on the validation split.")

    cfg = load_train_config(args.config)
    payload = evaluate_checkpoint(
        cfg,
        args.checkpoint,
        split=args.split,
        sweep_threshold=args.sweep_threshold,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
