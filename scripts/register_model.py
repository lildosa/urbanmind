"""Register a trained model checkpoint and generate its canonical model_card.json."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from ml.evaluation.metrics import sha256_file


def register_model(
    model_name: str,
    *,
    checkpoints_root: Path = Path("artifacts/checkpoints"),
    version: str = "0.1.0",
) -> Path:
    """Validate best.pt, metrics.json, and config.yaml and write model_card.json."""
    model_dir = checkpoints_root / model_name
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {model_dir}")

    ckpt_path = model_dir / "best.pt"
    metrics_path = model_dir / "metrics.json"
    config_path = model_dir / "config.yaml"

    for required_file in (ckpt_path, metrics_path, config_path):
        if not required_file.is_file():
            raise FileNotFoundError(f"Missing required artifact file: {required_file}")

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or "model" not in cfg:
        raise ValueError(f"Invalid config.yaml in {model_dir}")

    model_cfg = cfg["model"]
    bands = list(model_cfg["bands"])
    res_range = list(model_cfg["resolution_range_m"])
    if len(bands) != int(model_cfg["in_channels"]):
        raise ValueError("Band list length does not match in_channels in config.yaml.")
    if len(res_range) != 2 or float(res_range[0]) <= 0 or float(res_range[1]) < float(res_range[0]):
        raise ValueError("resolution_range_m must be [min_m, max_m] with 0 < min_m <= max_m.")

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    for metric_key in ("precision", "recall", "f1", "iou", "threshold", "confusion_matrix"):
        if metric_key not in metrics:
            raise ValueError(f"metrics.json is missing required field '{metric_key}'.")

    checkpoint_sha256 = sha256_file(ckpt_path)
    card: dict[str, Any] = {
        "model_name": str(model_cfg.get("name", model_name)),
        "version": version,
        "dataset": str(model_cfg["dataset"]),
        "encoder_name": str(model_cfg.get("encoder_name", "resnet34")),
        "normalization_mode": "levir_rgb" if model_cfg["dataset"] == "levir_cd" else "oscd_s2",
        "bands": bands,
        "resolution_range_m": [float(res_range[0]), float(res_range[1])],
        "freeze_encoder_stages": int(model_cfg.get("freeze_encoder_stages", 0)),
        "threshold": float(metrics["threshold"]),
        "checkpoint_path": str(ckpt_path.resolve()),
        "checkpoint_sha256": checkpoint_sha256,
        "metrics": {
            "precision": float(metrics["precision"]),
            "recall": float(metrics["recall"]),
            "f1": float(metrics["f1"]),
            "iou": float(metrics["iou"]),
            "confusion_matrix": metrics["confusion_matrix"],
            "split": metrics.get("split", "test"),
            "seed": metrics.get("seed"),
        },
        "registered_at": datetime.now(UTC).isoformat(),
    }

    card_path = model_dir / "model_card.json"
    card_path.write_text(json.dumps(card, indent=2), encoding="utf-8")
    return card_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Register trained model artifacts into model_card.json."
    )
    parser.add_argument(
        "model_name", type=str, help="Subdirectory name under artifacts/checkpoints/."
    )
    parser.add_argument(
        "--checkpoints-root",
        type=Path,
        default=Path("artifacts/checkpoints"),
    )
    parser.add_argument("--version", type=str, default="0.1.0")
    args = parser.parse_args()

    card_path = register_model(
        args.model_name,
        checkpoints_root=args.checkpoints_root,
        version=args.version,
    )
    print(f"Registered model card: {card_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
