"""Typed YAML training configuration loader."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ModelArchConfig:
    """Model architecture parameters."""

    name: str
    dataset: str
    encoder_name: str = "resnet34"
    in_channels: int = 3
    bands: tuple[str, ...] = ("R", "G", "B")
    resolution_range_m: tuple[float, float] = (0.1, 2.0)
    pretrained: bool = True
    freeze_encoder_stages: int = 0


@dataclass(frozen=True)
class AugmentationConfig:
    """Paired augmentation toggles applied identically to Date A and Date B."""

    horizontal_flip: bool = True
    vertical_flip: bool = True
    rotate_90: bool = True
    brightness_jitter: float = 0.0


@dataclass(frozen=True)
class TrainConfig:
    """Complete reproducible configuration for a training run."""

    model: ModelArchConfig
    manifest_path: str
    epochs: int = 40
    batch_size: int = 8
    num_workers: int = 2
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    bce_weight: float = 0.5
    dice_weight: float = 0.5
    pos_weight: float = 1.0
    patience: int = 8
    seed: int = 42
    use_amp: bool = True
    deterministic: bool = True
    augmentations: AugmentationConfig = AugmentationConfig()

    def to_dict(self) -> dict[str, Any]:
        """Serialize config to a plain YAML/JSON-friendly dictionary."""
        payload = asdict(self)
        payload["model"]["bands"] = list(self.model.bands)
        payload["model"]["resolution_range_m"] = list(self.model.resolution_range_m)
        return payload


def load_train_config(config_path: Path) -> TrainConfig:
    """Load and validate a training YAML configuration file."""
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid YAML config in {config_path}.")

    model_raw = raw["model"]
    bands = tuple(str(b) for b in model_raw["bands"])
    in_channels = int(model_raw["in_channels"])
    if len(bands) != in_channels:
        raise ValueError(
            f"Config mismatch: in_channels={in_channels} does not match bands={bands}."
        )

    res_range = tuple(float(v) for v in model_raw["resolution_range_m"])
    if len(res_range) != 2:
        raise ValueError("resolution_range_m must contain [min_m, max_m].")

    aug_raw = raw.get("augmentations", {})
    return TrainConfig(
        model=ModelArchConfig(
            name=str(model_raw["name"]),
            dataset=str(model_raw["dataset"]),
            encoder_name=str(model_raw.get("encoder_name", "resnet34")),
            in_channels=in_channels,
            bands=bands,
            resolution_range_m=(res_range[0], res_range[1]),
            pretrained=bool(model_raw.get("pretrained", True)),
            freeze_encoder_stages=int(model_raw.get("freeze_encoder_stages", 0)),
        ),
        manifest_path=str(raw["manifest_path"]),
        epochs=int(raw.get("epochs", 40)),
        batch_size=int(raw.get("batch_size", 8)),
        num_workers=int(raw.get("num_workers", 2)),
        learning_rate=float(raw.get("learning_rate", 3e-4)),
        weight_decay=float(raw.get("weight_decay", 1e-4)),
        bce_weight=float(raw.get("bce_weight", 0.5)),
        dice_weight=float(raw.get("dice_weight", 0.5)),
        pos_weight=float(raw.get("pos_weight", 1.0)),
        patience=int(raw.get("patience", 8)),
        seed=int(raw.get("seed", 42)),
        use_amp=bool(raw.get("use_amp", True)),
        deterministic=bool(raw.get("deterministic", True)),
        augmentations=AugmentationConfig(
            horizontal_flip=bool(aug_raw.get("horizontal_flip", True)),
            vertical_flip=bool(aug_raw.get("vertical_flip", True)),
            rotate_90=bool(aug_raw.get("rotate_90", True)),
            brightness_jitter=float(aug_raw.get("brightness_jitter", 0.0)),
        ),
    )
