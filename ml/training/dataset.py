"""PyTorch Dataset for tiled .npz change-detection pairs with paired augmentations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from ml.preprocessing.manifests import ManifestEntry, SplitName, read_manifest
from ml.training.config import AugmentationConfig


class TiledChangeDataset(Dataset[tuple[Tensor, Tensor, Tensor, Tensor]]):
    """Loads pre-tiled .npz pairs and applies identical spatial/photometric augmentations."""

    def __init__(
        self,
        manifest_path: Path,
        *,
        split: SplitName,
        augmentations: AugmentationConfig | None = None,
        seed: int = 42,
    ) -> None:
        all_entries = read_manifest(manifest_path)
        self.entries: list[ManifestEntry] = [e for e in all_entries if e.split == split]
        if not self.entries:
            raise ValueError(f"No manifest entries found for split '{split}' in {manifest_path}.")
        self.split = split
        self.augmentations = augmentations
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.entries)

    def _apply_paired_augmentations(
        self,
        img_a: np.ndarray,
        img_b: np.ndarray,
        valid_mask: np.ndarray,
        label: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Apply identical geometric and brightness augmentations to both dates."""
        aug = self.augmentations
        if aug is None:
            return img_a, img_b, valid_mask, label

        if aug.horizontal_flip and self.rng.random() < 0.5:
            img_a = img_a[:, :, ::-1]
            img_b = img_b[:, :, ::-1]
            valid_mask = valid_mask[:, ::-1]
            label = label[:, ::-1]

        if aug.vertical_flip and self.rng.random() < 0.5:
            img_a = img_a[:, ::-1, :]
            img_b = img_b[:, ::-1, :]
            valid_mask = valid_mask[::-1, :]
            label = label[::-1, :]

        if aug.rotate_90:
            k = int(self.rng.integers(0, 4))
            if k > 0:
                img_a = np.rot90(img_a, k=k, axes=(1, 2))
                img_b = np.rot90(img_b, k=k, axes=(1, 2))
                valid_mask = np.rot90(valid_mask, k=k, axes=(0, 1))
                label = np.rot90(label, k=k, axes=(0, 1))

        if aug.brightness_jitter > 0.0:
            factor = float(
                self.rng.uniform(1.0 - aug.brightness_jitter, 1.0 + aug.brightness_jitter)
            )
            img_a = img_a * np.float32(factor)
            img_b = img_b * np.float32(factor)
            img_a[:, ~valid_mask] = 0.0
            img_b[:, ~valid_mask] = 0.0

        return (
            np.ascontiguousarray(img_a),
            np.ascontiguousarray(img_b),
            np.ascontiguousarray(valid_mask),
            np.ascontiguousarray(label),
        )

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        entry = self.entries[index]
        if not entry.tile_path:
            raise ValueError(f"Manifest entry '{entry.sample_id}' is missing tile_path.")

        with np.load(entry.tile_path) as data:
            img_a = data["image_a"].astype(np.float32)
            img_b = data["image_b"].astype(np.float32)
            valid_mask = data["valid_mask"].astype(bool)
            label = (
                data["label"].astype(np.float32)
                if "label" in data
                else np.zeros(valid_mask.shape, dtype=np.float32)
            )

        if self.split == "train" and self.augmentations is not None:
            img_a, img_b, valid_mask, label = self._apply_paired_augmentations(
                img_a, img_b, valid_mask, label
            )

        return (
            torch.from_numpy(img_a),
            torch.from_numpy(img_b),
            torch.from_numpy(label).unsqueeze(0),
            torch.from_numpy(valid_mask),
        )
