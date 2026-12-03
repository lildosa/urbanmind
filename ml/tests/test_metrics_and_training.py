"""Unit tests for metrics, threshold selection, resumable training, and evaluation."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from ml.evaluation.evaluate import evaluate_checkpoint
from ml.evaluation.metrics import (
    compute_confusion_matrix,
    find_best_threshold,
    metrics_from_confusion_matrix,
    sha256_file,
)
from ml.preprocessing.manifests import ManifestEntry, write_manifest
from ml.training.config import AugmentationConfig, ModelArchConfig, TrainConfig
from ml.training.train import run_training


def test_confusion_matrix_metrics_and_valid_mask() -> None:
    probs = np.array(
        [
            [0.9, 0.8, 0.2, 0.1],
            [0.7, 0.3, 0.9, 0.4],
        ],
        dtype=np.float32,
    )
    targets = np.array(
        [
            [1.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    # Mask out bottom-right (row 1, col 2..3) to confirm exclusion
    valid_mask = np.array(
        [
            [True, True, True, True],
            [True, True, False, False],
        ],
        dtype=bool,
    )

    cm = compute_confusion_matrix(probs, targets, threshold=0.5, valid_mask=valid_mask)
    # Valid pixels:
    # (0,0): pred=1, truth=1 -> TP
    # (0,1): pred=1, truth=0 -> FP
    # (0,2): pred=0, truth=1 -> FN
    # (0,3): pred=0, truth=0 -> TN
    # (1,0): pred=1, truth=1 -> TP
    # (1,1): pred=0, truth=0 -> TN
    assert (cm.tp, cm.fp, cm.tn, cm.fn) == (2, 1, 2, 1)

    m = metrics_from_confusion_matrix(cm, threshold=0.5)
    assert m.precision == pytest.approx(2 / 3)
    assert m.recall == pytest.approx(2 / 3)
    assert m.f1 == pytest.approx(2 / 3)
    assert m.iou == pytest.approx(2 / 4)
    assert m.accuracy == pytest.approx(4 / 6)


def test_find_best_threshold_selects_optimal_f1() -> None:
    probs = np.array([0.85, 0.75, 0.30, 0.15], dtype=np.float32)
    targets = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32)
    best = find_best_threshold(probs, targets)
    assert best.f1 == pytest.approx(1.0)
    assert 0.35 <= best.threshold <= 0.75


def _write_synthetic_manifest(tmp_path: Path) -> Path:
    tiles_dir = tmp_path / "tiles"
    tiles_dir.mkdir(parents=True)
    entries: list[ManifestEntry] = []

    rng = np.random.default_rng(7)
    for split, count in (("train", 4), ("val", 2), ("test", 2)):
        for idx in range(count):
            img_a = rng.uniform(0.1, 0.4, size=(4, 64, 64)).astype(np.float32)
            img_b = img_a.copy()
            label = np.zeros((64, 64), dtype=np.uint8)
            # Add synthetic change block
            img_b[:, 16:32, 16:32] += 0.4
            label[16:32, 16:32] = 1
            valid_mask = np.ones((64, 64), dtype=bool)

            tile_path = tiles_dir / f"{split}_{idx}.npz"
            np.savez_compressed(
                tile_path,
                image_a=img_a,
                image_b=img_b,
                valid_mask=valid_mask,
                label=label,
            )
            entries.append(
                ManifestEntry(
                    dataset="oscd",
                    split=split,
                    sample_id=f"{split}_{idx}",
                    image_a_path="a",
                    image_b_path="b",
                    tile_path=str(tile_path),
                    bands=("B02", "B03", "B04", "B08"),
                )
            )

    manifest_path = tmp_path / "manifest.jsonl"
    return write_manifest(entries, manifest_path)


def test_resumable_training_and_evaluation_smoke(tmp_path: Path) -> None:
    manifest_path = _write_synthetic_manifest(tmp_path)
    out_dir = tmp_path / "run"

    cfg_epoch1 = TrainConfig(
        model=ModelArchConfig(
            name="oscd_s2_test",
            dataset="oscd",
            encoder_name="resnet34",
            in_channels=4,
            bands=("B02", "B03", "B04", "B08"),
            resolution_range_m=(5.0, 20.0),
            pretrained=False,
            freeze_encoder_stages=1,
        ),
        manifest_path=str(manifest_path),
        epochs=1,
        batch_size=2,
        num_workers=0,
        seed=42,
        use_amp=False,
        augmentations=AugmentationConfig(
            horizontal_flip=True,
            vertical_flip=True,
            rotate_90=True,
            brightness_jitter=0.05,
        ),
    )

    best_path = run_training(cfg_epoch1, out_dir, resume=False)
    assert best_path.is_file()
    assert (out_dir / "last.pt").is_file()
    assert (out_dir / "config.yaml").is_file()
    assert (out_dir / "metrics.csv").is_file()

    # Resume for epoch 2
    cfg_epoch2 = TrainConfig(
        model=cfg_epoch1.model,
        manifest_path=cfg_epoch1.manifest_path,
        epochs=2,
        batch_size=2,
        num_workers=0,
        seed=42,
        use_amp=False,
        augmentations=cfg_epoch1.augmentations,
    )
    run_training(cfg_epoch2, out_dir, resume=True)

    with (out_dir / "metrics.csv").open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [int(r["epoch"]) for r in rows] == [1, 2]

    metrics = evaluate_checkpoint(cfg_epoch2, best_path, split="test")
    assert metrics["dataset"] == "oscd"
    assert metrics["split"] == "test"
    assert metrics["seed"] == 42
    assert metrics["checkpoint_sha256"] == sha256_file(best_path)
    assert set(metrics["confusion_matrix"].keys()) == {"tp", "fp", "tn", "fn"}
    assert json.dumps(metrics)
