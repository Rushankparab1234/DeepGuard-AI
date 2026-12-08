import csv
import json
import hashlib
from pathlib import Path

import pytest
import torch
from PIL import Image
from torchvision import models

from scripts.phase4c_train_evaluate import (
    aggregate_video_predictions,
    build_model,
    classification_metrics,
    locate_pretrained_cache,
    validate_phase4b_manifest,
)

pytestmark = pytest.mark.integration

def _write_phase4b_fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    dataset_root = tmp_path / "synthetic_phase4b"
    crop_root = dataset_root / "crops"
    crop_root.mkdir(parents=True)
    crop_manifest = dataset_root / "face_crop_manifest.csv"
    source_manifest = dataset_root / "source_manifest.csv"

    source_fields = ["video_id", "video_path", "label", "source_group_id", "split"]
    crop_fields = [
        "crop_path", "video_id", "source_group_id", "label", "split",
        "frame_index", "timestamp_seconds",
    ]
    sources = []
    crops = []
    crop_index = 0
    for split in ("train", "validation", "test"):
        for pair_index in range(2):
            group_id = f"{split}-pair-{pair_index}"
            for label, class_name in (("0", "real"), ("1", "fake")):
                video_id = f"{split}-{pair_index}-{class_name}"
                relative_video = f"source-videos/{video_id}.mp4"
                video_path = dataset_root / relative_video
                video_path.parent.mkdir(parents=True, exist_ok=True)
                video_path.write_bytes(b"synthetic video fixture")
                sources.append({
                    "video_id": video_id,
                    "video_path": relative_video,
                    "label": label,
                    "source_group_id": group_id,
                    "split": split,
                })
                crop_path = crop_root / f"crop-{crop_index:02d}.jpg"
                Image.new("RGB", (16, 16), color=(crop_index * 10, 20, 30)).save(crop_path)
                crops.append({
                    "crop_path": str(crop_path.relative_to(dataset_root)),
                    "video_id": video_id,
                    "source_group_id": group_id,
                    "label": label,
                    "split": split,
                    "frame_index": "0",
                    "timestamp_seconds": "0.0",
                })
                crop_index += 1

    for path, fields, rows in (
        (source_manifest, source_fields, sources),
        (crop_manifest, crop_fields, crops),
    ):
        with path.open("w", encoding="utf-8", newline="") as destination:
            writer = csv.DictWriter(destination, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    return crop_manifest, dataset_root, source_manifest


def test_phase4b_manifest_validation_passes(tmp_path):
    manifest, dataset_root, source_manifest = _write_phase4b_fixture(tmp_path)
    rows, report = validate_phase4b_manifest(
        manifest,
        dataset_root,
        source_manifest,
        expected_source_video_count=12,
        expected_split_crop_counts={"train": 4, "validation": 4, "test": 4},
    )
    assert len(rows) == 12
    assert report["crop_count"] == 12
    assert report["video_count"] == 12
    assert report["source_group_count"] == 6
    assert report["split_counts"] == {
        "train": 4,
        "validation": 4,
        "test": 4,
    }
    assert all(row["_absolute_path"].is_file() for row in rows)
    assert all(row["_label"] in {0, 1} for row in rows)
    with source_manifest.open("r", encoding="utf-8", newline="") as source:
        source_rows = list(csv.DictReader(source))
    assert all(
        (dataset_root / row["video_path"]).is_file()
        and not Path(row["video_path"]).is_absolute()
        for row in source_rows
    )


@pytest.mark.network
def test_official_pretrained_weight_cache_exists():
    weight = locate_pretrained_cache()
    assert weight.is_file()
    assert weight.stat().st_size > 0


def test_mobilenet_model_build_loads_compatible_local_state_dict():
    torch.manual_seed(17)
    source_model = models.mobilenet_v3_small(weights=None)
    state_dict = source_model.state_dict()
    model = build_model(state_dict)
    tensor = torch.zeros((1, 3, 224, 224), dtype=torch.float32)
    logits = model(tensor)

    assert logits.shape == (1, 2)
    assert torch.isfinite(logits).all()
    assert next(model.parameters()).device.type == "cpu"


def test_video_aggregation_uses_mean_fake_probability():
    rows = [
        {"video_id": "real-a", "source_group_id": "pair-a"},
        {"video_id": "real-a", "source_group_id": "pair-a"},
        {"video_id": "fake-a", "source_group_id": "pair-b"},
    ]
    predictions = aggregate_video_predictions(
        rows,
        [0, 0, 1],
        [0.2, 0.4, 0.8],
    )
    by_video = {row["video_id"]: row for row in predictions}

    assert by_video["real-a"]["fake_probability_mean"] == pytest.approx(0.3)
    assert by_video["real-a"]["prediction"] == 0
    assert by_video["real-a"]["crop_count"] == 2
    assert by_video["fake-a"]["fake_probability_mean"] == pytest.approx(0.8)
    assert by_video["fake-a"]["prediction"] == 1


def test_metrics_calculation_handles_both_classes():
    metrics = classification_metrics(
        [0, 0, 1, 1],
        [0.1, 0.4, 0.6, 0.9],
    )
    assert metrics["threshold"] == 0.5
    assert metrics["confusion_matrix"] == [[2, 0], [0, 2]]
    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["accuracy"] == pytest.approx(1.0)


def test_metrics_handles_single_class_safely():
    metrics = classification_metrics([0, 0], [0.2, 0.3])
    assert metrics["roc_auc"] is None
    assert metrics["average_precision"] is None
