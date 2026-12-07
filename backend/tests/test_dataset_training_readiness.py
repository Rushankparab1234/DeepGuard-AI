import csv
import hashlib
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from app.services.dataset_preparation import _assign_group_splits, prepare_dataset
from app.services.training import (
    _aggregate_video_scores,
    _class_counts_and_weights,
    _classification_metrics,
    _group_evaluation,
    _manifest_sha256,
    _sha256,
    evaluate_detector,
    train_detector,
    validate_dataset_manifest,
)


MANIFEST_FIELDS = [
    "sample_id",
    "relative_path",
    "label",
    "source_video_id",
    "source_group_id",
    "source_video_sha256",
    "split",
    "frame_index",
    "timestamp_seconds",
    "preprocessing_config",
    "dataset_provenance",
]


def _create_video(path: Path, intensity: int) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 4, (32, 32))
    if not writer.isOpened():
        pytest.skip("OpenCV MP4 encoder is unavailable")
    for index in range(8):
        frame = np.full((32, 32, 3), (intensity + index * 11) % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


def _create_group_dataset(tmp_path: Path):
    source_root = tmp_path / "sources"
    source_root.mkdir()
    source_rows = []
    for group_index in range(3):
        for label, prefix in ((0, "real"), (1, "fake")):
            video_id = f"{prefix}-{group_index}"
            video_path = _create_video(
                source_root / f"{video_id}.mp4",
                20 + group_index * 50 + label * 17,
            )
            source_rows.append(
                {
                    "path": video_path.name,
                    "label": label,
                    "source_video_id": video_id,
                    "source_group_id": f"pair-{group_index}",
                }
            )
    source_manifest = tmp_path / "sources.csv"
    with source_manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=source_rows[0].keys())
        writer.writeheader()
        writer.writerows(source_rows)
    return source_root, source_manifest, source_rows


def _write_frame_manifest(root: Path, records: list[dict]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for row in records:
        row.setdefault(
            "source_video_sha256",
            hashlib.sha256(row["source_video_id"].encode("utf-8")).hexdigest(),
        )
        row.setdefault("preprocessing_config", '{"interval_seconds":1.0,"max_frames_per_video":120}')
        row.setdefault("dataset_provenance", "synthetic test fixture only")
        image_path = root / row["relative_path"]
        image_path.parent.mkdir(parents=True, exist_ok=True)
        if row.pop("create_image", True):
            Image.new("RGB", (16, 16), color=(row["label"] * 100, 10, 20)).save(image_path)
    manifest_path = root / "manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(records)
    return manifest_path


def test_source_group_split_keeps_original_derivatives_and_is_reproducible(tmp_path):
    source_root, source_manifest, _ = _create_group_dataset(tmp_path)
    first = prepare_dataset(
        source_manifest, source_root, tmp_path / "prepared-a", seed=29, interval_seconds=1
    )
    second = prepare_dataset(
        source_manifest, source_root, tmp_path / "prepared-b", seed=29, interval_seconds=1
    )
    rows = list(csv.DictReader(first.manifest_path.open(encoding="utf-8")))
    second_rows = list(csv.DictReader(second.manifest_path.open(encoding="utf-8")))

    assert first.manifest_path.read_bytes() == second.manifest_path.read_bytes()
    video_splits = {}
    group_splits = {}
    group_labels = {}
    for row in rows:
        video_splits.setdefault(row["source_video_id"], set()).add(row["split"])
        group_splits.setdefault(row["source_group_id"], set()).add(row["split"])
        group_labels.setdefault(row["source_group_id"], set()).add(int(row["label"]))
    assert all(len(splits) == 1 for splits in video_splits.values())
    assert all(len(splits) == 1 for splits in group_splits.values())
    assert all(labels == {0, 1} for labels in group_labels.values())
    assert {next(iter(splits)) for splits in group_splits.values()} == {"train", "validation", "test"}
    assert first.summary["split_validation_errors"] == []
    assert first.summary["manifest_sha256"]


def test_source_group_assignments_do_not_depend_on_input_row_order():
    groups = {
        "pair-a": [0, 1],
        "pair-b": [0, 1],
        "real-c": [0],
        "fake-d": [1],
        "real-e": [0],
        "fake-f": [1],
    }
    forward = _assign_group_splits(groups, seed=103)
    reversed_order = _assign_group_splits(dict(reversed(list(groups.items()))), seed=103)
    assert forward == reversed_order


def test_source_manifest_requires_explicit_group_mapping(tmp_path):
    source_root = tmp_path / "sources"
    source_root.mkdir()
    video = _create_video(source_root / "named-real.mp4", 40)
    manifest_path = tmp_path / "missing-group.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "label", "source_video_id"])
        writer.writeheader()
        writer.writerow({"path": video.name, "label": "authentic", "source_video_id": "video-a"})

    with pytest.raises(ValueError, match="explicit source_video_id and source_group_id"):
        prepare_dataset(manifest_path, source_root, tmp_path / "prepared")


def test_missing_group_value_is_reported_in_invalid_samples(tmp_path):
    source_root = tmp_path / "sources"
    source_root.mkdir()
    video = _create_video(source_root / "named-real.mp4", 40)
    manifest_path = tmp_path / "blank-group.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["path", "label", "source_video_id", "source_group_id"]
        )
        writer.writeheader()
        writer.writerow(
            {"path": video.name, "label": "authentic", "source_video_id": "video-a", "source_group_id": ""}
        )

    result = prepare_dataset(manifest_path, source_root, tmp_path / "prepared")
    invalid_rows = list(csv.DictReader(result.invalid_path.open(encoding="utf-8")))
    assert invalid_rows[0]["reason"] == (
        "missing source_video_id or source_group_id; provide an explicit mapping"
    )


def test_source_video_cannot_map_to_ambiguous_groups(tmp_path):
    source_root = tmp_path / "sources"
    source_root.mkdir()
    videos = [
        _create_video(source_root / "first.mp4", 31),
        _create_video(source_root / "second.mp4", 107),
    ]
    manifest_path = tmp_path / "ambiguous.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["path", "label", "source_video_id", "source_group_id"]
        )
        writer.writeheader()
        writer.writerows(
            [
                {
                    "path": video.name,
                    "label": "authentic",
                    "source_video_id": "same-video",
                    "source_group_id": f"group-{index}",
                }
                for index, video in enumerate(videos)
            ]
        )

    result = prepare_dataset(manifest_path, source_root, tmp_path / "prepared")
    invalid_rows = list(csv.DictReader(result.invalid_path.open(encoding="utf-8")))
    assert result.summary["samples"] == 0
    assert len(invalid_rows) == 2
    assert all("conflicting labels, groups, or files" in row["reason"] for row in invalid_rows)


def test_prepared_manifest_validation_rejects_missing_and_unreadable_frames(tmp_path):
    records = [
        {
            "sample_id": "valid",
            "relative_path": "frames/valid.png",
            "label": 0,
            "source_video_id": "real-train",
            "source_group_id": "group-train",
            "split": "train",
            "frame_index": 0,
            "timestamp_seconds": 0,
        },
        {
            "sample_id": "bad",
            "relative_path": "frames/bad.png",
            "label": 1,
            "source_video_id": "fake-train",
            "source_group_id": "group-train",
            "split": "train",
            "frame_index": 0,
            "timestamp_seconds": 0,
            "create_image": False,
        },
    ]
    manifest = _write_frame_manifest(tmp_path / "dataset", records)
    with pytest.raises(ValueError, match="frame file is missing"):
        validate_dataset_manifest(manifest, tmp_path / "dataset")


def test_prepared_manifest_validation_reports_duplicate_and_leaking_ids(tmp_path):
    base = {
        "sample_id": "one",
        "relative_path": "frames/one.png",
        "label": 0,
        "source_video_id": "video-shared",
        "source_group_id": "group-shared",
        "split": "train",
        "frame_index": 0,
        "timestamp_seconds": 0,
    }
    records = [base.copy()]
    records.append(
        {
            **base,
            "sample_id": "one",
            "relative_path": "frames/one.png",
            "label": 1,
            "split": "validation",
        }
    )
    records.extend(
        [
            {
                **base,
                "sample_id": "test-real",
                "relative_path": "frames/test-real.png",
                "source_video_id": "test-real",
                "source_group_id": "test-group",
                "split": "test",
            },
            {
                **base,
                "sample_id": "test-fake",
                "relative_path": "frames/test-fake.png",
                "source_video_id": "test-fake",
                "source_group_id": "test-group",
                "split": "test",
                "label": 1,
            },
        ]
    )
    manifest = _write_frame_manifest(tmp_path / "dataset", records)
    with pytest.raises(ValueError) as error:
        validate_dataset_manifest(manifest, tmp_path / "dataset")
    assert "duplicate sample_id" in str(error.value)
    assert "duplicate frame path" in str(error.value)
    assert "appears in multiple splits" in str(error.value)
    assert "conflicting label" in str(error.value)
    assert "Source group" in str(error.value)


def test_class_weighting_uses_training_class_counts():
    counts, weights = _class_counts_and_weights([0, 0, 0, 1])
    assert counts == {"0": 3, "1": 1}
    assert weights == pytest.approx([2 / 3, 2])


def test_evaluation_metrics_explicitly_handle_single_class_test_set():
    metrics = _classification_metrics([1, 1], [0.8, 0.4])
    assert metrics["accuracy"] == 0.5
    assert metrics["roc_auc"] is None
    assert metrics["average_precision"] is None
    assert metrics["roc_auc_status"] == "undefined_single_class_test_set"


def test_video_and_group_metrics_aggregate_correlated_frames_once():
    rows = [
        {"source_video_id": "real-1", "source_group_id": "mixed"},
        {"source_video_id": "real-1", "source_group_id": "mixed"},
        {"source_video_id": "fake-1", "source_group_id": "mixed"},
        {"source_video_id": "real-2", "source_group_id": "real-only"},
        {"source_video_id": "real-2", "source_group_id": "real-only"},
    ]
    videos = _aggregate_video_scores(rows, [0, 0, 1, 0, 0], [0.2, 0.4, 0.9, 0.1, 0.3])
    assert len(videos) == 3
    assert next(video for video in videos if video["source_video_id"] == "real-1")["score"] == pytest.approx(0.3)
    group_metrics = _group_evaluation(videos)
    assert group_metrics["source_groups_evaluated"] == 2
    assert group_metrics["source_groups_excluded_with_mixed_labels"] == 1
    assert group_metrics["source_groups_in_metrics"] == 1


def test_synthetic_training_checkpoint_loads_and_evaluation_reports_all_levels(tmp_path, monkeypatch):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms

    class TinyClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.classifier = nn.Linear(3, 2)

        def forward(self, images):
            return self.classifier(images.mean(dim=(2, 3)))

    def model_factory(*, weights, num_classes):
        assert weights is None
        assert num_classes == 2
        return TinyClassifier()

    monkeypatch.setattr(
        "app.services.training._training_modules",
        lambda: (torch, nn, DataLoader, Dataset, transforms, model_factory),
    )
    dataset_root = tmp_path / "prepared"
    records = []

    def add_video(video_id, group_id, split, label, count=1):
        for frame_index in range(count):
            relative_path = f"frames/{video_id}-{frame_index}.png"
            records.append(
                {
                    "sample_id": f"{video_id}-{frame_index}",
                    "relative_path": relative_path,
                    "label": label,
                    "source_video_id": video_id,
                    "source_group_id": group_id,
                    "split": split,
                    "frame_index": frame_index,
                    "timestamp_seconds": float(frame_index),
                    "preprocessing_config": '{"interval_seconds":1.0,"max_frames_per_video":120}',
                    "dataset_provenance": "synthetic test fixture only",
                }
            )

    add_video("train-real", "train-real-group", "train", 0, count=3)
    add_video("train-fake", "train-fake-group", "train", 1)
    add_video("validation-real", "validation-real-group", "validation", 0)
    add_video("validation-fake", "validation-fake-group", "validation", 1)
    add_video("test-real", "test-mixed-group", "test", 0, count=2)
    add_video("test-fake", "test-mixed-group", "test", 1)
    manifest_path = _write_frame_manifest(dataset_root, records)
    validation_report = validate_dataset_manifest(manifest_path, dataset_root)
    assert validation_report["class_balance_warnings"] == []

    checkpoint_path = tmp_path / "tiny-detector.pt"
    metadata = train_detector(
        manifest_path,
        dataset_root,
        checkpoint_path,
        epochs=1,
        batch_size=2,
        seed=17,
    )
    assert checkpoint_path.is_file()
    assert metadata["dataset"]["manifest_sha256"] == _manifest_sha256(manifest_path)
    assert metadata["training_configuration"]["class_weighting"] is True
    assert metadata["training_configuration"]["training_class_counts"] == {"0": 3, "1": 1}
    assert metadata["dataset"]["train_source_group_ids"] == ["train-fake-group", "train-real-group"]

    output_path = tmp_path / "evaluation.json"
    evaluation = evaluate_detector(manifest_path, dataset_root, checkpoint_path, output_path)
    assert output_path.is_file()
    assert evaluation["frames_evaluated"] == 3
    assert evaluation["videos_evaluated"] == 2
    assert evaluation["source_groups_evaluated"] == 1
    assert evaluation["frame_level"]["roc_auc"] is not None
    assert evaluation["video_level"]["average_precision"] is not None
    assert evaluation["group_level"]["source_groups_excluded_with_mixed_labels"] == 1
    assert evaluation["group_level"]["source_groups_in_metrics"] == 0
    assert "confusion_matrix" in evaluation["frame_level"]

    checkpoint_path.write_bytes(b"modified checkpoint")
    with pytest.raises(ValueError, match="Checkpoint hash"):
        evaluate_detector(manifest_path, dataset_root, checkpoint_path, output_path)
