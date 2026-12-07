import csv
from pathlib import Path

import pytest
import torch

from scripts.phase4c_train_evaluate import (
    aggregate_video_predictions,
    build_model,
    classification_metrics,
    locate_pretrained_cache,
    validate_phase4b_manifest,
)


MANIFEST = Path(
    r"C:\AI-Projects\DeepGuard-AI\data\phase4b_sdfvd_face_dataset\face_crop_manifest.csv"
)
DATASET_ROOT = Path(
    r"C:\AI-Projects\DeepGuard-AI\data\phase4b_sdfvd_face_dataset"
)
SOURCE_MANIFEST = Path(
    r"C:\DeepGuard-Datasets\SDFVD\metadata\sdfvd_training_manifest_split.csv"
)


def test_phase4b_manifest_validation_passes():
    rows, report = validate_phase4b_manifest(
        MANIFEST,
        DATASET_ROOT,
        SOURCE_MANIFEST,
    )
    assert len(rows) == 217
    assert report["crop_count"] == 217
    assert report["video_count"] == 106
    assert report["source_group_count"] == 53
    assert report["split_counts"] == {
        "train": 152,
        "validation": 33,
        "test": 32,
    }


def test_official_pretrained_weight_cache_exists():
    weight = locate_pretrained_cache()
    assert weight.is_file()
    assert weight.stat().st_size > 0


def test_mobilenet_model_build_loads_official_state_dict():
    weight = locate_pretrained_cache()
    state_dict = torch.load(weight, map_location="cpu", weights_only=True)
    model = build_model(state_dict)
    tensor = torch.zeros((1, 3, 224, 224), dtype=torch.float32)
    logits = model(tensor)

    assert logits.shape == (1, 2)
    assert torch.isfinite(logits).all()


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
