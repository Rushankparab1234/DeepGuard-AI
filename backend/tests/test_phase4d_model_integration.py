import hashlib
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from PIL import Image
from torchvision import models

from app.config import BASE_DIR, DEFAULT_YUNET_MODEL_PATH, settings
from app.services import ml
from app.services.face_detection import load_yunet
from app.services.ml import ModelUnavailableError, analyze_preprocessed_video, ensure_model_ready
from app.services.video_preprocessing import PreprocessingResult, SampledFrame

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def generated_checkpoint(tmp_path_factory):
    root = tmp_path_factory.mktemp("generated-mobilenet-checkpoint")
    checkpoint = root / "deepguard-test.pt"
    torch.manual_seed(2026)
    model = models.mobilenet_v3_small(weights=None, num_classes=2)
    torch.save(model.state_dict(), checkpoint)
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    metadata = {
        "architecture": "mobilenet_v3_small",
        "class_mapping": {"authentic": 0, "manipulated": 1},
        "model_version": "synthetic-test-checkpoint",
        "checkpoint_sha256": digest,
    }
    checkpoint.with_suffix(".json").write_text(json.dumps(metadata), encoding="utf-8")
    return checkpoint, digest


@pytest.fixture(autouse=True)
def clear_model_cache():
    ml._MODEL_CACHE.clear()
    yield
    ml._MODEL_CACHE.clear()


def _copy_checkpoint(source: Path, tmp_path: Path) -> Path:
    checkpoint = tmp_path / "model.pt"
    shutil.copy2(source, checkpoint)
    shutil.copy2(source.with_suffix(".json"), checkpoint.with_suffix(".json"))
    return checkpoint


def test_default_yunet_path_is_platform_independent():
    assert DEFAULT_YUNET_MODEL_PATH.is_absolute()
    assert DEFAULT_YUNET_MODEL_PATH == BASE_DIR / "artifacts" / "face_detection_yunet_2023mar.onnx"
    assert DEFAULT_YUNET_MODEL_PATH.name == "face_detection_yunet_2023mar.onnx"


def test_no_developer_specific_paths_in_runtime_source():
    source_files = [
        BASE_DIR / "app" / "config.py",
        BASE_DIR / "app" / "services" / "face_detection.py",
        BASE_DIR / "scripts" / "process_sdfvd_yunet_dataset.py",
        BASE_DIR / "scripts" / "phase4c_train_evaluate.py",
        BASE_DIR / "scripts" / "prepare_yunet_dataset.py",
    ]
    for source_file in source_files:
        contents = source_file.read_text(encoding="utf-8")
        assert "C:\\DeepGuard-Datasets" not in contents
        assert "C:\\AI-Projects" not in contents


def test_verified_checkpoint_hash_and_metadata(tmp_path, monkeypatch, generated_checkpoint):
    source_checkpoint, expected_hash = generated_checkpoint
    checkpoint = _copy_checkpoint(source_checkpoint, tmp_path)
    actual_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert actual_hash == expected_hash

    monkeypatch.setattr(settings, "model_path", checkpoint)
    bundle = ensure_model_ready()

    assert bundle.checkpoint_sha256 == expected_hash
    assert bundle.label_map == {"authentic": 0, "manipulated": 1}
    assert bundle.version == "synthetic-test-checkpoint"
    assert next(bundle.model.parameters()).device.type == "cpu"


def test_missing_checkpoint_is_model_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "model_path", tmp_path / "missing.pt")

    with pytest.raises(ModelUnavailableError, match="Prepare a licensed dataset"):
        ensure_model_ready()


def test_checkpoint_hash_mismatch_is_model_unavailable(tmp_path, monkeypatch, generated_checkpoint):
    checkpoint, _ = generated_checkpoint
    local_checkpoint = _copy_checkpoint(checkpoint, tmp_path)
    local_checkpoint.write_bytes(local_checkpoint.read_bytes() + b"tampered")
    monkeypatch.setattr(settings, "model_path", local_checkpoint)

    with pytest.raises(ModelUnavailableError, match="hash"):
        ensure_model_ready()


def test_yunet_loads_verified_model(yunet_model_path):
    detector = load_yunet(yunet_model_path)
    assert detector.model_sha256 == (
        "8F2383E4DD3CFBB4553EA8718107FC0423210DC964F9F4280604804ED2552FA4"
    )
    assert detector.detector is not None


def test_custom_yunet_path_setting_is_used(tmp_path, monkeypatch, yunet_model_path):
    custom_model = tmp_path / "custom-yunet.onnx"
    shutil.copy2(yunet_model_path, custom_model)
    monkeypatch.setattr(settings, "yunet_model_path", custom_model)

    detector = load_yunet()

    assert detector.model_path == custom_model.resolve()
    assert detector.model_sha256 == (
        "8F2383E4DD3CFBB4553EA8718107FC0423210DC964F9F4280604804ED2552FA4"
    )


def test_mobilenet_cpu_inference_and_video_aggregation(tmp_path, monkeypatch, generated_checkpoint):
    checkpoint, expected_hash = generated_checkpoint
    local_checkpoint = _copy_checkpoint(checkpoint, tmp_path)
    monkeypatch.setattr(settings, "model_path", local_checkpoint)
    bundle = ensure_model_ready()

    crop_path = tmp_path / "face.jpg"
    image = np.full((224, 224, 3), 128, dtype=np.uint8)
    assert cv2.imwrite(str(crop_path), image)
    preprocessing = PreprocessingResult(
        status="completed",
        video={"frame_count": 2},
        frames=[
            SampledFrame(
                frame_index=0,
                timestamp_seconds=0.0,
                file_name="frame-0.jpg",
                faces=[{"crop_file": crop_path.name}],
            ),
            SampledFrame(
                frame_index=60,
                timestamp_seconds=2.0,
                file_name="frame-60.jpg",
                faces=[{"crop_file": crop_path.name}],
            ),
        ],
        errors=[],
        face_detection="configured",
        face_count=2,
        no_face_frames=0,
        crop_count=2,
    )

    result = analyze_preprocessed_video(preprocessing, tmp_path, bundle)

    assert result["status"] == "completed"
    assert result["calibration"] == "uncalibrated"
    assert result["classification"] in {"authentic", "manipulated"}
    assert 0.0 <= result["authentic_score"] <= 1.0
    assert 0.0 <= result["manipulated_score"] <= 1.0
    assert result["face_crops_analyzed"] == 2
    assert result["checkpoint_sha256"] == expected_hash
    assert next(bundle.model.parameters()).device.type == "cpu"


def test_no_face_preprocessing_returns_no_classification(tmp_path, monkeypatch, generated_checkpoint):
    checkpoint, _ = generated_checkpoint
    local_checkpoint = _copy_checkpoint(checkpoint, tmp_path)
    monkeypatch.setattr(settings, "model_path", local_checkpoint)
    bundle = ensure_model_ready()
    preprocessing = PreprocessingResult(
        status="completed",
        video={"frame_count": 1},
        frames=[
            SampledFrame(
                frame_index=0,
                timestamp_seconds=0.0,
                file_name="frame-0.jpg",
                faces=[],
            )
        ],
        errors=[],
        face_detection="configured",
        face_count=0,
        no_face_frames=1,
        crop_count=0,
    )

    result = analyze_preprocessed_video(preprocessing, tmp_path, bundle)

    assert result["status"] == "no_faces_detected"
    assert result["classification"] is None
    assert result["authentic_score"] is None
    assert result["manipulated_score"] is None
