import hashlib
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from PIL import Image

from app.config import settings
from app.services.face_detection import load_yunet
from app.services.ml import (
    ModelUnavailableError,
    analyze_preprocessed_video,
    ensure_model_ready,
)
from app.services.video_preprocessing import (
    PreprocessingResult,
    SampledFrame,
)


MODEL_ROOT = Path(
    r"C:\AI-Projects\DeepGuard-AI\models\phase4c_mobilenetv3_small"
)
CHECKPOINT = MODEL_ROOT / "deepguard_phase4c_mobilenet_v3_small.pt"
METADATA = MODEL_ROOT / "deepguard_phase4c_mobilenet_v3_small.json"
YUNET_MODEL = Path(
    r"C:\DeepGuard-Datasets\SDFVD\models\yunet\face_detection_yunet_2023mar.onnx"
)


def test_verified_checkpoint_hash_and_metadata(tmp_path, monkeypatch):
    checkpoint = tmp_path / "model.pt"
    metadata = tmp_path / "model.json"
    shutil.copy(CHECKPOINT, checkpoint)
    shutil.copy(METADATA, metadata)

    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == (
        "06e694db5532e2f3412d94f578ce084d88625426137b57a878517353b70fc129"
    )

    monkeypatch.setattr(settings, "model_path", checkpoint)
    bundle = ensure_model_ready()

    assert bundle.checkpoint_sha256 == (
        "06e694db5532e2f3412d94f578ce084d88625426137b57a878517353b70fc129"
    )
    assert bundle.label_map == {"authentic": 0, "manipulated": 1}
    assert next(bundle.model.parameters()).device.type == "cpu"


def test_missing_checkpoint_is_model_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "model_path", tmp_path / "missing.pt")

    with pytest.raises(ModelUnavailableError, match="No trained detector"):
        ensure_model_ready()


def test_checkpoint_hash_mismatch_is_model_unavailable(tmp_path, monkeypatch):
    checkpoint = tmp_path / "model.pt"
    metadata = tmp_path / "model.json"
    shutil.copy(CHECKPOINT, checkpoint)
    shutil.copy(METADATA, metadata)
    checkpoint.write_bytes(checkpoint.read_bytes() + b"tampered")
    monkeypatch.setattr(settings, "model_path", checkpoint)

    with pytest.raises(ModelUnavailableError, match="hash"):
        ensure_model_ready()


def test_yunet_loads_verified_model():
    detector = load_yunet(YUNET_MODEL)
    assert detector.model_sha256 == (
        "8F2383E4DD3CFBB4553EA8718107FC0423210DC964F9F4280604804ED2552FA4"
    )


def test_mobilet_cpu_inference_and_video_aggregation(tmp_path, monkeypatch):
    checkpoint = tmp_path / "model.pt"
    metadata = tmp_path / "model.json"
    shutil.copy(CHECKPOINT, checkpoint)
    shutil.copy(METADATA, metadata)
    monkeypatch.setattr(settings, "model_path", checkpoint)

    bundle = ensure_model_ready()
    crop_path = tmp_path / "face.jpg"
    image = np.full((224, 224, 3), 128, dtype=np.uint8)
    assert cv2.imwrite(str(crop_path), image)

    frame_directory = tmp_path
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

    result = analyze_preprocessed_video(
        preprocessing,
        frame_directory,
        bundle,
    )

    assert result["status"] == "completed"
    assert result["calibration"] == "uncalibrated"
    assert result["classification"] in {"authentic", "manipulated"}
    assert 0.0 <= result["authentic_score"] <= 1.0
    assert 0.0 <= result["manipulated_score"] <= 1.0
    assert result["face_crops_analyzed"] == 2
    assert result["checkpoint_sha256"] == (
        "06e694db5532e2f3412d94f578ce084d88625426137b57a878517353b70fc129"
    )


def test_no_face_preprocessing_returns_no_classification(tmp_path, monkeypatch):
    checkpoint = tmp_path / "model.pt"
    metadata = tmp_path / "model.json"
    shutil.copy(CHECKPOINT, checkpoint)
    shutil.copy(METADATA, metadata)
    monkeypatch.setattr(settings, "model_path", checkpoint)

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

    result = analyze_preprocessed_video(
        preprocessing,
        tmp_path,
        bundle,
    )

    assert result["status"] == "no_faces_detected"
    assert result["classification"] is None
    assert result["authentic_score"] is None
    assert result["manipulated_score"] is None
