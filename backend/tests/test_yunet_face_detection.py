import csv
import shutil
from types import SimpleNamespace
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.services.face_detection import (
    FaceDetectorUnavailableError,
    clip_box,
    crop_face,
    detect_faces,
    load_yunet,
)
from scripts.prepare_yunet_dataset import build_readiness_report


YUNET_MODEL = (
    Path(__file__).resolve().parents[1]
    / "artifacts"
    / "face_detection_yunet_2023mar.onnx"
)


def test_yunet_model_loads_and_preserves_expected_hash():
    detector = load_yunet()
    assert detector.model_sha256 == "8F2383E4DD3CFBB4553EA8718107FC0423210DC964F9F4280604804ED2552FA4"


def test_missing_yunet_model_is_reported():
    with pytest.raises(FaceDetectorUnavailableError, match="missing"):
        load_yunet(__import__("pathlib").Path("missing-yunet.onnx"))


def test_no_face_synthetic_image():
    detector = load_yunet()
    image = np.zeros((320, 320, 3), dtype=np.uint8)
    assert detect_faces(detector, image) == []


def test_invalid_image_inputs_return_no_detections():
    detector = load_yunet()
    assert detect_faces(detector, None) == []
    assert detect_faces(detector, np.zeros((0, 0, 3), dtype=np.uint8)) == []
    assert detect_faces(detector, np.zeros((32, 32), dtype=np.uint8)) == []


def test_bounding_box_clipping():
    assert clip_box(-20, -10, 100, 80, 64, 64) == (0, 0, 64, 64)
    assert clip_box(50, 50, 100, 100, 64, 64) == (50, 50, 64, 64)
    assert clip_box(60, 60, 2, 2, 64, 64) is not None
    assert clip_box(70, 70, 10, 10, 64, 64) is None


def test_multiple_fake_detections_are_recorded_and_clipped():
    class FakeBackend:
        def setInputSize(self, size):
            assert size == (64, 64)

        def detect(self, image):
            faces = np.array(
                [
                    [5, 5, 20, 20, *([0.0] * 10), 0.95],
                    [35, 35, 20, 20, *([0.0] * 10), 0.88],
                ],
                dtype=np.float32,
            )
            return 2, faces

    detector = SimpleNamespace(
        detector=FakeBackend(),
        confidence_threshold=0.8,
    )
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    detections = detect_faces(detector, image)

    assert len(detections) == 2
    assert detections[0].face_index == 1
    assert detections[1].face_index == 2
    assert detections[0].x1 >= 0
    assert detections[1].x2 <= 64


def test_crop_dimensions_and_bgr_storage(tmp_path):
    image = np.zeros((80, 120, 3), dtype=np.uint8)
    image[:, :, 2] = 255
    face = clip_box(10, 10, 50, 50, 120, 80)
    assert face is not None
    from app.services.face_detection import FaceDetection
    detection = FaceDetection(
        x=face[0],
        y=face[1],
        width=face[2] - face[0],
        height=face[3] - face[1],
        x1=face[0],
        y1=face[1],
        x2=face[2],
        y2=face[3],
        confidence=0.99,
        face_index=1,
    )
    crop = crop_face(image, detection, output_size=224)

    assert crop is not None
    assert crop.shape == (224, 224, 3)
    assert crop.dtype == np.uint8
    assert crop[:, :, 0].min() == crop[:, :, 0].max() == 0
    assert crop[:, :, 2].min() == crop[:, :, 2].max() == 255


def test_pilot_readiness_prepares_derived_crops_and_preserves_splits(tmp_path):
    model = tmp_path / "yunet.onnx"
    shutil.copy(YUNET_MODEL, model)

    crop_root = tmp_path / "pilot"
    crop_root.mkdir()
    source_crops = []
    for index, (video_id, group_id, split, label) in enumerate(
        [
            ("real-a", "pair-a", "train", "0"),
            ("fake-a", "pair-a", "train", "1"),
            ("real-b", "pair-b", "validation", "0"),
            ("fake-b", "pair-b", "validation", "1"),
            ("real-c", "pair-c", "test", "0"),
            ("fake-c", "pair-c", "test", "1"),
        ]
    ):
        crop = np.full((48, 48, 3), index * 20, dtype=np.uint8)
        relative = f"{video_id}_face.jpg"
        source_crop = crop_root / relative
        assert cv2.imwrite(str(source_crop), crop)
        source_crops.append(
            {
                "sample_id": f"{video_id}_face",
                "relative_path": relative,
                "label": label,
                "source_video_id": video_id,
                "source_group_id": group_id,
                "source_video_sha256": "a" * 64,
                "split": split,
                "frame_index": 0,
                "timestamp_seconds": "0",
                "preprocessing_config": "{}",
                "dataset_provenance": "synthetic pilot",
            }
        )

    manifest = tmp_path / "pilot_manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=source_crops[0].keys())
        writer.writeheader()
        writer.writerows(source_crops)

    frame_status = tmp_path / "frame_status.csv"
    with frame_status.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(
            destination,
            fieldnames=["frame_id", "yunet_face_count"],
        )
        writer.writeheader()
        for row in source_crops:
            writer.writerow({
                "frame_id": row["sample_id"],
                "yunet_face_count": 1,
            })

    source_videos = tmp_path / "source_videos.csv"
    with source_videos.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(
            destination,
            fieldnames=["video_id", "label", "source_group_id", "split"],
        )
        writer.writeheader()
        for row in source_crops:
            writer.writerow({
                "video_id": row["source_video_id"],
                "label": row["label"],
                "source_group_id": row["source_group_id"],
                "split": row["split"],
            })

    output = tmp_path / "derived"
    report = build_readiness_report(
        training_manifest=manifest,
        crop_root=crop_root,
        frame_status=frame_status,
        source_video_manifest=source_videos,
        model_path=model,
        output_dir=output,
        crop_size=224,
    )

    assert report["status"] == "PASS"
    assert report["detected_faces"] == 6
    assert report["source_videos"]["source_videos"] == 6
    assert report["source_videos"]["pilot_source_groups"] == 3
    assert report["leaked_videos"] == []
    assert report["leaked_source_groups"] == []
    assert (output / "manifest.csv").is_file()
