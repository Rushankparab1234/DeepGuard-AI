import csv
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts.process_sdfvd_yunet_dataset import (
    CROP_COLUMNS,
    DatasetValidationError,
    process_dataset,
    validate_manifest,
)


YUNET_MODEL = r"C:\DeepGuard-Datasets\SDFVD\models\yunet\face_detection_yunet_2023mar.onnx"


def _write_manifest(path: Path, rows: list[dict]) -> None:
    fieldnames = [
        "video_id",
        "video_path",
        "label",
        "class_name",
        "source_group_id",
        "split",
        "pairing_status",
    ]
    with path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _source_rows(count: int = 106) -> list[dict]:
    split_assignments = (
        [("train", 37)] +
        [("validation", 8)] +
        [("test", 8)]
    )
    rows = []
    index = 0
    for split, group_count in split_assignments:
        for group_index in range(group_count):
            source_group = f"pair_{index:03d}"
            for label in ("0", "1"):
                index += 1
                rows.append(
                    {
                        "video_id": f"{'real' if label == '0' else 'fake'}_{index}",
                        "video_path": f"videos/{index}.mp4",
                        "label": label,
                        "class_name": "real" if label == "0" else "fake",
                        "source_group_id": source_group,
                        "split": split,
                        "pairing_status": "TEST",
                    }
                )
    assert len(rows) == 106
    return rows


def test_manifest_validation_accepts_full_known_shape(tmp_path):
    manifest = tmp_path / "manifest.csv"
    video_root = tmp_path / "videos"
    video_root.mkdir()

    rows = _source_rows()
    _write_manifest(manifest, rows)
    for row in rows:
        source = video_root / row["video_path"]
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(b"synthetic")

    validated, summary = validate_manifest(manifest, video_root)

    assert len(validated) == 106
    assert summary["source_videos"] == 106
    assert summary["source_groups"] == 53
    assert summary["real_videos"] == 53
    assert summary["fake_videos"] == 53
    assert summary["split_video_counts"] == {
        "train": 74,
        "validation": 16,
        "test": 16,
    }


def test_manifest_preserves_split_and_rejects_group_leakage(tmp_path):
    manifest = tmp_path / "manifest.csv"
    video_root = tmp_path / "videos"
    video_root.mkdir()

    rows = _source_rows()
    rows[1]["source_group_id"] = rows[0]["source_group_id"]
    rows[1]["split"] = "test"
    _write_manifest(manifest, rows)
    for row in rows:
        source = video_root / row["video_path"]
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(b"synthetic")

    with pytest.raises(DatasetValidationError):
        validate_manifest(manifest, video_root)


def test_missing_source_video_is_rejected(tmp_path):
    manifest = tmp_path / "manifest.csv"
    video_root = tmp_path / "videos"
    video_root.mkdir()

    rows = _source_rows()
    _write_manifest(manifest, rows)

    with pytest.raises(DatasetValidationError, match="Missing source videos"):
        validate_manifest(manifest, video_root)


def test_invalid_label_is_rejected(tmp_path):
    manifest = tmp_path / "manifest.csv"
    video_root = tmp_path / "videos"
    video_root.mkdir()

    rows = _source_rows()
    rows[0]["label"] = "unknown"
    _write_manifest(manifest, rows)
    for row in rows:
        source = video_root / row["video_path"]
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(b"synthetic")

    with pytest.raises(DatasetValidationError, match="invalid label"):
        validate_manifest(manifest, video_root)


def test_existing_output_is_not_overwritten(tmp_path):
    output = tmp_path / "phase4b"
    output.mkdir()
    (output / "readiness_report.json").write_text("existing", encoding="utf-8")

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        process_dataset(
            manifest_path=tmp_path / "missing.csv",
            video_root=tmp_path / "videos",
            model_path=Path(YUNET_MODEL),
            output_dir=output,
            interval_seconds=2.0,
            max_frames_per_video=30,
            face_limit_per_frame=3,
            crop_size=224,
            confidence_threshold=0.8,
            nms_threshold=0.3,
        )


def test_corrupt_video_is_recorded_in_isolated_full_shape_dataset(tmp_path):
    manifest = tmp_path / "manifest.csv"
    video_root = tmp_path / "videos"
    video_root.mkdir()

    rows = _source_rows()
    _write_manifest(manifest, rows)
    for row in rows:
        source = video_root / row["video_path"]
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(b"not a video")

    output = tmp_path / "phase4b"
    report = process_dataset(
        manifest_path=manifest,
        video_root=video_root,
        model_path=Path(YUNET_MODEL),
        output_dir=output,
        interval_seconds=2.0,
        max_frames_per_video=2,
        face_limit_per_frame=3,
        crop_size=224,
        confidence_threshold=0.8,
        nms_threshold=0.3,
    )

    assert report["failed_videos"] == 106
    assert report["processed_videos"] == 0
    assert report["crops_generated"] == 0
    assert (output / "failed_videos.csv").is_file()
    assert (output / "no_face_videos.csv").is_file()
    assert (output / "face_crop_manifest.csv").is_file()


def test_no_face_synthetic_video_is_recorded(tmp_path):
    model = tmp_path / "yunet.onnx"
    shutil.copy(YUNET_MODEL, model)

    manifest = tmp_path / "manifest.csv"
    video_root = tmp_path / "videos"
    video_root.mkdir()

    rows = _source_rows()
    _write_manifest(manifest, rows)
    for row in rows:
        source = video_root / row["video_path"]
        source.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(source),
            cv2.VideoWriter_fourcc(*"mp4v"),
            10.0,
            (64, 64),
        )
        if not writer.isOpened():
            pytest.fail("OpenCV could not create a synthetic MP4")
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        writer.write(frame)
        writer.release()

    output = tmp_path / "phase4b"
    report = process_dataset(
        manifest_path=manifest,
        video_root=video_root,
        model_path=model,
        output_dir=output,
        interval_seconds=1.0,
        max_frames_per_video=1,
        face_limit_per_frame=3,
        crop_size=224,
        confidence_threshold=0.8,
        nms_threshold=0.3,
    )

    assert report["failed_videos"] == 0
    assert report["no_face_videos"] == 106
    assert report["processed_videos"] == 106
    assert report["crops_generated"] == 0


def test_crop_manifest_schema_is_exact(tmp_path):
    manifest = tmp_path / "face_crop_manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=CROP_COLUMNS)
        writer.writeheader()
    with manifest.open("r", encoding="utf-8", newline="") as source:
        assert csv.DictReader(source).fieldnames == CROP_COLUMNS
