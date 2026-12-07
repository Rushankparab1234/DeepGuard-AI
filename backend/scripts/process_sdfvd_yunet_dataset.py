from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.face_detection import (
    FaceDetectorUnavailableError,
    detect_faces,
    load_yunet,
)


REQUIRED_COLUMNS = {
    "video_id",
    "video_path",
    "label",
    "source_group_id",
    "split",
}

CROP_COLUMNS = [
    "crop_path",
    "video_id",
    "source_group_id",
    "label",
    "split",
    "frame_index",
    "timestamp_seconds",
    "detection_confidence",
    "x1",
    "y1",
    "x2",
    "y2",
    "source_video_path",
]

VIDEO_COLUMNS = [
    "video_id",
    "source_group_id",
    "label",
    "split",
    "source_video_path",
    "status",
    "frames_sampled",
    "faces_detected",
    "crops_generated",
    "no_face_frames",
    "failure_reason",
]


class DatasetValidationError(ValueError):
    pass


def read_manifest(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise DatasetValidationError(
                f"Missing manifest columns: {', '.join(sorted(missing))}"
            )
        return [dict(row) for row in reader]


def validate_manifest(
    manifest_path: Path,
    video_root: Path,
) -> tuple[list[dict], dict]:
    rows = read_manifest(manifest_path)
    if len(rows) != 106:
        raise DatasetValidationError(
            f"Expected 106 source videos; found {len(rows)}"
        )

    video_paths: set[str] = set()
    video_ids: set[str] = set()
    group_splits: dict[str, set[str]] = defaultdict(set)
    split_counts = Counter()
    label_counts = Counter()
    missing: list[str] = []

    for line_number, row in enumerate(rows, start=2):
        video_id = (row.get("video_id") or "").strip()
        relative_video = (row.get("video_path") or "").strip()
        source_group = (row.get("source_group_id") or "").strip()
        split = (row.get("split") or "").strip()
        label = (row.get("label") or "").strip()

        if not video_id:
            raise DatasetValidationError(f"Line {line_number}: missing video_id")
        if video_id in video_ids:
            raise DatasetValidationError(f"Duplicate video_id: {video_id}")
        video_ids.add(video_id)
        if split not in {"train", "validation", "test"}:
            raise DatasetValidationError(
                f"{video_id}: invalid split {split!r}"
            )
        if label not in {"0", "1"}:
            raise DatasetValidationError(
                f"{video_id}: invalid label {label!r}"
            )
        if not source_group:
            raise DatasetValidationError(
                f"{video_id}: missing source_group_id"
            )

        if not relative_video:
            raise DatasetValidationError(
                f"{video_id}: missing video_path"
            )
        relative_key = relative_video.replace("\\", "/").casefold()
        if relative_key in video_paths:
            raise DatasetValidationError(
                f"Duplicate video_path: {relative_video}"
            )
        video_paths.add(relative_key)

        source_path = (video_root / relative_video).resolve()
        try:
            source_path.relative_to(video_root.resolve())
        except ValueError as exc:
            raise DatasetValidationError(
                f"{video_id}: video path escapes video root"
            ) from exc
        if not source_path.is_file():
            missing.append(str(source_path))

        group_splits[source_group].add(split)
        split_counts[split] += 1
        label_counts[label] += 1

    if missing:
        raise DatasetValidationError(
            "Missing source videos: " + "; ".join(missing[:10])
        )

    leaked_groups = sorted(
        group_id
        for group_id, splits in group_splits.items()
        if len(splits) > 1
    )
    if leaked_groups:
        raise DatasetValidationError(
            f"Source groups span multiple splits: {', '.join(leaked_groups)}"
        )

    expected_split_counts = {
        "train": 74,
        "validation": 16,
        "test": 16,
    }
    if dict(split_counts) != expected_split_counts:
        raise DatasetValidationError(
            f"Unexpected split counts: {dict(split_counts)}"
        )

    expected_group_counts = {
        "train": 37,
        "validation": 8,
        "test": 8,
    }
    group_counts = {
        split: len(
            {
                row["source_group_id"]
                for row in rows
                if row["split"] == split
            }
        )
        for split in ("train", "validation", "test")
    }
    if group_counts != expected_group_counts:
        raise DatasetValidationError(
            f"Unexpected source-group counts: {group_counts}"
        )

    if label_counts != Counter({"0": 53, "1": 53}):
        raise DatasetValidationError(
            f"Unexpected label counts: {dict(label_counts)}"
        )

    summary = {
        "source_videos": len(rows),
        "source_groups": len(group_splits),
        "real_videos": label_counts["0"],
        "fake_videos": label_counts["1"],
        "split_video_counts": dict(split_counts),
        "split_source_group_counts": group_counts,
        "leaked_source_groups": leaked_groups,
    }
    return rows, summary


def _safe_crop_name(
    video_id: str,
    frame_index: int,
    face_index: int,
    detection_index: int,
) -> str:
    return (
        f"{video_id}_frame_{frame_index:06d}"
        f"_face_{face_index:02d}_{detection_index:04d}.jpg"
    )


def process_dataset(
    *,
    manifest_path: Path,
    video_root: Path,
    model_path: Path,
    output_dir: Path,
    interval_seconds: float,
    max_frames_per_video: int,
    face_limit_per_frame: int,
    crop_size: int,
    confidence_threshold: float,
    nms_threshold: float,
):
    output_dir = output_dir.resolve()
    if output_dir.exists():
        required_existing = [
            output_dir / "crops",
            output_dir / "face_crop_manifest.csv",
            output_dir / "readiness_report.json",
        ]
        if any(path.exists() for path in required_existing):
            raise FileExistsError(
                f"Refusing to overwrite existing Phase 4B output: {output_dir}"
            )

    rows, manifest_summary = validate_manifest(manifest_path, video_root)
    detector = load_yunet(
        model_path,
        confidence_threshold=confidence_threshold,
        nms_threshold=nms_threshold,
    )

    crops_dir = output_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=False)

    crop_rows: list[dict] = []
    video_rows: list[dict] = []
    failed_rows: list[dict] = []
    no_face_rows: list[dict] = []
    crop_path_set: set[str] = set()
    sampled_frame_count = 0
    detected_face_count = 0

    for row in rows:
        video_id = row["video_id"].strip()
        source_group_id = row["source_group_id"].strip()
        label = row["label"].strip()
        split = row["split"].strip()
        relative_video = row["video_path"].strip()
        source_path = (video_root / relative_video).resolve()

        capture = cv2.VideoCapture(str(source_path))
        if not capture.isOpened():
            capture.release()
            failed = {
                "video_id": video_id,
                "source_group_id": source_group_id,
                "label": label,
                "split": split,
                "source_video_path": relative_video,
                "status": "failed",
                "frames_sampled": 0,
                "faces_detected": 0,
                "crops_generated": 0,
                "no_face_frames": 0,
                "failure_reason": "Could not open video",
            }
            failed_rows.append(
                {key: failed[key] for key in (
                    "video_id",
                    "source_group_id",
                    "label",
                    "split",
                    "source_video_path",
                    "failure_reason",
                )}
            )
            video_rows.append(failed)
            continue

        fps = float(capture.get(cv2.CAP_PROP_FPS))
        reported_frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0 or reported_frame_count <= 0:
            capture.release()
            failed = {
                "video_id": video_id,
                "source_group_id": source_group_id,
                "label": label,
                "split": split,
                "source_video_path": relative_video,
                "status": "failed",
                "frames_sampled": 0,
                "faces_detected": 0,
                "crops_generated": 0,
                "no_face_frames": 0,
                "failure_reason": "Invalid FPS or frame-count metadata",
            }
            failed_rows.append(
                {key: failed[key] for key in (
                    "video_id",
                    "source_group_id",
                    "label",
                    "split",
                    "source_video_path",
                    "failure_reason",
                )}
            )
            video_rows.append(failed)
            continue

        frames_sampled = 0
        faces_detected = 0
        crops_generated = 0
        no_face_frames = 0

        try:
            frame_index = 0
            next_sample_at = 0.0
            while frames_sampled < max_frames_per_video and frame_index < reported_frame_count:
                decoded, frame = capture.read()
                if not decoded or frame is None:
                    break
                timestamp = frame_index / fps
                if timestamp + 1e-9 >= next_sample_at:
                    frames_sampled += 1
                    sampled_frame_count += 1
                    detections = detect_faces(detector, frame)
                    detections = detections[:face_limit_per_frame]
                    if not detections:
                        no_face_frames += 1

                    for detection_index, detection in enumerate(detections, start=1):
                        faces_detected += 1
                        detected_face_count += 1
                        crop = cv2.resize(
                            frame[
                                detection.y1:detection.y2,
                                detection.x1:detection.x2,
                            ],
                            (crop_size, crop_size),
                            interpolation=cv2.INTER_AREA,
                        )
                        if crop.size == 0:
                            continue

                        crop_name = _safe_crop_name(
                            video_id,
                            frame_index,
                            detection.face_index,
                            detection_index,
                        )
                        crop_relative = (
                            Path("crops")
                            / split
                            / source_group_id
                            / label
                            / crop_name
                        )
                        crop_path = output_dir / crop_relative
                        crop_path.parent.mkdir(parents=True, exist_ok=True)
                        crop_key = str(crop_relative).casefold()
                        if crop_key in crop_path_set:
                            continue
                        if crop_path.exists():
                            continue
                        if not cv2.imwrite(str(crop_path), crop):
                            continue

                        crop_path_set.add(crop_key)
                        crops_generated += 1
                        crop_rows.append(
                            {
                                "crop_path": crop_relative.as_posix(),
                                "video_id": video_id,
                                "source_group_id": source_group_id,
                                "label": label,
                                "split": split,
                                "frame_index": frame_index,
                                "timestamp_seconds": f"{timestamp:.6f}",
                                "detection_confidence": f"{detection.confidence:.6f}",
                                "x1": detection.x1,
                                "y1": detection.y1,
                                "x2": detection.x2,
                                "y2": detection.y2,
                                "source_video_path": relative_video,
                            }
                        )
                    next_sample_at += interval_seconds
                frame_index += 1
        finally:
            capture.release()

        if frames_sampled == 0:
            failed = {
                "video_id": video_id,
                "source_group_id": source_group_id,
                "label": label,
                "split": split,
                "source_video_path": relative_video,
                "status": "failed",
                "frames_sampled": 0,
                "faces_detected": 0,
                "crops_generated": 0,
                "no_face_frames": 0,
                "failure_reason": "No frames were sampled",
            }
            failed_rows.append(
                {key: failed[key] for key in (
                    "video_id",
                    "source_group_id",
                    "label",
                    "split",
                    "source_video_path",
                    "failure_reason",
                )}
            )
            video_rows.append(failed)
            continue

        status = "no_face" if faces_detected == 0 else "processed"
        video_row = {
            "video_id": video_id,
            "source_group_id": source_group_id,
            "label": label,
            "split": split,
            "source_video_path": relative_video,
            "status": status,
            "frames_sampled": frames_sampled,
            "faces_detected": faces_detected,
            "crops_generated": crops_generated,
            "no_face_frames": no_face_frames,
            "failure_reason": "",
        }
        video_rows.append(video_row)
        if status == "no_face":
            no_face_rows.append(
                {key: video_row[key] for key in (
                    "video_id",
                    "source_group_id",
                    "label",
                    "split",
                    "source_video_path",
                    "frames_sampled",
                    "no_face_frames",
                )}
            )

    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "face_crop_manifest.csv").open(
        "w", encoding="utf-8", newline=""
    ) as destination:
        writer = csv.DictWriter(destination, fieldnames=CROP_COLUMNS)
        writer.writeheader()
        writer.writerows(crop_rows)

    with (output_dir / "video_processing_summary.csv").open(
        "w", encoding="utf-8", newline=""
    ) as destination:
        writer = csv.DictWriter(destination, fieldnames=VIDEO_COLUMNS)
        writer.writeheader()
        writer.writerows(video_rows)

    with (output_dir / "failed_videos.csv").open(
        "w", encoding="utf-8", newline=""
    ) as destination:
        writer = csv.DictWriter(
            destination,
            fieldnames=[
                "video_id",
                "source_group_id",
                "label",
                "split",
                "source_video_path",
                "failure_reason",
            ],
        )
        writer.writeheader()
        writer.writerows(failed_rows)

    with (output_dir / "no_face_videos.csv").open(
        "w", encoding="utf-8", newline=""
    ) as destination:
        writer = csv.DictWriter(
            destination,
            fieldnames=[
                "video_id",
                "source_group_id",
                "label",
                "split",
                "source_video_path",
                "frames_sampled",
                "no_face_frames",
            ],
        )
        writer.writeheader()
        writer.writerows(no_face_rows)

    config = {
        "interval_seconds": interval_seconds,
        "max_frames_per_video": max_frames_per_video,
        "face_limit_per_frame": face_limit_per_frame,
        "crop_size": [crop_size, crop_size],
        "confidence_threshold": confidence_threshold,
        "nms_threshold": nms_threshold,
        "detector": "YuNet",
        "detector_model": "face_detection_yunet_2023mar.onnx",
        "detector_model_sha256": detector.model_sha256,
        "label_mapping": {"0": "real", "1": "fake"},
        "crop_policy": "bounding box clipped to frame; 224x224 resize",
    }
    (output_dir / "preprocessing_config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    split_crop_counts = {
        split: {
            "crops": sum(row["split"] == split for row in crop_rows),
            "real": sum(row["split"] == split and row["label"] == "0" for row in crop_rows),
            "fake": sum(row["split"] == split and row["label"] == "1" for row in crop_rows),
        }
        for split in ("train", "validation", "test")
    }
    split_video_counts = {
        split: {
            "total": sum(row["split"] == split for row in video_rows),
            "processed": sum(row["split"] == split and row["status"] == "processed" for row in video_rows),
            "no_face": sum(row["split"] == split and row["status"] == "no_face" for row in video_rows),
            "failed": sum(row["split"] == split and row["status"] == "failed" for row in video_rows),
            "real": sum(row["split"] == split and row["label"] == "0" for row in video_rows),
            "fake": sum(row["split"] == split and row["label"] == "1" for row in video_rows),
        }
        for split in ("train", "validation", "test")
    }

    group_splits: dict[str, set[str]] = defaultdict(set)
    video_splits: dict[str, set[str]] = defaultdict(set)
    crop_paths: set[str] = set()
    crop_duplicate_paths = 0
    for row in crop_rows:
        group_splits[row["source_group_id"]].add(row["split"])
        video_splits[row["video_id"]].add(row["split"])
        key = row["crop_path"].casefold()
        if key in crop_paths:
            crop_duplicate_paths += 1
        crop_paths.add(key)

    readiness = {
        "status": "PASS",
        "manifest_validation": manifest_summary,
        "processed_videos": len([row for row in video_rows if row["status"] in {"processed", "no_face"}]),
        "failed_videos": len(failed_rows),
        "no_face_videos": len(no_face_rows),
        "frames_sampled": sampled_frame_count,
        "faces_detected": detected_face_count,
        "crops_generated": len(crop_rows),
        "crop_duplicate_paths": crop_duplicate_paths,
        "leaked_source_groups": sorted(
            group_id
            for group_id, splits in group_splits.items()
            if len(splits) > 1
        ),
        "leaked_videos": sorted(
            video_id
            for video_id, splits in video_splits.items()
            if len(splits) > 1
        ),
        "split_video_counts": split_video_counts,
        "split_crop_counts": split_crop_counts,
        "label_mapping": {"0": "real", "1": "fake"},
        "pilot_dataset": False,
        "suitability": {
            "preliminary": True,
            "caveat": (
                "Crop counts are correlated by source video and identity. "
                "The full dataset may support a preliminary CPU experiment, "
                "but independent held-out generalization requires careful evaluation "
                "and additional appropriately licensed source-separated data."
            ),
        },
    }
    if crop_duplicate_paths:
        readiness["status"] = "FAIL"
    if readiness["leaked_source_groups"] or readiness["leaked_videos"]:
        readiness["status"] = "FAIL"

    (output_dir / "readiness_report.json").write_text(
        json.dumps(readiness, indent=2),
        encoding="utf-8",
    )
    return readiness


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Process the complete SDFVD source-video set with YuNet."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(
            r"C:\DeepGuard-Datasets\SDFVD\metadata\sdfvd_training_manifest_split.csv"
        ),
    )
    parser.add_argument(
        "--video-root",
        type=Path,
        default=Path(
            r"C:\DeepGuard-Datasets\SDFVD\extracted\SDFVD"
        ),
    )
    parser.add_argument(
        "--yunet-model",
        type=Path,
        default=Path(
            r"C:\DeepGuard-Datasets\SDFVD\models\yunet\face_detection_yunet_2023mar.onnx"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            r"C:\AI-Projects\DeepGuard-AI\data\phase4b_sdfvd_face_dataset"
        ),
    )
    parser.add_argument("--interval-seconds", type=float, default=2.0)
    parser.add_argument("--max-frames-per-video", type=int, default=30)
    parser.add_argument("--face-limit-per-frame", type=int, default=3)
    parser.add_argument("--crop-size", type=int, default=224)
    parser.add_argument("--confidence-threshold", type=float, default=0.8)
    parser.add_argument("--nms-threshold", type=float, default=0.3)
    args = parser.parse_args()

    if args.interval_seconds <= 0:
        raise SystemExit("interval-seconds must be greater than zero")
    if args.max_frames_per_video <= 0:
        raise SystemExit("max-frames-per-video must be greater than zero")
    if args.face_limit_per_frame <= 0:
        raise SystemExit("face-limit-per-frame must be greater than zero")

    try:
        report = process_dataset(
            manifest_path=args.manifest.resolve(),
            video_root=args.video_root.resolve(),
            model_path=args.yunet_model.resolve(),
            output_dir=args.output.resolve(),
            interval_seconds=args.interval_seconds,
            max_frames_per_video=args.max_frames_per_video,
            face_limit_per_frame=args.face_limit_per_frame,
            crop_size=args.crop_size,
            confidence_threshold=args.confidence_threshold,
            nms_threshold=args.nms_threshold,
        )
    except (DatasetValidationError, FaceDetectorUnavailableError, FileExistsError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
