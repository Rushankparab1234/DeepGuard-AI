from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2


YUNET_MODEL_SHA256 = "8F2383E4DD3CFBB4553EA8718107FC0423210DC964F9F4280604804ED2552FA4"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def build_readiness_report(
    *,
    training_manifest: Path,
    crop_root: Path,
    frame_status: Path | None,
    source_video_manifest: Path | None,
    model_path: Path,
    output_dir: Path,
    crop_size: int,
) -> dict:
    model_hash = sha256_file(model_path)
    if model_hash != YUNET_MODEL_SHA256:
        raise ValueError(
            f"YuNet SHA256 mismatch: expected {YUNET_MODEL_SHA256}, found {model_hash}"
        )

    rows = read_csv(training_manifest)
    if not rows:
        raise ValueError("Training manifest is empty")

    crop_root = crop_root.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    derived_root = output_dir / "crops"
    derived_root.mkdir(parents=True, exist_ok=True)

    output_rows = []
    failed_rows = []
    duplicate_paths = set()
    source_video_splits: dict[str, set[str]] = defaultdict(set)
    source_group_splits: dict[str, set[str]] = defaultdict(set)
    source_video_labels: dict[str, set[str]] = defaultdict(set)

    for row in rows:
        relative_path = (row.get("relative_path") or "").strip()
        sample_id = (row.get("sample_id") or "").strip()
        split = (row.get("split") or "").strip()
        source_video_id = (row.get("source_video_id") or "").strip()
        source_group_id = (row.get("source_group_id") or "").strip()
        label = (row.get("label") or "").strip()
        if not all((relative_path, sample_id, split, source_video_id, source_group_id)):
            failed_rows.append({"sample_id": sample_id, "reason": "missing required metadata"})
            continue

        source_crop = (crop_root / relative_path).resolve()
        try:
            source_crop.relative_to(crop_root)
        except ValueError:
            failed_rows.append({"sample_id": sample_id, "reason": "crop path escapes crop root"})
            continue
        if not source_crop.is_file():
            failed_rows.append({"sample_id": sample_id, "reason": "missing source crop"})
            continue

        image = cv2.imread(str(source_crop), cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            failed_rows.append({"sample_id": sample_id, "reason": "unreadable source crop"})
            continue

        resized = cv2.resize(
            image,
            (crop_size, crop_size),
            interpolation=cv2.INTER_AREA,
        )
        if resized.shape[:2] != (crop_size, crop_size):
            failed_rows.append({"sample_id": sample_id, "reason": "invalid crop dimensions"})
            continue

        target_relative = Path("crops") / split / source_group_id / f"{sample_id}.jpg"
        target_path = output_dir / target_relative
        target_path.parent.mkdir(parents=True, exist_ok=True)
        if target_path.exists():
            target_path.unlink()
        if not cv2.imwrite(str(target_path), resized):
            failed_rows.append({"sample_id": sample_id, "reason": "failed to write derived crop"})
            continue

        key = str(target_relative).casefold()
        if key in duplicate_paths:
            failed_rows.append({"sample_id": sample_id, "reason": "duplicate derived path"})
            continue
        duplicate_paths.add(key)

        output_row = dict(row)
        output_row["original_relative_path"] = relative_path
        output_row["relative_path"] = target_relative.as_posix()
        output_row["crop_width"] = crop_size
        output_row["crop_height"] = crop_size
        output_row["detector"] = "YuNet"
        output_row["detector_model_sha256"] = model_hash
        output_rows.append(output_row)

        source_video_splits[source_video_id].add(split)
        source_group_splits[source_group_id].add(split)
        source_video_labels[source_video_id].add(label)

    split_rows = defaultdict(list)
    for row in output_rows:
        split_rows[row["split"]].append(row)

    split_validation_errors = []
    for split in ("train", "validation", "test"):
        split_data = split_rows[split]
        if not split_data:
            split_validation_errors.append(f"{split}: no derived crops")
        labels = {row["label"] for row in split_data}
        if labels != {"0", "1"}:
            split_validation_errors.append(f"{split}: missing real or fake class")

    leaked_videos = sorted(
        video_id
        for video_id, splits in source_video_splits.items()
        if len(splits) > 1
    )
    leaked_groups = sorted(
        group_id
        for group_id, splits in source_group_splits.items()
        if len(splits) > 1
    )

    frame_status_stats = {
        "total_status_rows": 0,
        "no_face_frames": 0,
        "failed_samples": len(failed_rows),
    }
    if frame_status and frame_status.is_file():
        status_rows = read_csv(frame_status)
        frame_status_stats["total_status_rows"] = len(status_rows)
        frame_status_stats["no_face_frames"] = sum(
            int(row.get("yunet_face_count", "0") or "0") == 0
            for row in status_rows
        )
        frame_status_stats["failed_samples"] = (
            len(failed_rows)
            + sum(
                int(row.get("yunet_face_count", "0") or "0") < 0
                for row in status_rows
            )
        )

    source_video_stats = {
        "source_videos": len(source_video_splits),
        "pilot_source_groups": len(source_group_splits),
        "labels_by_source_video": {
            video_id: sorted(labels)
            for video_id, labels in source_video_labels.items()
        },
    }

    if source_video_manifest and source_video_manifest.is_file():
        source_rows = read_csv(source_video_manifest)
        source_video_stats["total_source_videos_in_manifest"] = len(source_rows)
        source_video_stats["real_videos"] = sum(
            str(row.get("label")) == "0" for row in source_rows
        )
        source_video_stats["fake_videos"] = sum(
            str(row.get("label")) == "1" for row in source_rows
        )
        source_video_stats["total_source_groups_in_manifest"] = len(
            {str(row.get("source_group_id")) for row in source_rows if row.get("source_group_id")}
        )

    split_stats = {}
    for split in ("train", "validation", "test"):
        split_data = split_rows[split]
        split_stats[split] = {
            "detected_faces": len(split_data),
            "real": sum(row["label"] == "0" for row in split_data),
            "fake": sum(row["label"] == "1" for row in split_data),
            "source_groups": len({
                row["source_group_id"] for row in split_data
            }),
        }

    output_manifest = output_dir / "manifest.csv"
    fieldnames = list(output_rows[0]) if output_rows else list(rows[0]) + [
        "crop_width",
        "crop_height",
        "detector",
        "detector_model_sha256",
    ]
    with output_manifest.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    failed_output = output_dir / "failed_samples.csv"
    with failed_output.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=["sample_id", "reason"])
        writer.writeheader()
        writer.writerows(failed_rows)

    report = {
        "status": "PASS" if not split_validation_errors and not leaked_videos and not leaked_groups else "FAIL",
        "pilot_dataset": True,
        "pilot_note": "This is the 78-frame YuNet integration pilot, not a meaningful deepfake benchmark.",
        "yunet_model_sha256": model_hash,
        "derived_crop_size": [crop_size, crop_size],
        "training_manifest": str(training_manifest),
        "crop_root": str(crop_root),
        "output_dir": str(output_dir),
        "source_videos": source_video_stats,
        "split_stats": split_stats,
        "detected_faces": len(output_rows),
        "no_face_frames": frame_status_stats["no_face_frames"],
        "failed_samples": frame_status_stats["failed_samples"],
        "leaked_videos": leaked_videos,
        "leaked_source_groups": leaked_groups,
        "duplicate_derived_paths": 0,
        "split_validation_errors": split_validation_errors,
        "manifest": str(output_manifest),
        "failed_samples_manifest": str(failed_output),
    }
    (output_dir / "readiness_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare derived YuNet face crops and generate a dataset readiness report."
    )
    parser.add_argument(
        "--training-manifest",
        type=Path,
        default=Path(r"C:\AI-Projects\DeepGuard-AI\metadata\sdfvd_yunet_training_manifest.csv"),
    )
    parser.add_argument(
        "--crop-root",
        type=Path,
        default=Path(r"C:\DeepGuard-Datasets\DeepGuard_YuNet_Crops_V3_78"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(r"C:\AI-Projects\DeepGuard-AI\data\phase4a_yunet_face_crops"),
    )
    parser.add_argument(
        "--frame-status",
        type=Path,
        default=Path(r"C:\DeepGuard-Datasets\DeepGuard_YuNet_Crops_V3_78\frame_crop_status.csv"),
    )
    parser.add_argument(
        "--source-video-manifest",
        type=Path,
        default=Path(r"C:\DeepGuard-Datasets\SDFVD\metadata\sdfvd_training_manifest_split.csv"),
    )
    parser.add_argument(
        "--yunet-model",
        type=Path,
        default=Path(r"C:\DeepGuard-Datasets\SDFVD\models\yunet\face_detection_yunet_2023mar.onnx"),
    )
    parser.add_argument("--crop-size", type=int, default=224)
    args = parser.parse_args()

    report = build_readiness_report(
        training_manifest=args.training_manifest.resolve(),
        crop_root=args.crop_root.resolve(),
        frame_status=args.frame_status.resolve(),
        source_video_manifest=args.source_video_manifest.resolve(),
        model_path=args.yunet_model.resolve(),
        output_dir=args.output.resolve(),
        crop_size=args.crop_size,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    sys.exit(main())
