"""
Build a training manifest for the 78-frame DeepGuard YuNet integration pilot.

This script:
- Reads the fixed 106-video SDFVD manifest.
- Reads the 78-frame extracted-frame manifest.
- Reads the 74-crop YuNet manifest and 78-frame crop status manifest.
- Computes SHA-256 for each referenced original source video.
- Preserves the fixed group split and source frame index/timestamp.
- Writes a training manifest compatible with the current training.py schema.

It does not modify source videos, source manifests, crops, annotations, or checkpoints.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path


REQUIRED_VIDEO_COLUMNS = {
    "video_id", "video_path", "label", "class_name", "source_group_id", "split"
}
REQUIRED_FRAME_COLUMNS = {
    "frame_id", "video_id", "source_group_id", "split", "label",
    "frame_position", "actual_timestamp_seconds", "frame_index"
}
REQUIRED_CROP_COLUMNS = {
    "frame_id", "video_id", "source_group_id", "split", "label",
    "face_index", "crop_path", "confidence", "confidence_threshold",
    "nms_threshold", "crop_policy"
}
REQUIRED_STATUS_COLUMNS = {
    "frame_id", "video_id", "source_group_id", "split", "label",
    "yunet_face_count", "crop_paths"
}


def read_csv(path):
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def require_columns(rows, required, path):
    if not rows:
        raise ValueError(f"{path} is empty.")
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def as_int(value, field, row_id):
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{row_id}: invalid {field}={value!r}") from exc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-manifest", required=True)
    parser.add_argument("--frame-manifest", required=True)
    parser.add_argument("--crop-manifest", required=True)
    parser.add_argument("--frame-status", required=True)
    parser.add_argument("--video-root", required=True,
                        help="Root containing videos_real/ and videos_fake/.")
    parser.add_argument("--crop-root", required=True,
                        help="Extracted YuNet crop package root containing yunet_crops/.")
    parser.add_argument("--yunet-model", required=True,
                        help="Path to the exact YuNet ONNX model used to generate the crops.")
    parser.add_argument("--output", default="metadata/sdfvd_yunet_training_manifest.csv")
    parser.add_argument("--hash-cache", default="metadata/sdfvd_source_video_hashes.csv")
    args = parser.parse_args()

    video_manifest_path = Path(args.video_manifest).resolve()
    frame_manifest_path = Path(args.frame_manifest).resolve()
    crop_manifest_path = Path(args.crop_manifest).resolve()
    frame_status_path = Path(args.frame_status).resolve()
    video_root = Path(args.video_root).resolve()
    crop_root = Path(args.crop_root).resolve()
    yunet_model_path = Path(args.yunet_model).resolve()
    output_path = Path(args.output).resolve()
    hash_cache_path = Path(args.hash_cache).resolve()

    if not yunet_model_path.is_file():
        raise FileNotFoundError(f"Missing YuNet ONNX model: {yunet_model_path}")
    yunet_model_sha256 = sha256_file(yunet_model_path)

    videos = read_csv(video_manifest_path)
    frames = read_csv(frame_manifest_path)
    crops = read_csv(crop_manifest_path)
    statuses = read_csv(frame_status_path)

    require_columns(videos, REQUIRED_VIDEO_COLUMNS, video_manifest_path)
    require_columns(frames, REQUIRED_FRAME_COLUMNS, frame_manifest_path)
    require_columns(crops, REQUIRED_CROP_COLUMNS, crop_manifest_path)
    require_columns(statuses, REQUIRED_STATUS_COLUMNS, frame_status_path)

    if len(videos) != 106 or len(frames) != 78 or len(statuses) != 78:
        raise ValueError(
            f"Expected 106 videos, 78 frame-status rows and 78 source frames; "
            f"found {len(videos)}, {len(statuses)}, {len(frames)}."
        )

    video_by_id = {}
    for row in videos:
        vid = row["video_id"].strip()
        if vid in video_by_id:
            raise ValueError(f"Duplicate video_id in source manifest: {vid}")
        video_by_id[vid] = row

    frame_by_id = {}
    for row in frames:
        fid = row["frame_id"].strip()
        if fid in frame_by_id:
            raise ValueError(f"Duplicate frame_id in frame manifest: {fid}")
        frame_by_id[fid] = row

    status_by_id = {}
    for row in statuses:
        fid = row["frame_id"].strip()
        if fid in status_by_id:
            raise ValueError(f"Duplicate frame_id in frame status: {fid}")
        status_by_id[fid] = row

    if set(frame_by_id) != set(status_by_id):
        raise ValueError("Frame manifest and frame-status IDs do not match.")

    # Confirm source metadata joins and fixed split assignments.
    for fid, frame in frame_by_id.items():
        vid = frame["video_id"].strip()
        if vid not in video_by_id:
            raise ValueError(f"{fid}: source video {vid} is missing from video manifest.")
        source = video_by_id[vid]
        status = status_by_id[fid]
        expected_label = "real" if int(source["label"]) == 0 else "fake"
        checks = {
            "source_group_id": source["source_group_id"],
            "split": source["split"],
            "label": expected_label,
        }
        for key, expected in checks.items():
            actual = frame[key].strip()
            if actual != str(expected):
                raise ValueError(f"{fid}: {key} mismatch: frame={actual!r}, video={expected!r}")
            if status[key].strip() != str(expected):
                raise ValueError(f"{fid}: frame status {key} mismatch.")

    # Hash each unique source video once; cache output is audit-only and is regenerated.
    hash_by_video = {}
    hash_rows = []
    for vid, row in sorted(video_by_id.items()):
        relative_video = Path(row["video_path"])
        source_path = (video_root / relative_video).resolve()
        try:
            source_path.relative_to(video_root)
        except ValueError as exc:
            raise ValueError(f"Video path escapes video root: {row['video_path']}") from exc
        if not source_path.is_file():
            raise FileNotFoundError(f"Missing source video for {vid}: {source_path}")
        digest = sha256_file(source_path)
        hash_by_video[vid] = digest
        hash_rows.append({
            "video_id": vid,
            "source_group_id": row["source_group_id"],
            "split": row["split"],
            "label": row["label"],
            "video_path": row["video_path"],
            "source_video_sha256": digest,
        })

    # Ensure distinct source videos do not unexpectedly share identical content.
    digest_to_video = {}
    for vid, digest in hash_by_video.items():
        if digest in digest_to_video and digest_to_video[digest] != vid:
            raise ValueError(
                f"Duplicate video content hash for {digest_to_video[digest]} and {vid}."
            )
        digest_to_video[digest] = vid

    crop_rows_by_frame = {}
    for crop in crops:
        fid = crop["frame_id"].strip()
        crop_rows_by_frame.setdefault(fid, []).append(crop)

    # Pilot uses one YuNet crop per detected face. Current 78-frame audit shows
    # no multi-face rows; reject duplicates to satisfy training.py's unique
    # (source_video_id, frame_index) invariant.
    for fid, items in crop_rows_by_frame.items():
        if len(items) != 1:
            raise ValueError(
                f"{fid}: expected exactly one crop for this pilot frame, found {len(items)}."
            )

    output_rows = []
    for fid, frame in sorted(frame_by_id.items()):
        status = status_by_id[fid]
        crop_items = crop_rows_by_frame.get(fid, [])
        detected_count = as_int(status["yunet_face_count"], "yunet_face_count", fid)
        if detected_count == 0:
            if crop_items:
                raise ValueError(f"{fid}: status says no detection but crop manifest has a crop.")
            continue
        if detected_count != len(crop_items):
            raise ValueError(
                f"{fid}: status count {detected_count} != crop rows {len(crop_items)}."
            )

        vid = frame["video_id"].strip()
        source = video_by_id[vid]
        for crop in crop_items:
            relative_crop = Path(crop["crop_path"])
            crop_path = (crop_root / relative_crop).resolve()
            try:
                crop_path.relative_to(crop_root)
            except ValueError as exc:
                raise ValueError(f"Crop path escapes crop root: {crop['crop_path']}") from exc
            if not crop_path.is_file():
                raise FileNotFoundError(f"Missing YuNet crop for {fid}: {crop_path}")

            frame_index = as_int(frame["frame_index"], "frame_index", fid)
            timestamp = float(frame["actual_timestamp_seconds"])
            if frame_index < 0 or timestamp < 0:
                raise ValueError(f"{fid}: frame index and timestamp must be non-negative.")

            preprocessing = {
                "detector": "YuNet",
                "detector_model": "face_detection_yunet_2023mar.onnx",
                "detector_model_sha256": yunet_model_sha256,
                "confidence_threshold": float(crop["confidence_threshold"]),
                "nms_threshold": float(crop["nms_threshold"]),
                "crop_policy": crop["crop_policy"],
                "padding_pixels": int(crop.get("padding_pixels") or 0),
                "resize": "handled_by_training_pipeline",
                "sampling_strategy": "preselected_early_middle_late",
                "interval_seconds": 1.0,
                "interval_seconds_note": (
                    "Legacy schema compatibility placeholder only; these pilot frames "
                    "were selected at early/middle/late positions, not by fixed interval."
                ),
                "max_frames_per_video": 3,
                "pilot_dataset": True,
            }
            provenance = (
                "SDFVD dataset, Mendeley Data DOI 10.17632/bcmkfgct2s.1; "
                "source group pairing visually verified by user; "
                "YuNet face crops generated with OpenCV FaceDetectorYN; "
                "pilot frame selection early/middle/late; "
                "manual V3 annotations retained separately for detector audit."
            )
            sample_id = f"{fid}_face_{int(crop['face_index']):02d}"
            output_rows.append({
                "sample_id": sample_id,
                "relative_path": relative_crop.as_posix(),
                "label": int(source["label"]),
                "source_video_id": vid,
                "source_group_id": source["source_group_id"],
                "source_video_sha256": hash_by_video[vid],
                "split": source["split"],
                "frame_index": frame_index,
                "timestamp_seconds": f"{timestamp:.6f}",
                "preprocessing_config": json.dumps(preprocessing, sort_keys=True),
                "dataset_provenance": provenance,
            })

    if not output_rows:
        raise ValueError("No YuNet crop samples were produced.")
    if len({r["sample_id"] for r in output_rows}) != len(output_rows):
        raise ValueError("Duplicate sample_id generated.")
    if len({r["relative_path"].casefold() for r in output_rows}) != len(output_rows):
        raise ValueError("Duplicate crop paths generated.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    hash_cache_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    with hash_cache_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(hash_rows[0]))
        writer.writeheader()
        writer.writerows(hash_rows)

    split_counts = {}
    for split in ("train", "validation", "test"):
        split_counts[split] = {
            "total": sum(r["split"] == split for r in output_rows),
            "real": sum(r["split"] == split and int(r["label"]) == 0 for r in output_rows),
            "fake": sum(r["split"] == split and int(r["label"]) == 1 for r in output_rows),
        }

    print(json.dumps({
        "status": "manifest_created",
        "source_videos_hashed": len(hash_rows),
        "source_frames_in_audit": len(frame_by_id),
        "frames_without_yunet_crop": sum(
            as_int(s["yunet_face_count"], "yunet_face_count", s["frame_id"]) == 0
            for s in statuses
        ),
        "training_samples": len(output_rows),
        "split_counts": split_counts,
        "manifest": str(output_path),
        "hash_cache": str(hash_cache_path),
        "yunet_model_sha256": yunet_model_sha256,
        "note": "This is a 78-frame integration pilot, not the final full-video training dataset."
    }, indent=2))


if __name__ == "__main__":
    main()
