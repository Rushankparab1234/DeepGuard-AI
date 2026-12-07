"""
Validate the Stage 1 SDFVD YuNet training manifest.

Performs structural checks matching the existing training.py manifest contract,
without importing the training module or modifying any files.
"""

import argparse
import csv
import json
from collections import defaultdict, Counter
from pathlib import Path
from PIL import Image

REQUIRED = {
    "sample_id", "relative_path", "label", "source_video_id",
    "source_group_id", "source_video_sha256", "split", "frame_index",
    "timestamp_seconds", "preprocessing_config", "dataset_provenance"
}
SPLITS = {"train", "validation", "test"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--dataset-root", required=True,
                        help="Extracted YuNet crop package root containing yunet_crops/.")
    args = parser.parse_args()

    manifest_path = Path(args.manifest).resolve()
    root = Path(args.dataset_root).resolve()
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = REQUIRED - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError("Manifest has no samples.")

    errors = []
    sample_ids, paths, video_frames = set(), set(), set()
    video_meta, video_splits, group_splits, hash_to_video = {}, defaultdict(set), defaultdict(set), {}
    split_classes = {s: Counter() for s in SPLITS}

    for line, row in enumerate(rows, start=2):
        sid, rel = row["sample_id"].strip(), row["relative_path"].strip()
        vid, gid = row["source_video_id"].strip(), row["source_group_id"].strip()
        split = row["split"].strip()
        try:
            label = int(row["label"])
            frame_index = int(row["frame_index"])
            timestamp = float(row["timestamp_seconds"])
            if label not in (0, 1) or frame_index < 0 or timestamp < 0:
                raise ValueError("label/frame/timestamp out of range")
        except Exception as exc:
            errors.append(f"Line {line}: invalid numeric metadata: {exc}")
            continue
        if not sid or sid in sample_ids:
            errors.append(f"Line {line}: missing or duplicate sample_id {sid!r}")
        sample_ids.add(sid)
        if split not in SPLITS:
            errors.append(f"Line {line}: invalid split {split!r}")
        else:
            split_classes[split][label] += 1
        if not vid or not gid:
            errors.append(f"Line {line}: source video/group missing")
        digest = row["source_video_sha256"].strip().lower()
        if len(digest) != 64:
            errors.append(f"Line {line}: SHA-256 must be 64 hex characters")
        else:
            try:
                int(digest, 16)
            except ValueError:
                errors.append(f"Line {line}: SHA-256 is not hexadecimal")
        if digest in hash_to_video and hash_to_video[digest] != vid:
            errors.append(f"Line {line}: same hash maps to multiple video IDs")
        hash_to_video[digest] = vid
        metadata = (label, gid, digest)
        if vid in video_meta and video_meta[vid] != metadata:
            errors.append(f"Line {line}: conflicting metadata for video {vid}")
        video_meta[vid] = metadata
        video_splits[vid].add(split)
        group_splits[gid].add(split)
        vf = (vid, frame_index)
        if vf in video_frames:
            errors.append(f"Line {line}: duplicate frame index for video {vid}")
        video_frames.add(vf)

        try:
            config = json.loads(row["preprocessing_config"])
            if not isinstance(config, dict):
                raise ValueError("not a JSON object")
            if float(config["confidence_threshold"]) != 0.8:
                errors.append(f"Line {line}: unexpected confidence threshold")
            if float(config["nms_threshold"]) != 0.3:
                errors.append(f"Line {line}: unexpected NMS threshold")
            if float(config["interval_seconds"]) <= 0 or int(config["max_frames_per_video"]) <= 0:
                errors.append(f"Line {line}: legacy sampling fields invalid")
        except Exception as exc:
            errors.append(f"Line {line}: invalid preprocessing_config: {exc}")

        candidate = (root / rel).resolve()
        try:
            candidate.relative_to(root)
        except ValueError:
            errors.append(f"Line {line}: path escapes dataset root")
            continue
        if not candidate.is_file():
            errors.append(f"Line {line}: missing crop {rel}")
            continue
        key = str(candidate).casefold()
        if key in paths:
            errors.append(f"Line {line}: duplicate crop path {rel}")
        paths.add(key)
        try:
            with Image.open(candidate) as im:
                im.verify()
        except Exception as exc:
            errors.append(f"Line {line}: unreadable image {rel}: {exc}")

    for vid, splits in video_splits.items():
        if len(splits) != 1:
            errors.append(f"Video {vid} appears in multiple splits.")
    for gid, splits in group_splits.items():
        if len(splits) != 1:
            errors.append(f"Group {gid} appears in multiple splits.")
    for split in SPLITS:
        if not split_classes[split]:
            errors.append(f"Split {split} is empty.")
        elif split_classes[split][0] == 0 or split_classes[split][1] == 0:
            errors.append(f"Split {split} is missing a class.")

    report = {
        "manifest": str(manifest_path),
        "dataset_root": str(root),
        "samples": len(rows),
        "videos": len(video_meta),
        "groups": len(group_splits),
        "split_class_counts": {
            s: {"real_0": split_classes[s][0], "fake_1": split_classes[s][1],
                "total": sum(split_classes[s].values())}
            for s in sorted(SPLITS)
        },
        "errors": errors,
        "status": "PASS" if not errors else "FAIL",
    }
    print(json.dumps(report, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
