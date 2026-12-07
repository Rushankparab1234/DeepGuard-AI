from __future__ import annotations

import csv
import json
import random
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from app.config import settings
from app.services.media_validation import MediaValidationError, sha256_file, validate_video
from app.services.video_preprocessing import preprocess_video


LABELS = {"authentic": 0, "real": 0, "0": 0, "manipulated": 1, "fake": 1, "1": 1}
MANIFEST_COLUMNS = [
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


@dataclass
class DatasetPreparationResult:
    summary: dict
    manifest_path: Path
    invalid_path: Path


def _assign_group_splits(group_video_labels: Dict[str, List[int]], seed: int) -> Dict[str, str]:
    """Assign whole source groups to deterministic, approximately stratified splits."""
    randomizer = random.Random(seed)
    split_names = ("train", "validation", "test")
    proportions = {"train": 0.70, "validation": 0.15, "test": 0.15}
    counts = {
        group_id: Counter(labels)
        for group_id, labels in group_video_labels.items()
    }
    group_frequency = {
        label: sum(label in group_counts for group_counts in counts.values())
        for label in (0, 1)
    }
    tie_breakers = {group_id: randomizer.random() for group_id in sorted(counts)}
    group_order = sorted(
        counts,
        key=lambda group_id: (
            -sum(1 / max(1, group_frequency[label]) for label in counts[group_id]),
            -sum(counts[group_id].values()),
            tie_breakers[group_id],
            group_id,
        ),
    )
    target_counts = {
        label: sum(group_counts[label] for group_counts in counts.values())
        for label in (0, 1)
    }
    assigned_counts = {split: Counter() for split in split_names}
    assigned_groups = {split: 0 for split in split_names}
    assignments: Dict[str, str] = {}

    for group_id in group_order:
        group_counts = counts[group_id]
        best_split = None
        best_score = float("inf")
        for split in split_names:
            score = 0.0
            for label in (0, 1):
                target = target_counts[label] * proportions[split]
                before = (assigned_counts[split][label] - target) / max(1.0, target)
                after = (assigned_counts[split][label] + group_counts[label] - target) / max(1.0, target)
                score += after * after - before * before
                if assigned_counts[split][label] == 0 and group_counts[label] > 0:
                    score -= 1000
            target_groups = len(group_order) * proportions[split]
            before_groups = (assigned_groups[split] - target_groups) / max(1.0, target_groups)
            after_groups = (assigned_groups[split] + 1 - target_groups) / max(1.0, target_groups)
            score += after_groups * after_groups - before_groups * before_groups
            if assigned_groups[split] == 0:
                score -= 1000
            if score < best_score:
                best_score = score
                best_split = split
        assignments[group_id] = best_split
        assigned_groups[best_split] += 1
        assigned_counts[best_split].update(group_counts)
    return assignments


def _safe_dataset_path(dataset_root: Path, source_path: str) -> Path:
    root = dataset_root.resolve()
    candidate = Path(source_path)
    if not candidate.is_absolute():
        candidate = root / candidate
    candidate = candidate.resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError("Manifest path resolves outside the configured dataset directory.") from exc
    return candidate


def _read_manifest(manifest_path: Path) -> List[dict]:
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as manifest_file:
        reader = csv.DictReader(manifest_file)
        required = {"path", "label", "source_video_id", "source_group_id"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            missing = sorted(required - set(reader.fieldnames or []))
            raise ValueError(
                "Source manifest is missing required columns: "
                f"{', '.join(missing)}. Supply explicit source_video_id and source_group_id values; "
                "relationships are never inferred from filenames."
            )
        return [dict(row) for row in reader]


def prepare_dataset(
    manifest_path: Path,
    dataset_root: Path,
    output_dir: Path,
    *,
    seed: int = 42,
    interval_seconds: Optional[float] = None,
    max_frames_per_video: Optional[int] = None,
    dataset_provenance: str = "User-supplied local dataset; source/license details must be documented by the user.",
) -> DatasetPreparationResult:
    interval_seconds = interval_seconds or settings.frame_sampling_interval_seconds
    max_frames_per_video = max_frames_per_video or settings.max_sampled_frames
    dataset_root = dataset_root.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    frames_root = output_dir / "frames"
    frames_root.mkdir(parents=True, exist_ok=True)

    raw_rows = _read_manifest(manifest_path)
    invalid: List[dict] = []
    prepared_inputs: List[dict] = []
    hash_rows: Dict[str, List[dict]] = defaultdict(list)

    for row_number, row in enumerate(raw_rows, start=2):
        source_path_value = (row.get("path") or "").strip()
        label_value = (row.get("label") or "").strip().lower()
        if not source_path_value or label_value not in LABELS:
            invalid.append({"row": row_number, "path": source_path_value, "reason": "missing path or unsupported label"})
            continue
        try:
            source_path = _safe_dataset_path(dataset_root, source_path_value)
            metadata = validate_video(source_path)
        except (OSError, ValueError) as exc:
            invalid.append(
                {
                    "row": row_number,
                    "path": source_path_value,
                    "reason": getattr(exc, "code", "invalid_media"),
                    "details": str(exc),
                }
            )
            continue

        source_video_id = (row.get("source_video_id") or "").strip()
        source_group_id = (row.get("source_group_id") or "").strip()
        if not source_video_id or not source_group_id:
            invalid.append(
                {
                    "row": row_number,
                    "path": source_path_value,
                    "reason": "missing source_video_id or source_group_id; provide an explicit mapping",
                }
            )
            continue
        prepared = {
            "row": row_number,
            "source_path": source_path,
            "source_video_id": source_video_id,
            "source_group_id": source_group_id,
            "label": LABELS[label_value],
            "sha256": metadata.sha256,
            "provenance": (row.get("dataset_provenance") or dataset_provenance).strip(),
            "metadata": metadata,
        }
        prepared_inputs.append(prepared)
        hash_rows[metadata.sha256].append(prepared)

    invalid_hashes = set()
    duplicate_hashes = set()
    for digest, items in hash_rows.items():
        if len(items) > 1:
            if len({item["label"] for item in items}) > 1:
                invalid_hashes.add(digest)
                reason = "duplicate file hash has conflicting labels"
            else:
                duplicate_hashes.add(digest)
                reason = "duplicate file hash"
            for item in items:
                invalid.append({"row": item["row"], "path": str(item["source_path"]), "reason": reason})

    clean_inputs = [
        item for item in prepared_inputs
        if item["sha256"] not in invalid_hashes and item["sha256"] not in duplicate_hashes
    ]
    video_metadata: Dict[str, set] = defaultdict(set)
    for item in clean_inputs:
        video_metadata[item["source_video_id"]].add(
            (item["label"], item["source_group_id"], item["sha256"])
        )
    conflicting_sources = {
        source_id for source_id, metadata in video_metadata.items() if len(metadata) > 1
    }
    for item in clean_inputs:
        if item["source_video_id"] in conflicting_sources:
            invalid.append(
                {
                    "row": item["row"],
                    "path": str(item["source_path"]),
                    "reason": "source_video_id maps to conflicting labels, groups, or files",
                }
            )
    clean_inputs = [item for item in clean_inputs if item["source_video_id"] not in conflicting_sources]

    group_video_labels: Dict[str, List[int]] = defaultdict(list)
    for item in clean_inputs:
        group_video_labels[item["source_group_id"]].append(item["label"])
    split_by_group = _assign_group_splits(group_video_labels, seed)
    output_rows: List[dict] = []
    errors_by_sample: List[dict] = []
    processed_source_ids = set()
    processed_source_groups = set()
    for source_index, item in enumerate(clean_inputs):
        sample_id = f"{item['sha256'][:16]}-{source_index:05d}"
        frame_dir = frames_root / sample_id
        try:
            result = preprocess_video(
                item["source_path"],
                frame_dir,
                validated_video=item["metadata"],
                interval_seconds=interval_seconds,
                max_frames=max_frames_per_video,
            )
        except (OSError, ValueError) as exc:
            if frame_dir.exists():
                shutil.rmtree(frame_dir)
            invalid.append(
                {
                    "row": item["row"],
                    "path": str(item["source_path"]),
                    "reason": getattr(exc, "code", "preprocessing_failed"),
                    "details": str(exc),
                }
            )
            continue

        split = split_by_group[item["source_group_id"]]
        processed_source_ids.add(item["source_video_id"])
        processed_source_groups.add(item["source_group_id"])
        preprocessing_config = json.dumps(
            {"interval_seconds": interval_seconds, "max_frames_per_video": max_frames_per_video},
            sort_keys=True,
        )
        for frame in result.frames:
            relative_path = (Path("frames") / sample_id / frame.file_name).as_posix()
            output_rows.append(
                {
                    "sample_id": f"{sample_id}-{frame.frame_index:09d}",
                    "relative_path": relative_path,
                    "label": item["label"],
                    "source_video_id": item["source_video_id"],
                    "source_group_id": item["source_group_id"],
                    "source_video_sha256": item["sha256"],
                    "split": split,
                    "frame_index": frame.frame_index,
                    "timestamp_seconds": frame.timestamp_seconds,
                    "preprocessing_config": preprocessing_config,
                    "dataset_provenance": item["provenance"],
                }
            )
        if result.errors:
            errors_by_sample.extend(
                {"row": item["row"], "path": str(item["source_path"]), "reason": error}
                for error in result.errors
            )

    manifest_output = output_dir / "manifest.csv"
    with manifest_output.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(output_rows)

    invalid.extend(errors_by_sample)
    invalid_output = output_dir / "invalid_samples.csv"
    invalid_columns = ["row", "path", "reason", "details"]
    with invalid_output.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=invalid_columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(invalid)

    class_distribution = Counter(str(row["label"]) for row in output_rows)
    split_distribution = Counter(row["split"] for row in output_rows)
    class_distribution_by_split = {
        split: dict(Counter(str(row["label"]) for row in output_rows if row["split"] == split))
        for split in ("train", "validation", "test")
    }
    split_validation_errors = []
    for split in ("train", "validation", "test"):
        split_rows = [row for row in output_rows if row["split"] == split]
        if not split_rows:
            split_validation_errors.append(f"The {split} split is empty; provide more independent source groups.")
        if {row["label"] for row in split_rows} != {0, 1}:
            split_validation_errors.append(
                f"The {split} split does not contain both classes; review source-group composition or add data."
            )
    manifest_digest = sha256_file(manifest_output)
    summary = {
        "source_manifest": str(manifest_path),
        "dataset_root": str(dataset_root),
        "seed": seed,
        "manifest_rows_media_validated": len(prepared_inputs),
        "source_videos_prepared": len(processed_source_ids),
        "samples": len(output_rows),
        "class_distribution": dict(class_distribution),
        "class_distribution_by_split": class_distribution_by_split,
        "split_distribution": dict(split_distribution),
        "invalid_source_rows": len(invalid) - len(errors_by_sample),
        "preprocessing_warnings": len(errors_by_sample),
        "duplicate_source_hashes": len(duplicate_hashes),
        "conflicting_hashes": len(invalid_hashes),
        "source_groups_prepared": len(processed_source_groups),
        "split_unit": "source_group_id; every video and extracted frame inherits its source group's split",
        "split_assignments": split_by_group,
        "split_validation_errors": split_validation_errors,
        "manifest_sha256": manifest_digest,
        "frame_sampling": {
            "interval_seconds": interval_seconds,
            "max_frames_per_video": max_frames_per_video,
        },
        "manifest": manifest_output.name,
        "invalid_samples": invalid_output.name,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return DatasetPreparationResult(summary, manifest_output, invalid_output)
