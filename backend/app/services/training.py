from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from app.services.ml import EXPECTED_LABEL_MAP


def _training_modules():
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, Dataset
        from torchvision import transforms
        from torchvision.models import mobilenet_v3_small
    except Exception as exc:
        raise RuntimeError(
            "CPU PyTorch/TorchVision is unavailable. Install compatible Windows CPU wheels before training."
        ) from exc
    return torch, nn, DataLoader, Dataset, transforms, mobilenet_v3_small


REQUIRED_MANIFEST_COLUMNS = {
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
}
VALID_SPLITS = {"train", "validation", "test"}


def validate_dataset_manifest(manifest_path: Path, dataset_root: Path) -> dict:
    errors: List[str] = []
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as manifest_file:
        reader = csv.DictReader(manifest_file)
        missing_columns = REQUIRED_MANIFEST_COLUMNS - set(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(
                "Prepared dataset manifest is missing required columns: "
                + ", ".join(sorted(missing_columns))
            )
        rows = [dict(row) for row in reader]
    if not rows:
        raise ValueError(f"Prepared dataset manifest is empty: {manifest_path}")

    root = dataset_root.resolve()
    seen_samples = set()
    seen_paths = set()
    seen_video_frames = set()
    video_metadata: Dict[str, tuple] = {}
    source_hash_metadata: Dict[str, dict] = {}
    video_splits: Dict[str, set] = defaultdict(set)
    group_splits: Dict[str, set] = defaultdict(set)
    video_labels: Dict[str, int] = {}

    for row_number, row in enumerate(rows, start=2):
        sample_id = (row.get("sample_id") or "").strip()
        relative_path = (row.get("relative_path") or "").strip()
        video_id = (row.get("source_video_id") or "").strip()
        group_id = (row.get("source_group_id") or "").strip()
        source_hash = (row.get("source_video_sha256") or "").strip().lower()
        split = (row.get("split") or "").strip()
        if row.get("dataset_provenance") is None:
            errors.append(f"Row {row_number}: dataset_provenance must be a string value.")
        if not isinstance(row.get("preprocessing_config"), str):
            errors.append(f"Row {row_number}: preprocessing_config must be a JSON string.")
        try:
            label = int(row.get("label", ""))
            frame_index = int(row.get("frame_index", ""))
            timestamp = float(row.get("timestamp_seconds", ""))
            if label not in EXPECTED_LABEL_MAP.values():
                raise ValueError("label must be 0 or 1")
            if frame_index < 0 or not math.isfinite(timestamp) or timestamp < 0:
                raise ValueError("frame_index and timestamp_seconds must be non-negative")
        except (TypeError, ValueError) as exc:
            errors.append(f"Row {row_number}: invalid label or frame metadata ({exc}).")
            continue
        if not sample_id:
            errors.append(f"Row {row_number}: sample_id is missing.")
        elif sample_id in seen_samples:
            errors.append(f"Row {row_number}: duplicate sample_id {sample_id!r}.")
        seen_samples.add(sample_id)
        if not video_id or not group_id:
            errors.append(f"Row {row_number}: source_video_id and source_group_id are required.")
            continue
        try:
            if len(source_hash) != 64:
                raise ValueError("source_video_sha256 must contain 64 hexadecimal characters")
            int(source_hash, 16)
        except ValueError as exc:
            errors.append(f"Row {row_number}: invalid source_video_sha256 ({exc}).")
            continue
        if split not in VALID_SPLITS:
            errors.append(f"Row {row_number}: invalid split {split!r}; expected train, validation, or test.")
            continue
        try:
            preprocessing_config = json.loads(row.get("preprocessing_config", ""))
            if not isinstance(preprocessing_config, dict):
                raise ValueError("preprocessing_config must be a JSON object")
            interval_value = preprocessing_config.get("interval_seconds", 0)
            max_frames = preprocessing_config.get("max_frames_per_video", 0)
            if (
                isinstance(interval_value, bool)
                or not isinstance(interval_value, (int, float))
                or isinstance(max_frames, bool)
            ):
                raise ValueError("sampling configuration values must be numeric, not boolean")
            interval_seconds = float(interval_value)
            if not math.isfinite(interval_seconds) or interval_seconds <= 0:
                raise ValueError("interval_seconds must be positive")
            if not isinstance(max_frames, int) or max_frames <= 0:
                raise ValueError("max_frames_per_video must be positive")
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            errors.append(f"Row {row_number}: invalid preprocessing_config ({exc}).")
            continue
        metadata = (label, group_id, source_hash)
        hash_metadata = source_hash_metadata.setdefault(
            source_hash, {"source_video_ids": set(), "labels": set()}
        )
        hash_metadata["source_video_ids"].add(video_id)
        hash_metadata["labels"].add(label)
        if video_id in video_metadata and video_metadata[video_id] != metadata:
            errors.append(
                f"Row {row_number}: source_video_id {video_id!r} has conflicting label, group, or source hash."
            )
        video_metadata[video_id] = metadata
        video_splits[video_id].add(split)
        group_splits[group_id].add(split)
        video_labels[video_id] = label
        video_frame = (video_id, frame_index)
        if video_frame in seen_video_frames:
            errors.append(
                f"Row {row_number}: duplicate frame_index {frame_index} for source_video_id {video_id!r}."
            )
        seen_video_frames.add(video_frame)
        if not relative_path:
            errors.append(f"Row {row_number}: relative_path is missing.")
            continue
        try:
            candidate = (root / relative_path).resolve()
        except (OSError, RuntimeError) as exc:
            errors.append(f"Row {row_number}: cannot resolve frame path {relative_path!r}: {exc}.")
            continue
        try:
            candidate.relative_to(root)
        except ValueError as exc:
            errors.append(f"Row {row_number}: frame path escapes the dataset root: {relative_path!r}.")
            continue
        if not candidate.is_file():
            errors.append(f"Row {row_number}: frame file is missing: {relative_path!r}.")
            continue
        normalized_path = str(candidate).casefold()
        if normalized_path in seen_paths:
            errors.append(f"Row {row_number}: duplicate frame path {relative_path!r}.")
        seen_paths.add(normalized_path)
        try:
            with Image.open(candidate) as image:
                image.verify()
        except (OSError, ValueError) as exc:
            errors.append(f"Row {row_number}: frame is unreadable: {relative_path!r} ({exc}).")
            continue
        row["_absolute_path"] = str(candidate)

    for video_id, splits in video_splits.items():
        if len(splits) > 1:
            errors.append(f"Source video {video_id!r} appears in multiple splits: {sorted(splits)}.")
    for group_id, splits in group_splits.items():
        if len(splits) > 1:
            errors.append(f"Source group {group_id!r} appears in multiple splits: {sorted(splits)}.")
    for source_hash, metadata in source_hash_metadata.items():
        if len(metadata["source_video_ids"]) > 1:
            errors.append(
                f"Duplicate source_video_sha256 {source_hash} maps to multiple source_video_id values."
            )
        if len(metadata["labels"]) > 1:
            errors.append(
                f"Source video hash {source_hash} has conflicting labels."
            )
    split_counts = Counter(row.get("split", "") for row in rows)
    for split in sorted(VALID_SPLITS):
        if split_counts[split] == 0:
            errors.append(f"The {split} split is empty.")
    if errors:
        raise ValueError("Invalid prepared dataset manifest:\n- " + "\n- ".join(errors[:50]))

    class_distribution = {
        split: {str(label): sum(1 for row in rows if row["split"] == split and int(row["label"]) == label)
                for label in sorted(EXPECTED_LABEL_MAP.values())}
        for split in sorted(VALID_SPLITS)
    }
    class_balance = {
        split: {
            "classes_present": [
                int(label) for label, count in class_distribution[split].items() if count > 0
            ],
            "missing_classes": [
                int(label) for label, count in class_distribution[split].items() if count == 0
            ],
        }
        for split in sorted(VALID_SPLITS)
    }
    class_balance_warnings = [
        f"{split} split is missing class {label}."
        for split, balance in class_balance.items()
        for label in balance["missing_classes"]
    ]
    return {
        "rows": rows,
        "sample_count": len(rows),
        "video_count": len(video_metadata),
        "source_group_count": len(group_splits),
        "class_distribution_by_split": class_distribution,
        "class_balance_by_split": class_balance,
        "class_balance_warnings": class_balance_warnings,
        "videos": video_labels,
    }


def _read_split(
    manifest_path: Path,
    dataset_root: Path,
    split: str,
    *,
    require_both_classes: bool = True,
) -> List[dict]:
    validated = validate_dataset_manifest(manifest_path, dataset_root)
    rows = [row for row in validated["rows"] if row.get("split") == split]
    if not rows:
        raise ValueError(f"No {split} samples exist in {manifest_path}.")
    if require_both_classes and {int(row["label"]) for row in rows} != set(EXPECTED_LABEL_MAP.values()):
        raise ValueError(f"The {split} split must contain both classes; observed {sorted({row['label'] for row in rows})}.")
    return rows


def _class_counts_and_weights(labels: List[int]) -> tuple[dict, List[float]]:
    counts = Counter(labels)
    if set(counts) != {0, 1}:
        raise ValueError("Training data must contain both classes to calculate class weights.")
    total = len(labels)
    weights = [total / (2 * counts[label]) for label in (0, 1)]
    return {str(label): counts[label] for label in (0, 1)}, weights


def _manifest_sha256(manifest_path: Path) -> str:
    return _sha256(manifest_path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as checkpoint:
        for chunk in iter(lambda: checkpoint.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _package_version(package_name: str) -> str:
    try:
        return version(package_name)
    except PackageNotFoundError:
        return "not-installed"


def train_detector(
    manifest_path: Path,
    dataset_root: Path,
    output_path: Path,
    *,
    epochs: int = 5,
    batch_size: int = 16,
    learning_rate: float = 0.0003,
    seed: int = 42,
    class_weighting: bool = True,
) -> dict:
    if epochs <= 0 or batch_size <= 0 or learning_rate <= 0:
        raise ValueError("Epochs, batch size, and learning rate must be positive.")
    validated_manifest = validate_dataset_manifest(manifest_path, dataset_root)
    train_rows = [row for row in validated_manifest["rows"] if row["split"] == "train"]
    validation_rows = [row for row in validated_manifest["rows"] if row["split"] == "validation"]
    if not train_rows or not validation_rows:
        raise ValueError("Training requires non-empty train and validation splits.")
    if {int(row["label"]) for row in train_rows} != {0, 1}:
        raise ValueError("The train split must contain both classes.")
    if {int(row["label"]) for row in validation_rows} != {0, 1}:
        raise ValueError("The validation split must contain both classes.")
    train_class_counts, computed_class_weights = _class_counts_and_weights(
        [int(row["label"]) for row in train_rows]
    )
    torch, nn, DataLoader, Dataset, transforms, model_factory = _training_modules()

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_num_threads(max(1, min(torch.get_num_threads(), 4)))
    preprocessing = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    class ManifestDataset(Dataset):
        def __init__(self, rows: List[dict]):
            self.rows = rows

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index):
            row = self.rows[index]
            with Image.open(row["_absolute_path"]) as image:
                tensor = preprocessing(image.convert("RGB"))
            return tensor, int(row["label"])

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        ManifestDataset(train_rows),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=generator,
    )
    validation_loader = DataLoader(
        ManifestDataset(validation_rows),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = model_factory(weights=None, num_classes=2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    training_loss_function = nn.CrossEntropyLoss(
        weight=torch.tensor(computed_class_weights, dtype=torch.float32) if class_weighting else None
    )
    validation_loss_function = nn.CrossEntropyLoss()
    best_validation_loss = float("inf")
    best_state = None
    training_log = output_path.parent / "training_log.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with training_log.open("w", encoding="utf-8") as log_file:
        for epoch in range(1, epochs + 1):
            model.train()
            train_loss_sum = 0.0
            train_count = 0
            for images, labels in train_loader:
                optimizer.zero_grad(set_to_none=True)
                logits = model(images)
                loss = training_loss_function(logits, labels)
                loss.backward()
                optimizer.step()
                train_loss_sum += float(loss.item()) * len(labels)
                train_count += len(labels)

            model.eval()
            validation_loss_sum = 0.0
            validation_count = 0
            correct = 0
            with torch.inference_mode():
                for images, labels in validation_loader:
                    logits = model(images)
                    loss = validation_loss_function(logits, labels)
                    validation_loss_sum += float(loss.item()) * len(labels)
                    validation_count += len(labels)
                    correct += int((logits.argmax(dim=1) == labels).sum().item())

            epoch_result = {
                "epoch": epoch,
                "train_loss": train_loss_sum / train_count,
                "validation_loss": validation_loss_sum / validation_count,
                "validation_accuracy": correct / validation_count,
            }
            log_file.write(json.dumps(epoch_result) + "\n")
            log_file.flush()
            if epoch_result["validation_loss"] < best_validation_loss:
                best_validation_loss = epoch_result["validation_loss"]
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError("Training did not produce a valid checkpoint.")
    torch.save(best_state, output_path)
    checkpoint_hash = _sha256(output_path)
    provenance = sorted({row.get("dataset_provenance", "") for row in train_rows + validation_rows})
    metadata = {
        "architecture": "mobilenet_v3_small",
        "model_version": f"deepguard-mobilenet-v3-small-{checkpoint_hash[:12]}",
        "class_mapping": EXPECTED_LABEL_MAP,
        "training_configuration": {
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "seed": seed,
            "device": "cpu",
            "class_weighting": class_weighting,
            "training_class_counts": train_class_counts,
            "class_weights": computed_class_weights if class_weighting else None,
            "weights": "random initialization; no pretrained weights downloaded",
        },
        "dataset": {
            "manifest": manifest_path.name,
            "manifest_sha256": _manifest_sha256(manifest_path),
            "provenance": provenance,
            "train_samples": len(train_rows),
            "validation_samples": len(validation_rows),
            "train_source_video_ids": sorted({row["source_video_id"] for row in train_rows}),
            "validation_source_video_ids": sorted({row["source_video_id"] for row in validation_rows}),
            "train_source_group_ids": sorted({row["source_group_id"] for row in train_rows}),
            "validation_source_group_ids": sorted({row["source_group_id"] for row in validation_rows}),
            "class_distribution_by_split": validated_manifest["class_distribution_by_split"],
            "best_validation_loss": best_validation_loss,
        },
        "checkpoint_sha256": checkpoint_hash,
        "software_versions": {
            "python": sys.version.split()[0],
            "python_packages": {
                name: _package_version(name)
                for name in ("torch", "torchvision", "opencv-python", "numpy", "Pillow", "scikit-learn")
            }
        },
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_log": training_log.name,
    }
    metadata_path = output_path.with_suffix(".json")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def _classification_metrics(labels: List[int], scores: List[float]) -> dict:
    if not labels:
        return {
            "samples": 0,
            "class_distribution": {"0": 0, "1": 0},
            "accuracy": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "confusion_matrix": [[0, 0], [0, 0]],
            "roc_auc": None,
            "roc_auc_status": "undefined_no_samples",
            "average_precision": None,
            "average_precision_status": "undefined_no_samples",
        }
    predictions = [int(score >= 0.5) for score in scores]
    distribution = Counter(labels)
    if len(distribution) < 2:
        roc_auc = None
        average_precision = None
        metric_status = "undefined_single_class_test_set"
    else:
        roc_auc = float(roc_auc_score(labels, scores))
        average_precision = float(average_precision_score(labels, scores))
        metric_status = "computed"
    return {
        "samples": len(labels),
        "class_distribution": {str(label): distribution[label] for label in (0, 1)},
        "threshold": 0.5,
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
        "roc_auc": roc_auc,
        "roc_auc_status": metric_status,
        "average_precision": average_precision,
        "average_precision_status": metric_status,
    }


def _aggregate_video_scores(rows: List[dict], labels: List[int], scores: List[float]) -> List[dict]:
    video_values: Dict[str, dict] = {}
    for row, label, score in zip(rows, labels, scores):
        video_id = row["source_video_id"]
        value = video_values.setdefault(
            video_id,
            {"source_video_id": video_id, "source_group_id": row["source_group_id"], "labels": set(), "scores": []},
        )
        value["labels"].add(label)
        value["scores"].append(score)
    videos = []
    for video_id, value in sorted(video_values.items()):
        if len(value["labels"]) != 1:
            raise ValueError(f"Video {video_id!r} has conflicting frame labels.")
        videos.append(
            {
                "source_video_id": video_id,
                "source_group_id": value["source_group_id"],
                "label": next(iter(value["labels"])),
                "score": float(np.mean(value["scores"])),
                "frame_count": len(value["scores"]),
            }
        )
    return videos


def _group_evaluation(videos: List[dict]) -> dict:
    grouped: Dict[str, List[dict]] = defaultdict(list)
    for video in videos:
        grouped[video["source_group_id"]].append(video)
    labels: List[int] = []
    scores: List[float] = []
    mixed_label_groups = 0
    group_class_distribution = Counter()
    for group_id, group_videos in grouped.items():
        group_labels = {video["label"] for video in group_videos}
        if len(group_labels) != 1:
            mixed_label_groups += 1
            group_class_distribution["mixed"] += 1
            continue
        label = next(iter(group_labels))
        labels.append(label)
        scores.append(float(np.mean([video["score"] for video in group_videos])))
        group_class_distribution[str(label)] += 1
    metrics = _classification_metrics(labels, scores)
    metrics.update(
        {
            "status": "computed_for_single_class_groups" if labels else "unavailable_no_single_class_groups",
            "source_groups_excluded_with_mixed_labels": mixed_label_groups,
            "source_groups_evaluated": len(grouped),
            "source_groups_in_metrics": len(labels),
            "group_class_distribution": dict(group_class_distribution),
        }
    )
    return metrics


def evaluate_detector(
    manifest_path: Path,
    dataset_root: Path,
    checkpoint_path: Path,
    output_json: Path,
) -> dict:
    validated_manifest = validate_dataset_manifest(manifest_path, dataset_root)
    test_rows = [row for row in validated_manifest["rows"] if row["split"] == "test"]
    if not test_rows:
        raise ValueError("The test split is empty.")
    metadata_path = checkpoint_path.with_suffix(".json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("architecture") != "mobilenet_v3_small" or metadata.get("class_mapping") != EXPECTED_LABEL_MAP:
        raise ValueError("Checkpoint metadata does not match the supported model and class mapping.")
    training_source_ids = set(metadata.get("dataset", {}).get("train_source_video_ids", []))
    validation_source_ids = set(metadata.get("dataset", {}).get("validation_source_video_ids", []))
    training_group_ids = set(metadata.get("dataset", {}).get("train_source_group_ids", []))
    validation_group_ids = set(metadata.get("dataset", {}).get("validation_source_group_ids", []))
    test_source_ids = {row["source_video_id"] for row in test_rows}
    test_group_ids = {row["source_group_id"] for row in test_rows}
    if not training_source_ids or not validation_source_ids or not training_group_ids or not validation_group_ids:
        raise ValueError("Checkpoint metadata lacks source-video or source-group split provenance.")
    if (training_source_ids | validation_source_ids) & test_source_ids:
        raise ValueError("A source_video_id appears in both training/validation and held-out test splits.")
    if (training_group_ids | validation_group_ids) & test_group_ids:
        raise ValueError("A source_group_id appears in both training/validation and held-out test splits.")
    if metadata.get("dataset", {}).get("manifest_sha256") != _manifest_sha256(manifest_path):
        raise ValueError("Dataset manifest hash does not match the checkpoint's recorded manifest.")
    torch, _, DataLoader, Dataset, transforms, model_factory = _training_modules()
    if _sha256(checkpoint_path) != metadata.get("checkpoint_sha256"):
        raise ValueError("Checkpoint hash does not match its metadata.")

    preprocessing = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    class ManifestDataset(Dataset):
        def __len__(self):
            return len(test_rows)

        def __getitem__(self, index):
            row = test_rows[index]
            with Image.open(row["_absolute_path"]) as image:
                tensor = preprocessing(image.convert("RGB"))
            return tensor, int(row["label"])

    model = model_factory(weights=None, num_classes=2)
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True), strict=True)
    model.eval()
    loader = DataLoader(ManifestDataset(), batch_size=16, shuffle=False, num_workers=0)
    labels: List[int] = []
    scores: List[float] = []
    with torch.inference_mode():
        for images, targets in loader:
            probabilities = torch.softmax(model(images), dim=1)
            labels.extend(int(label) for label in targets.tolist())
            scores.extend(float(value) for value in probabilities[:, 1].tolist())

    videos = _aggregate_video_scores(test_rows, labels, scores)
    frame_metrics = _classification_metrics(labels, scores)
    video_metrics = _classification_metrics(
        [video["label"] for video in videos],
        [video["score"] for video in videos],
    )
    metrics = {
        "dataset_manifest": manifest_path.name,
        "dataset_manifest_sha256": _manifest_sha256(manifest_path),
        "checkpoint_sha256": metadata["checkpoint_sha256"],
        "frames_evaluated": len(labels),
        "videos_evaluated": len(videos),
        "source_groups_evaluated": len({row["source_group_id"] for row in test_rows}),
        "frame_class_distribution": dict(Counter(str(label) for label in labels)),
        "video_class_distribution": dict(Counter(str(video["label"]) for video in videos)),
        "frame_level": frame_metrics,
        "video_level": video_metrics,
        "group_level": _group_evaluation(videos),
        "video_aggregation": "arithmetic mean of manipulated-class frame probabilities; threshold=0.5",
        "group_aggregation": (
            "Arithmetic mean of per-video mean scores. Binary group metrics are computed only for groups "
            "whose videos all have the same label; mixed-label source groups are counted and excluded."
        ),
        "note": (
            "Frame metrics are correlated diagnostics. Video-level metrics count each source video once. "
            "Group-level metrics do not assign a binary truth label to mixed authentic/manipulated groups."
        ),
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
