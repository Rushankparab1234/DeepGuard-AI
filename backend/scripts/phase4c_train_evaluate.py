from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


EXPECTED_LABEL_MAP = {"authentic": 0, "manipulated": 1}
EXPECTED_WEIGHT_URL = (
    "https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth"
)
EXPECTED_WEIGHT_SHA256 = (
    "047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def locate_pretrained_cache() -> Path:
    cache = Path.home() / ".cache" / "torch" / "hub" / "checkpoints"
    weight = cache / "mobilenet_v3_small-047dcff4.pth"
    if not weight.is_file():
        raise FileNotFoundError(
            "Official IMAGENET1K_V1 pretrained weights are not in the local torchvision "
            f"cache. Expected: {weight}"
        )
    actual = sha256_file(weight)
    if actual.lower() != EXPECTED_WEIGHT_SHA256:
        raise ValueError(
            f"Pretrained weight SHA256 mismatch: expected {EXPECTED_WEIGHT_SHA256}, "
            f"found {actual}"
        )
    return weight


def validate_phase4b_manifest(
    manifest_path: Path,
    dataset_root: Path,
    source_manifest_path: Path,
    *,
    expected_source_video_count: int | None = 106,
    expected_split_crop_counts: dict[str, int] | None = None,
) -> tuple[list[dict], dict]:
    import torch

    with manifest_path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {
            "crop_path",
            "video_id",
            "source_group_id",
            "label",
            "split",
            "frame_index",
            "timestamp_seconds",
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"Phase 4B manifest is missing columns: {', '.join(sorted(missing))}"
            )
        rows = [dict(row) for row in reader]

    if not rows:
        raise ValueError("Phase 4B crop manifest is empty")

    source_rows = []
    with source_manifest_path.open("r", encoding="utf-8-sig", newline="") as source:
        source_reader = csv.DictReader(source)
        source_rows = [dict(row) for row in source_reader]

    source_by_video = {
        row["video_id"].strip(): row
        for row in source_rows
    }
    if expected_source_video_count is not None and len(source_by_video) != expected_source_video_count:
        raise ValueError(
            f"Source manifest must describe {expected_source_video_count} videos; "
            f"found {len(source_by_video)}"
        )
    if len(source_by_video) != len(source_rows):
        raise ValueError("Source manifest contains duplicate video IDs")

    crop_paths: set[str] = set()
    video_splits: dict[str, set[str]] = defaultdict(set)
    group_splits: dict[str, set[str]] = defaultdict(set)
    split_counts = Counter()
    label_counts = Counter()

    for line_number, row in enumerate(rows, start=2):
        relative_path = (row.get("crop_path") or "").strip()
        video_id = (row.get("video_id") or "").strip()
        source_group_id = (row.get("source_group_id") or "").strip()
        label = (row.get("label") or "").strip()
        split = (row.get("split") or "").strip()

        if not relative_path or not video_id or not source_group_id:
            raise ValueError(f"Row {line_number}: missing required crop identity")
        if label not in {"0", "1"}:
            raise ValueError(f"Row {line_number}: invalid label {label!r}")
        if split not in {"train", "validation", "test"}:
            raise ValueError(f"Row {line_number}: invalid split {split!r}")

        source = source_by_video.get(video_id)
        if source is None:
            raise ValueError(f"Row {line_number}: unknown source video {video_id}")
        if source["label"].strip() != label:
            raise ValueError(
                f"Row {line_number}: label differs from source manifest for {video_id}"
            )
        if source["source_group_id"].strip() != source_group_id:
            raise ValueError(
                f"Row {line_number}: source group differs from source manifest for {video_id}"
            )
        if source["split"].strip() != split:
            raise ValueError(
                f"Row {line_number}: split differs from source manifest for {video_id}"
            )

        crop_path = (dataset_root / relative_path).resolve()
        try:
            crop_path.relative_to(dataset_root.resolve())
        except ValueError as exc:
            raise ValueError(
                f"Row {line_number}: crop path escapes dataset root"
            ) from exc
        if not crop_path.is_file():
            raise ValueError(
                f"Row {line_number}: missing crop file {crop_path}"
            )
        try:
            with Image.open(crop_path) as image:
                image.verify()
            with Image.open(crop_path) as image:
                image.convert("RGB").load()
        except Exception as exc:
            raise ValueError(
                f"Row {line_number}: unreadable crop {crop_path}"
            ) from exc

        key = str(crop_path).casefold()
        if key in crop_paths:
            raise ValueError(f"Duplicate crop path: {crop_path}")
        crop_paths.add(key)

        row["_absolute_path"] = crop_path
        row["_label"] = int(label)
        row["_split"] = split
        video_splits[video_id].add(split)
        group_splits[source_group_id].add(split)
        split_counts[split] += 1
        label_counts[(split, int(label))] += 1

    leaked_videos = sorted(
        video_id
        for video_id, splits in video_splits.items()
        if len(splits) > 1
    )
    leaked_groups = sorted(
        group_id
        for group_id, splits in group_splits.items()
        if len(splits) > 1
    )
    if leaked_videos or leaked_groups:
        raise ValueError(
            f"Source leakage detected: videos={leaked_videos}, groups={leaked_groups}"
        )

    if expected_split_crop_counts is not None and split_counts != Counter(expected_split_crop_counts):
        raise ValueError(
            f"Unexpected Phase 4B split counts: {dict(split_counts)}; "
            f"expected {expected_split_crop_counts}"
        )

    for split in ("train", "validation", "test"):
        if (
            label_counts[(split, 0)] == 0
            or label_counts[(split, 1)] == 0
        ):
            raise ValueError(
                f"{split} split must contain both real and fake samples"
            )

    report = {
        "crop_count": len(rows),
        "video_count": len(video_splits),
        "source_group_count": len(group_splits),
        "split_counts": dict(split_counts),
        "class_counts_by_split": {
            split: {
                "real": label_counts[(split, 0)],
                "fake": label_counts[(split, 1)],
            }
            for split in ("train", "validation", "test")
        },
        "manifest_sha256": sha256_file(manifest_path),
        "source_manifest_sha256": sha256_file(source_manifest_path),
    }
    return rows, report


def build_model(pretrained_state_dict: dict):
    import torch
    from torchvision import models

    model = models.mobilenet_v3_small(weights=None, num_classes=2)

    compatible = {}
    for key, value in pretrained_state_dict.items():
        if key.startswith("classifier.3."):
            continue
        if key in model.state_dict() and model.state_dict()[key].shape == value.shape:
            compatible[key] = value

    result = model.load_state_dict(compatible, strict=False)
    missing = set(result.missing_keys)
    unexpected = set(result.unexpected_keys)
    if missing != {"classifier.3.weight", "classifier.3.bias"}:
        raise RuntimeError(
            f"Unexpected pretrained compatibility mismatch: missing={sorted(missing)}, "
            f"unexpected={sorted(unexpected)}"
        )

    for name, parameter in model.named_parameters():
        parameter.requires_grad = name.startswith("classifier")
    return model


def aggregate_video_predictions(rows: list[dict], labels: list[int], scores: list[float]):
    grouped = {}
    for row, label, score in zip(rows, labels, scores):
        video_id = row["video_id"]
        if video_id not in grouped:
            grouped[video_id] = {
                "video_id": video_id,
                "source_group_id": row["source_group_id"],
                "labels": set(),
                "scores": [],
            }
        grouped[video_id]["labels"].add(int(label))
        grouped[video_id]["scores"].append(float(score))

    predictions = []
    for video_id, data in grouped.items():
        if len(data["labels"]) != 1:
            continue
        mean_score = float(sum(data["scores"]) / len(data["scores"]))
        predictions.append(
            {
                "video_id": video_id,
                "source_group_id": data["source_group_id"],
                "label": next(iter(data["labels"])),
                "fake_probability_mean": mean_score,
                "prediction": 1 if mean_score >= 0.5 else 0,
                "crop_count": len(data["scores"]),
            }
        )
    return predictions


def classification_metrics(labels: list[int], scores: list[float]):
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    predictions = [1 if score >= 0.5 else 0 for score in scores]
    labels_array = np.asarray(labels)
    scores_array = np.asarray(scores)

    result = {
        "threshold": 0.5,
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision_real_0": float(
            precision_score(labels, predictions, pos_label=0, zero_division=0)
        ),
        "precision_fake_1": float(
            precision_score(labels, predictions, pos_label=1, zero_division=0)
        ),
        "recall_real_0": float(
            recall_score(labels, predictions, pos_label=0, zero_division=0)
        ),
        "recall_fake_1": float(
            recall_score(labels, predictions, pos_label=1, zero_division=0)
        ),
        "f1_real_0": float(
            f1_score(labels, predictions, pos_label=0, zero_division=0)
        ),
        "f1_fake_1": float(
            f1_score(labels, predictions, pos_label=1, zero_division=0)
        ),
        "confusion_matrix": confusion_matrix(
            labels, predictions, labels=[0, 1]
        ).tolist(),
    }
    if len(set(labels_array.tolist())) == 2:
        result["roc_auc"] = float(roc_auc_score(labels_array, scores_array))
        result["average_precision"] = float(
            average_precision_score(labels_array, scores_array)
        )
    else:
        result["roc_auc"] = None
        result["average_precision"] = None
    return result


def train_phase4c(
    manifest_path: Path,
    dataset_root: Path,
    source_manifest_path: Path,
    output_dir: Path,
    *,
    epochs_head: int,
    epochs_finetune: int,
    batch_size: int,
    learning_rate_head: float,
    learning_rate_finetune: float,
    seed: int,
):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms

    if output_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing model output: {output_dir}"
        )

    rows, dataset_report = validate_phase4b_manifest(
        manifest_path,
        dataset_root,
        source_manifest_path,
        expected_source_video_count=106,
        expected_split_crop_counts={
            "train": 152,
            "validation": 33,
            "test": 32,
        },
    )
    pretrained_path = locate_pretrained_cache()
    pretrained_state = torch.load(
        pretrained_path,
        map_location="cpu",
        weights_only=True,
    )

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_num_threads(max(1, min(torch.get_num_threads(), 4)))

    train_rows = [row for row in rows if row["_split"] == "train"]
    validation_rows = [row for row in rows if row["_split"] == "validation"]
    test_rows = [row for row in rows if row["_split"] == "test"]

    train_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(
                brightness=0.08,
                contrast=0.08,
                saturation=0.05,
                hue=0.02,
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )

    class Phase4BDataset(Dataset):
        def __init__(self, dataset_rows, transform):
            self.rows = dataset_rows
            self.transform = transform

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index):
            row = self.rows[index]
            with Image.open(row["_absolute_path"]) as image:
                tensor = self.transform(image.convert("RGB"))
            return tensor, row["_label"], index

    train_loader = DataLoader(
        Phase4BDataset(train_rows, train_transform),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )
    validation_loader = DataLoader(
        Phase4BDataset(validation_rows, eval_transform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    test_loader = DataLoader(
        Phase4BDataset(test_rows, eval_transform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = build_model(pretrained_state)
    loss_function = nn.CrossEntropyLoss(
        weight=torch.tensor(
            [
                len(train_rows) / (2 * sum(row["_label"] == 0 for row in train_rows)),
                len(train_rows) / (2 * sum(row["_label"] == 1 for row in train_rows)),
            ],
            dtype=torch.float32,
        )
    )

    history = []
    best_validation_loss = float("inf")
    best_state = None
    best_epoch = 0
    epochs_without_improvement = 0
    early_stopping_patience = 2

    def run_epochs(stage_name, epochs, learning_rate, trainable_prefix):
        nonlocal best_validation_loss, best_state, best_epoch
        nonlocal epochs_without_improvement
        for parameter in model.parameters():
            parameter.requires_grad = False
        for name, parameter in model.named_parameters():
            if name.startswith(trainable_prefix):
                parameter.requires_grad = True

        optimizer = torch.optim.AdamW(
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            lr=learning_rate,
        )

        for epoch_offset in range(1, epochs + 1):
            model.train()
            train_loss_sum = 0.0
            train_count = 0
            for images, labels, _ in train_loader:
                optimizer.zero_grad(set_to_none=True)
                logits = model(images)
                loss = loss_function(logits, labels)
                loss.backward()
                optimizer.step()
                train_loss_sum += float(loss.item()) * len(labels)
                train_count += len(labels)

            model.eval()
            validation_loss_sum = 0.0
            validation_count = 0
            validation_scores = []
            validation_labels = []
            validation_rows_batch = []
            with torch.inference_mode():
                for images, labels, batch_rows in validation_loader:
                    logits = model(images)
                    loss = nn.CrossEntropyLoss()(logits, labels)
                    validation_loss_sum += float(loss.item()) * len(labels)
                    validation_count += len(labels)
                    probabilities = torch.softmax(logits, dim=1)[:, 1]
                    validation_scores.extend(probabilities.tolist())
                    validation_labels.extend(labels.tolist())
                    validation_rows_batch.extend(list(batch_rows))

            epoch = len(history) + 1
            epoch_record = {
                "epoch": epoch,
                "stage": stage_name,
                "train_loss": train_loss_sum / train_count,
                "validation_loss": validation_loss_sum / validation_count,
            }
            history.append(epoch_record)

            if epoch_record["validation_loss"] < best_validation_loss:
                best_validation_loss = epoch_record["validation_loss"]
                best_epoch = epoch
                epochs_without_improvement = 0
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= early_stopping_patience:
                break

    run_epochs("classifier_head", epochs_head, learning_rate_head, "classifier")
    run_epochs(
        "fine_tune",
        epochs_finetune,
        learning_rate_finetune,
        "features.12",
    )

    if best_state is None:
        raise RuntimeError("Training did not produce a valid checkpoint")

    output_dir.mkdir(parents=True, exist_ok=False)
    checkpoint_path = output_dir / "deepguard_phase4c_mobilenet_v3_small.pt"
    torch.save(best_state, checkpoint_path)

    loaded_model = build_model(pretrained_state)
    loaded_model.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True), strict=True)
    loaded_model.eval()

    def evaluate_loader(loader, split_name):
        labels = []
        scores = []
        rows_for_evaluation = []
        with torch.inference_mode():
            for images, batch_labels, batch_indices in loader:
                logits = loaded_model(images)
                batch_scores = torch.softmax(logits, dim=1)[:, 1]
                labels.extend(batch_labels.tolist())
                scores.extend(batch_scores.tolist())
                rows_for_evaluation.extend(
                    [
                        loader.dataset.rows[int(index)]
                        for index in batch_indices
                    ]
                )

        crop_metrics = classification_metrics(labels, scores)
        video_predictions = aggregate_video_predictions(
            rows_for_evaluation,
            labels,
            scores,
        )
        video_labels = [row["label"] for row in video_predictions]
        video_scores = [
            row["fake_probability_mean"]
            for row in video_predictions
        ]
        video_metrics = classification_metrics(video_labels, video_scores)
        return {
            "split": split_name,
            "crop_count": len(labels),
            "video_count": len(video_predictions),
            "crop_metrics": crop_metrics,
            "video_metrics": video_metrics,
            "video_predictions": video_predictions,
        }

    validation_evaluation = evaluate_loader(validation_loader, "validation")
    test_evaluation = evaluate_loader(test_loader, "test")

    history_path = output_dir / "training_history.json"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    checkpoint_hash = sha256_file(checkpoint_path)
    metadata = {
        "architecture": "mobilenet_v3_small",
        "model_version": f"deepguard-phase4c-mobilenet-v3-small-{checkpoint_hash[:12]}",
        "class_mapping": EXPECTED_LABEL_MAP,
        "calibration": "uncalibrated",
        "input_size": [3, 224, 224],
        "normalization": {
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
        "training_configuration": {
            "seed": seed,
            "device": "cpu",
            "epochs_head": epochs_head,
            "epochs_finetune": epochs_finetune,
            "batch_size": batch_size,
            "learning_rate_head": learning_rate_head,
            "learning_rate_finetune": learning_rate_finetune,
            "pretrained_weights": "IMAGENET1K_V1",
            "pretrained_weight_url": EXPECTED_WEIGHT_URL,
            "pretrained_weight_sha256": sha256_file(pretrained_path),
            "selected_epoch": best_epoch,
            "best_validation_loss": best_validation_loss,
            "augmentation": [
                "random horizontal flip",
                "small color jitter",
            ],
        },
        "dataset": dataset_report,
        "checkpoint_sha256": checkpoint_hash,
        "software_versions": {
            "python": sys.version.split()[0],
        },
    }

    metadata_path = output_dir / "model_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    backend_metadata_path = output_dir / "deepguard_phase4c_mobilenet_v3_small.json"
    backend_metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (output_dir / "checkpoint_sha256.txt").write_text(
        f"{checkpoint_hash}\n",
        encoding="utf-8",
    )

    training_evaluation = {
        "validation": validation_evaluation,
        "test": test_evaluation,
    }
    (output_dir / "evaluation_report.json").write_text(
        json.dumps(training_evaluation, indent=2),
        encoding="utf-8",
    )
    (output_dir / "validation_metrics.json").write_text(
        json.dumps(validation_evaluation, indent=2),
        encoding="utf-8",
    )
    (output_dir / "test_metrics.json").write_text(
        json.dumps(test_evaluation, indent=2),
        encoding="utf-8",
    )
    (output_dir / "confusion_matrix.json").write_text(
        json.dumps(
            {
                "validation": validation_evaluation["video_metrics"]["confusion_matrix"],
                "test": test_evaluation["video_metrics"]["confusion_matrix"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    with (output_dir / "per_video_predictions.csv").open(
        "w",
        encoding="utf-8",
        newline="",
    ) as destination:
        fieldnames = [
            "split",
            "video_id",
            "source_group_id",
            "label",
            "prediction",
            "fake_probability_mean",
            "crop_count",
        ]
        writer = csv.DictWriter(destination, fieldnames=fieldnames)
        writer.writeheader()
        for split_name, evaluation in (
            ("validation", validation_evaluation),
            ("test", test_evaluation),
        ):
            for prediction in evaluation["video_predictions"]:
                writer.writerow(
                    {
                        "split": split_name,
                        **prediction,
                    }
                )

    compatibility = {
        "strict_state_dict_load": True,
        "architecture": "mobilenet_v3_small",
        "class_mapping": EXPECTED_LABEL_MAP,
        "input_size": [224, 224],
        "normalization": metadata["normalization"],
    }
    (output_dir / "backend_compatibility.json").write_text(
        json.dumps(compatibility, indent=2),
        encoding="utf-8",
    )

    return {
        "checkpoint": str(checkpoint_path),
        "metadata": str(metadata_path),
        "checkpoint_sha256": checkpoint_hash,
        "selected_epoch": best_epoch,
        "validation": validation_evaluation,
        "test": test_evaluation,
    }


def main() -> int:
    backend_dir = Path(__file__).resolve().parents[1]
    repository_root = backend_dir.parent
    parser = argparse.ArgumentParser(
        description="Train and evaluate a preliminary CPU MobileNetV3-Small face classifier."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--source-manifest",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=repository_root / "models" / "phase4c_mobilenetv3_small",
    )
    parser.add_argument("--epochs-head", type=int, default=3)
    parser.add_argument("--epochs-finetune", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate-head", type=float, default=0.001)
    parser.add_argument("--learning-rate-finetune", type=float, default=0.0001)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.output.exists():
        raise SystemExit(
            f"Refusing to overwrite existing model output: {args.output}"
        )

    try:
        result = train_phase4c(
            args.manifest.resolve(),
            args.dataset_root.resolve(),
            args.source_manifest.resolve(),
            args.output.resolve(),
            epochs_head=args.epochs_head,
            epochs_finetune=args.epochs_finetune,
            batch_size=args.batch_size,
            learning_rate_head=args.learning_rate_head,
            learning_rate_finetune=args.learning_rate_finetune,
            seed=args.seed,
        )
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
