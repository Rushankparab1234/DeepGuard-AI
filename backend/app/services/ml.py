from __future__ import annotations

import json
import hashlib
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image

from app.config import settings
from app.services.media_validation import sha256_file
from app.services.video_preprocessing import PreprocessingResult, preprocess_video


class ModelUnavailableError(RuntimeError):
    pass


@dataclass
class ModelBundle:
    model: Any
    version: str
    label_map: Dict[str, int]
    path: Path
    torch: Any
    transforms: Any
    checkpoint_sha256: str


EXPECTED_LABEL_MAP = {"authentic": 0, "manipulated": 1}
_MODEL_LOCK = threading.RLock()
_MODEL_CACHE: dict[tuple[str, str], ModelBundle] = {}


def _torch_modules():
    try:
        import torch
        from torchvision import transforms
        from torchvision.models import mobilenet_v3_small
    except Exception as exc:
        raise ModelUnavailableError(
            "CPU PyTorch/TorchVision could not be loaded. Install the documented CPU dependencies."
        ) from exc
    return torch, transforms, mobilenet_v3_small


def ensure_model_ready() -> ModelBundle:
    model_path = settings.model_path
    cache_key = (str(model_path.resolve()), str(settings.yunet_model_sha256))
    with _MODEL_LOCK:
        cached = _MODEL_CACHE.get(cache_key)
        if cached is not None:
            return cached
        return _load_model_bundle(model_path, cache_key)


def _load_model_bundle(model_path: Path, cache_key: tuple[str, str]) -> ModelBundle:
    metadata_path = model_path.with_suffix(".json")
    if not model_path.is_file() or not metadata_path.is_file():
        raise ModelUnavailableError(
            "No trained detector is installed. Prepare a licensed dataset and run the training command."
        )

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelUnavailableError("The detector metadata file is missing or invalid.") from exc

    if metadata.get("architecture") != "mobilenet_v3_small":
        raise ModelUnavailableError("The detector architecture is not supported.")
    if metadata.get("class_mapping") != EXPECTED_LABEL_MAP:
        raise ModelUnavailableError("The detector class mapping does not match the supported labels.")

    torch, transforms, model_factory = _torch_modules()
    try:
        digest = hashlib.sha256()
        with model_path.open("rb") as checkpoint_file:
            for chunk in iter(lambda: checkpoint_file.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != metadata.get("checkpoint_sha256"):
            raise ModelUnavailableError("The detector checkpoint hash does not match its metadata.")
        model = model_factory(weights=None, num_classes=2)
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint, strict=True)
    except ModelUnavailableError:
        raise
    except Exception as exc:
        raise ModelUnavailableError("The detector checkpoint is incompatible or could not be loaded.") from exc
    model.eval()
    bundle = ModelBundle(
        model=model,
        version=str(metadata.get("model_version", model_path.stem)),
        label_map=EXPECTED_LABEL_MAP.copy(),
        path=model_path,
        torch=torch,
        transforms=transforms,
        checkpoint_sha256=digest.hexdigest(),
    )
    _MODEL_CACHE[cache_key] = bundle
    return bundle


def predict_frame_file(frame_path: Path, bundle: ModelBundle) -> float:
    try:
        image = Image.open(frame_path).convert("RGB")
        transform = bundle.transforms.Compose(
            [
                bundle.transforms.Resize((224, 224)),
                bundle.transforms.ToTensor(),
                bundle.transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )
        tensor = transform(image).unsqueeze(0)
        with bundle.torch.inference_mode():
            probabilities = bundle.torch.softmax(bundle.model(tensor), dim=1)
        score = float(probabilities[0, bundle.label_map["manipulated"]].item())
    except Exception as exc:
        raise RuntimeError(f"Could not run detector inference on {frame_path.name}.") from exc
    if not np.isfinite(score) or not 0 <= score <= 1:
        raise RuntimeError("The detector returned a non-finite or out-of-range score.")
    return score


def analyze_preprocessed_video(
    preprocessing: PreprocessingResult,
    frame_directory: Path,
    bundle: ModelBundle,
) -> dict:
    frame_scores: List[dict] = []
    for frame in preprocessing.frames:
        face_entries = getattr(frame, "faces", []) or []
        if not face_entries:
            continue
        for face_index, face in enumerate(face_entries, start=1):
            crop_file = face.get("crop_file")
            if not crop_file:
                continue
            score = predict_frame_file(frame_directory / crop_file, bundle)
            frame_scores.append(
                {
                    "frame_index": frame.frame_index,
                    "timestamp_seconds": frame.timestamp_seconds,
                    "face_index": face_index,
                    "score": round(score, 6),
                }
            )
    if not frame_scores:
        return {
            "status": "no_faces_detected",
            "model_version": bundle.version,
            "class_mapping": bundle.label_map,
            "frame_count": len(preprocessing.frames),
            "face_count": preprocessing.face_count,
            "face_crops_analyzed": 0,
            "calibration": "uncalibrated",
            "classification": None,
            "authentic_score": None,
            "manipulated_score": None,
            "frame_scores": [],
            "aggregates": {},
            "checkpoint_sha256": bundle.checkpoint_sha256,
            "limitations": "No valid face crops were available, so no deepfake classification was produced.",
        }
    scores = [item["score"] for item in frame_scores]
    manipulated_score = float(np.mean(scores))
    authentic_score = float(1.0 - manipulated_score)
    classification = "manipulated" if manipulated_score >= 0.5 else "authentic"
    return {
        "status": "completed",
        "model_version": bundle.version,
        "class_mapping": bundle.label_map,
        "frame_count": len(preprocessing.frames),
        "face_count": preprocessing.face_count,
        "face_crops_analyzed": len(frame_scores),
        "calibration": "uncalibrated",
        "classification": classification,
        "authentic_score": round(authentic_score, 6),
        "manipulated_score": round(manipulated_score, 6),
        "threshold": 0.5,
        "frame_scores": frame_scores,
        "aggregates": {
            "mean": manipulated_score,
            "median": float(np.median(scores)),
            "p90": float(np.percentile(scores, 90)),
        },
        "checkpoint_sha256": bundle.checkpoint_sha256,
        "limitations": "Model output is an estimate, not definitive evidence of authenticity or manipulation.",
    }


def analyze_video(video_path: Path, max_frames: int = 12) -> dict:
    import tempfile

    bundle = ensure_model_ready()
    with tempfile.TemporaryDirectory(prefix="deepguard-frames-") as temporary_dir:
        frame_directory = Path(temporary_dir)
        preprocessing = preprocess_video(video_path, frame_directory, max_frames=max_frames)
        return analyze_preprocessed_video(preprocessing, frame_directory, bundle)


__all__ = [
    "ModelBundle",
    "ModelUnavailableError",
    "analyze_preprocessed_video",
    "analyze_video",
    "ensure_model_ready",
    "predict_frame_file",
    "sha256_file",
]
