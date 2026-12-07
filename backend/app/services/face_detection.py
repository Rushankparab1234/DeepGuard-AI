from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, List

import cv2
import numpy as np

from app.config import settings


YUNET_MODEL_SHA256 = "8F2383E4DD3CFBB4553EA8718107FC0423210DC964F9F4280604804ED2552FA4"


class FaceDetectorUnavailableError(RuntimeError):
    pass


@dataclass(frozen=True)
class FaceDetection:
    x: int
    y: int
    width: int
    height: int
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    face_index: int

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class YuNetDetector:
    model_path: Path
    model_sha256: str
    detector: Any
    confidence_threshold: float
    nms_threshold: float


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def clip_box(
    x: float,
    y: float,
    width: float,
    height: float,
    image_width: int,
    image_height: int,
) -> tuple[int, int, int, int] | None:
    if not np.isfinite([x, y, width, height]).all():
        return None
    x1 = max(0, int(np.floor(x)))
    y1 = max(0, int(np.floor(y)))
    x2 = min(image_width, int(np.ceil(x + width)))
    y2 = min(image_height, int(np.ceil(y + height)))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def load_yunet(
    model_path: Path | None = None,
    *,
    confidence_threshold: float | None = None,
    nms_threshold: float | None = None,
    top_k: int | None = None,
) -> YuNetDetector:
    path = (model_path or settings.yunet_model_path).resolve()
    if not path.is_file():
        raise FaceDetectorUnavailableError(f"YuNet model file is missing: {path}")

    digest = sha256_file(path)
    expected = (settings.yunet_model_sha256 or YUNET_MODEL_SHA256).upper()
    if digest != expected:
        raise FaceDetectorUnavailableError(
            f"YuNet model SHA256 mismatch: expected {expected}, found {digest}"
        )

    confidence = (
        settings.yunet_confidence_threshold
        if confidence_threshold is None
        else confidence_threshold
    )
    nms = settings.yunet_nms_threshold if nms_threshold is None else nms_threshold
    top_k_value = settings.yunet_top_k if top_k is None else top_k
    if not 0.0 <= confidence <= 1.0:
        raise FaceDetectorUnavailableError("YuNet confidence threshold must be between 0 and 1.")
    if not 0.0 <= nms <= 1.0:
        raise FaceDetectorUnavailableError("YuNet NMS threshold must be between 0 and 1.")
    if top_k_value <= 0:
        raise FaceDetectorUnavailableError("YuNet top-k must be greater than zero.")
    if not hasattr(cv2, "FaceDetectorYN"):
        raise FaceDetectorUnavailableError("The installed OpenCV lacks cv2.FaceDetectorYN.")

    try:
        detector = cv2.FaceDetectorYN.create(
            str(path),
            "",
            (320, 320),
            confidence,
            nms,
            top_k_value,
            cv2.dnn.DNN_BACKEND_OPENCV,
            cv2.dnn.DNN_TARGET_CPU,
        )
    except Exception as exc:
        raise FaceDetectorUnavailableError(
            f"YuNet model could not be loaded: {exc}"
        ) from exc

    return YuNetDetector(
        model_path=path,
        model_sha256=digest,
        detector=detector,
        confidence_threshold=confidence,
        nms_threshold=nms,
    )


def detect_faces(
    detector: YuNetDetector,
    image: np.ndarray,
) -> List[FaceDetection]:
    if not isinstance(image, np.ndarray) or image.size == 0:
        return []
    if image.ndim != 3 or image.shape[2] not in (3, 4):
        return []
    if image.dtype == object:
        return []

    height, width = image.shape[:2]
    if width <= 0 or height <= 0:
        return []

    detector.detector.setInputSize((width, height))
    try:
        _, faces = detector.detector.detect(image)
    except Exception:
        return []
    if faces is None:
        return []

    detections: List[FaceDetection] = []
    for face_index, face in enumerate(faces, start=1):
        if len(face) < 15:
            continue
        x, y, box_width, box_height = (float(value) for value in face[:4])
        confidence = float(face[14] if len(face) > 14 else face[4])
        if not np.isfinite(confidence) or confidence < detector.confidence_threshold:
            continue
        clipped = clip_box(x, y, box_width, box_height, width, height)
        if clipped is None:
            continue
        x1, y1, x2, y2 = clipped
        detections.append(
            FaceDetection(
                x=x1,
                y=y1,
                width=x2 - x1,
                height=y2 - y1,
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                confidence=round(confidence, 6),
                face_index=face_index,
            )
        )
    return detections


def crop_face(
    image: np.ndarray,
    detection: FaceDetection,
    *,
    output_size: int | None = None,
) -> np.ndarray | None:
    if not isinstance(image, np.ndarray) or image.size == 0:
        return None
    height, width = image.shape[:2]
    clipped = clip_box(
        detection.x,
        detection.y,
        detection.width,
        detection.height,
        width,
        height,
    )
    if clipped is None:
        return None
    x1, y1, x2, y2 = clipped
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    size = settings.face_crop_size if output_size is None else output_size
    if size <= 0:
        return None
    resized = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
    if resized.shape[:2] != (size, size):
        return None
    return resized
